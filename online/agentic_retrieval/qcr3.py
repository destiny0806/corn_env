from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import re
import threading
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

import jieba

from .evaluation import candidate_chunk_uid_set, candidate_uid_set
from .step_00_schemas import compact_text, unique_keep_order


jieba.setLogLevel(30)

QCR3_MODEL_NAME = "QCR-3"
QCR3_FEATURES = ("r13_minmax", "ce_minmax", "f3_context")
F3_FEATURES = ("bm25", "idf_weighted_coverage", "phrase_coverage")
INDEX_CACHE_VERSION = "qcr3-lexical-index-v1"

TOKEN_RE = re.compile(r"^[\u4e00-\u9fffA-Za-z0-9]+$")


def normalize_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).lower()
    return re.sub(r"\s+", " ", value).strip()


def tokenize(text: str) -> List[str]:
    normalized = normalize_text(text)
    tokens = [token.strip() for token in jieba.cut(normalized)]
    return [token for token in tokens if token and TOKEN_RE.fullmatch(token)]


def token_ngrams(tokens: Sequence[str], n: int) -> set[Tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1)}


def percentile_ranks(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    if len(values) == 1:
        return [0.5]
    ordered = sorted(
        enumerate(float(value) for value in values),
        key=lambda item: (item[1], item[0]),
    )
    ranks = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        average_rank = (index + end - 1) / 2.0
        percentile = average_rank / (len(values) - 1)
        for offset in range(index, end):
            ranks[ordered[offset][0]] = percentile
        index = end
    return ranks


def minmax(values: Sequence[float], *, epsilon: float = 1e-12) -> List[float]:
    numbers = [float(value) for value in values]
    if not numbers:
        return []
    low = min(numbers)
    high = max(numbers)
    if high - low <= epsilon:
        return [1.0 for _ in numbers]
    return [(value - low) / (high - low) for value in numbers]


def graph_document(
    chunk: Mapping[str, Any],
    facts: Sequence[Mapping[str, Any]],
) -> str:
    parts: List[str] = []
    for fact in facts:
        fields = [str(fact.get(key) or "") for key in ("s", "p", "o")]
        fields.extend(str(value) for value in fact.get("evidence_texts") or [])
        fields.extend(str(value) for value in (fact.get("qualifiers") or {}).values())
        text = " ".join(value.strip() for value in fields if value.strip())
        if text:
            parts.append(text)
    parts.extend(
        [
            str(chunk.get("doc_title") or ""),
            str(chunk.get("title") or ""),
            *[str(value) for value in chunk.get("title_path") or []],
            str(chunk.get("content") or ""),
        ]
    )
    return " ".join(value.strip() for value in parts if value.strip())


def passage_text(chunk: Mapping[str, Any], context: str) -> str:
    title = " ".join(
        [
            str(chunk.get("doc_title") or ""),
            *[str(value) for value in chunk.get("title_path") or []],
        ]
    ).strip()
    return f"{title}\n{context}".strip()


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class LexicalIndex:
    def __init__(
        self,
        chunk_texts: Mapping[str, str],
        *,
        bm25_k1: float = 1.2,
        bm25_b: float = 0.75,
    ) -> None:
        self.bm25_k1 = float(bm25_k1)
        self.bm25_b = float(bm25_b)
        self.doc_tokens = {
            str(uid): tokenize(text)
            for uid, text in chunk_texts.items()
        }
        self.doc_lengths = {uid: len(tokens) for uid, tokens in self.doc_tokens.items()}
        self.doc_term_sets = {uid: set(tokens) for uid, tokens in self.doc_tokens.items()}
        self.average_length = (
            sum(self.doc_lengths.values()) / len(self.doc_lengths)
            if self.doc_lengths
            else 0.0
        )
        self.document_count = len(self.doc_term_sets)
        document_frequency: Counter[str] = Counter()
        for tokens in self.doc_term_sets.values():
            document_frequency.update(tokens)
        self.idf = {
            term: math.log(
                1.0
                + (self.document_count - frequency + 0.5)
                / (frequency + 0.5)
            )
            for term, frequency in document_frequency.items()
        }
        self.default_idf = math.log(1.0 + (self.document_count + 0.5) / 0.5)

    def term_idf(self, term: str) -> float:
        return self.idf.get(term, self.default_idf)

    def to_payload(self) -> Dict[str, Any]:
        return {
            "schema": INDEX_CACHE_VERSION,
            "bm25_k1": self.bm25_k1,
            "bm25_b": self.bm25_b,
            "doc_tokens": self.doc_tokens,
            "doc_lengths": self.doc_lengths,
            "doc_term_sets": self.doc_term_sets,
            "average_length": self.average_length,
            "document_count": self.document_count,
            "idf": self.idf,
            "default_idf": self.default_idf,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "LexicalIndex":
        if payload.get("schema") != INDEX_CACHE_VERSION:
            raise ValueError("lexical index cache schema mismatch")
        index = cls.__new__(cls)
        index.bm25_k1 = float(payload["bm25_k1"])
        index.bm25_b = float(payload["bm25_b"])
        index.doc_tokens = dict(payload["doc_tokens"])
        index.doc_lengths = dict(payload["doc_lengths"])
        index.doc_term_sets = {str(k): set(v) for k, v in payload["doc_term_sets"].items()}
        index.average_length = float(payload["average_length"])
        index.document_count = int(payload["document_count"])
        index.idf = dict(payload["idf"])
        index.default_idf = float(payload["default_idf"])
        return index

    def _bm25(self, query_tokens: Sequence[str], chunk_uid: str) -> float:
        query_tf = Counter(query_tokens)
        doc_tokens = self.doc_tokens.get(chunk_uid, [])
        if not doc_tokens or not query_tf:
            return 0.0
        doc_tf = Counter(doc_tokens)
        doc_length = self.doc_lengths.get(chunk_uid, 0)
        length_ratio = doc_length / self.average_length if self.average_length else 0.0
        score = 0.0
        for term, query_frequency in query_tf.items():
            frequency = doc_tf.get(term, 0)
            if not frequency:
                continue
            denominator = frequency + self.bm25_k1 * (
                1.0 - self.bm25_b + self.bm25_b * length_ratio
            )
            score += (
                self.term_idf(term)
                * frequency
                * (self.bm25_k1 + 1.0)
                / denominator
                * query_frequency
            )
        return score

    def raw_f3(self, query: str, chunk_uid: str) -> Dict[str, float | None]:
        query_tokens = tokenize(query)
        query_set = set(query_tokens)
        doc_tokens = self.doc_tokens.get(chunk_uid, [])
        doc_set = self.doc_term_sets.get(chunk_uid, set())
        if not query_set:
            return {
                "bm25": 0.0,
                "idf_weighted_coverage": 0.0,
                "phrase_coverage": None,
            }
        if not doc_set:
            return {
                "bm25": 0.0,
                "idf_weighted_coverage": 0.0,
                "phrase_coverage": 0.0,
            }
        overlap = query_set & doc_set
        query_idf_total = sum(self.term_idf(term) for term in query_set)
        matched_idf_total = sum(self.term_idf(term) for term in overlap)
        idf_weighted_coverage = (
            matched_idf_total / query_idf_total if query_idf_total else 0.0
        )
        query_phrase_ngrams: set[Tuple[str, ...]] = set()
        for size in (2, 3, 4):
            query_phrase_ngrams.update(token_ngrams(query_tokens, size))
        if query_phrase_ngrams:
            doc_phrase_ngrams: set[Tuple[str, ...]] = set()
            for size in (2, 3, 4):
                doc_phrase_ngrams.update(token_ngrams(doc_tokens, size))
            phrase_coverage = (
                len(query_phrase_ngrams & doc_phrase_ngrams)
                / len(query_phrase_ngrams)
            )
        else:
            phrase_coverage = None
        return {
            "bm25": self._bm25(query_tokens, chunk_uid),
            "idf_weighted_coverage": idf_weighted_coverage,
            "phrase_coverage": phrase_coverage,
        }

    def score_f3(self, query: str, chunk_uids: Sequence[str]) -> Dict[str, float]:
        uids = [str(uid) for uid in chunk_uids]
        if not uids:
            return {}
        raw = {uid: self.raw_f3(query, uid) for uid in uids}
        percentiles: List[List[float]] = []
        for feature in F3_FEATURES:
            values = [raw[uid][feature] for uid in uids]
            numeric = [float(value) for value in values if value is not None]
            if len(numeric) != len(values):
                if numeric:
                    raise RuntimeError(
                        f"Mixed active/inactive F3 component: {feature}"
                    )
                continue
            percentiles.append(percentile_ranks(numeric))
        if not percentiles:
            return {uid: 0.5 for uid in uids}
        return {
            uid: sum(values[position] for values in percentiles) / len(percentiles)
            for position, uid in enumerate(uids)
        }


class QCR3ContextStore:
    def __init__(self, dataset_dir: str | Path, cache_dir: str | Path) -> None:
        self.dataset_dir = Path(dataset_dir).expanduser().resolve()
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.chunks_path = self.dataset_dir / "04_chunks.jsonl"
        self.facts_path = self.dataset_dir / "11_facts.jsonl"
        self._loaded = False
        self._lock = threading.RLock()
        self._chunks: Dict[str, Dict[str, Any]] = {}
        self._facts_by_chunk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self._contexts: Dict[str, str] = {}
        self.index: LexicalIndex | None = None

    def _fingerprint(self) -> str:
        payload = {
            "schema": INDEX_CACHE_VERSION,
            "chunks": [str(self.chunks_path), self.chunks_path.stat().st_size, self.chunks_path.stat().st_mtime_ns],
            "facts": [str(self.facts_path), self.facts_path.stat().st_size, self.facts_path.stat().st_mtime_ns],
        }
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]

    def _load_index(self, fingerprint: str) -> LexicalIndex:
        cache_path = self.cache_dir / f"lexical_index_{fingerprint}.pkl"
        expected_uids = set(self._chunks)
        if cache_path.is_file():
            try:
                with cache_path.open("rb") as handle:
                    payload = pickle.load(handle)
                index = LexicalIndex.from_payload(payload)
                if set(index.doc_tokens) == expected_uids:
                    return index
            except Exception:
                pass

        index = LexicalIndex(self._contexts)
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
            with temporary.open("wb") as handle:
                pickle.dump(index.to_payload(), handle, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temporary, cache_path)
        except OSError:
            pass
        return index

    def ensure_loaded(self) -> "QCR3ContextStore":
        if self._loaded:
            return self
        with self._lock:
            if self._loaded:
                return self
            if not self.chunks_path.is_file():
                raise FileNotFoundError(f"缺少 Chunk 数据文件：{self.chunks_path}")
            if not self.facts_path.is_file():
                raise FileNotFoundError(f"缺少 Fact 数据文件：{self.facts_path}")
            chunks = _load_jsonl(self.chunks_path)
            chunks_by_uid = {str(row["chunk_uid"]): row for row in chunks}
            facts_by_chunk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for fact in _load_jsonl(self.facts_path):
                for chunk_uid in fact.get("source_chunk_uids") or []:
                    facts_by_chunk[str(chunk_uid)].append(fact)
            contexts = {
                uid: graph_document(chunk, facts_by_chunk.get(uid, []))
                for uid, chunk in chunks_by_uid.items()
            }
            self._chunks = chunks_by_uid
            self._facts_by_chunk = facts_by_chunk
            self._contexts = contexts
            fingerprint = self._fingerprint()
            index = self._load_index(fingerprint)
            self.index = index
            self._loaded = True
        return self

    def chunk(self, chunk_uid: str) -> Dict[str, Any]:
        self.ensure_loaded()
        return self._chunks.get(str(chunk_uid), {})

    def context(self, chunk_uid: str) -> str:
        self.ensure_loaded()
        uid = str(chunk_uid)
        return self._contexts.get(uid) or str(self._chunks.get(uid, {}).get("content") or "")

    def facts_for_chunk(self, chunk_uid: str) -> List[Dict[str, Any]]:
        self.ensure_loaded()
        return list(self._facts_by_chunk.get(str(chunk_uid), []))


class BGERerankerV2M3:
    def __init__(
        self,
        model_path: str | Path,
        *,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        self.model_path = Path(model_path)
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(32, int(max_length))
        self._lock = threading.RLock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._device = "cpu"
        self._load_error: str = ""

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str:
        return self._load_error

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if not self.model_path.is_dir():
                raise FileNotFoundError(f"缺少 CE 模型目录：{self.model_path}")
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._torch = torch
            tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_path), local_files_only=True
            )
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            model = AutoModelForSequenceClassification.from_pretrained(
                str(self.model_path),
                local_files_only=True,
                dtype=dtype,
            )
            device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                model = model.to(device)
            except RuntimeError:
                device = "cpu"
                model = model.to(device)
            model.eval()
            self._tokenizer = tokenizer
            self._model = model
            self._device = device
            self._load_error = ""

    def score_pairs(self, question: str, passages: Sequence[str]) -> List[float]:
        if not passages:
            return []
        self._ensure_loaded()
        torch = self._torch
        scores: List[float] = []
        with self._lock:
            for offset in range(0, len(passages), self.batch_size):
                batch = list(passages[offset : offset + self.batch_size])
                encoded = self._tokenizer(
                    [question] * len(batch),
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self._device) for key, value in encoded.items()}
                with torch.inference_mode():
                    logits = self._model(**encoded).logits.reshape(-1)
                scores.extend(float(value) for value in logits.float().cpu().tolist())
        return scores


class QCR3ModelEnsemble:
    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        self._models: List[Any] = []
        self._lock = threading.RLock()

    @property
    def model_count(self) -> int:
        return len(self._models)

    def _ensure_loaded(self) -> None:
        if self._models:
            return
        with self._lock:
            if self._models:
                return
            if not self.model_dir.is_dir():
                raise FileNotFoundError(f"缺少 QCR-3 模型目录：{self.model_dir}")
            paths = sorted(self.model_dir.glob("seed_*.json"))
            if not paths:
                raise FileNotFoundError(
                    f"QCR-3 模型目录中没有 seed_*.json：{self.model_dir}"
                )
            from xgboost import XGBRanker

            models = []
            for path in paths:
                model = XGBRanker()
                model.load_model(str(path))
                models.append(model)
            self._models = models

    def predict(self, features: Sequence[Sequence[float]]) -> List[float]:
        if not features:
            return []
        self._ensure_loaded()
        import numpy as np

        matrix = np.asarray(features, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != len(QCR3_FEATURES):
            raise ValueError(f"QCR-3 特征矩阵维度错误：{matrix.shape}")
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=1.0, neginf=0.0)
        with self._lock:
            predictions = np.vstack(
                [np.asarray(model.predict(matrix), dtype=np.float64) for model in self._models]
            )
        return [float(value) for value in np.mean(predictions, axis=0).tolist()]

    def status(self) -> Dict[str, Any]:
        paths = sorted(self.model_dir.glob("seed_*.json")) if self.model_dir.is_dir() else []
        return {
            "model": QCR3_MODEL_NAME,
            "model_dir": str(self.model_dir),
            "model_files": [path.name for path in paths],
            "model_count": len(paths) or len(self._models),
            "loaded": bool(self._models),
            "features": list(QCR3_FEATURES),
        }


def _unique_merge(left: Any, right: Any) -> List[Any]:
    return unique_keep_order([*(left or []), *(right or [])])


def _merge_fact_rows(left: Any, right: Any) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    seen = set()
    for item in [*(left or []), *(right or [])]:
        if not isinstance(item, Mapping):
            continue
        key = (
            item.get("fact_id")
            if item.get("fact_id") is not None
            else (item.get("s"), item.get("p"), item.get("o"), str(item.get("qualifiers")))
        )
        if key in seen:
            continue
        seen.add(key)
        merged.append(dict(item))
    return merged


def collapse_candidates_to_chunks(
    candidates: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    indexed = list(enumerate(candidates or []))
    indexed.sort(
        key=lambda item: (-float(item[1].get("final_score") or 0.0), item[0])
    )
    by_chunk: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for _, candidate in indexed:
        chunk_uids = sorted(candidate_chunk_uid_set(dict(candidate)))
        if not chunk_uids:
            continue
        evidence_values = unique_keep_order(
            [
                candidate.get("evidence_uid"),
                candidate.get("primary_evidence_uid"),
                *(candidate.get("source_evidence_uids") or []),
                *(candidate.get("merged_evidence_uids") or []),
                *(candidate.get("all_evidence_uids") or []),
            ]
        )
        evidence_values = [str(value).strip() for value in evidence_values if str(value or "").strip()]
        for chunk_uid in chunk_uids:
            current = by_chunk.get(chunk_uid)
            if current is None:
                row = dict(candidate)
                row["chunk_uid"] = chunk_uid
                row["chunk_uids"] = [chunk_uid]
                row["primary_evidence_uid"] = candidate.get("evidence_uid") or candidate.get("primary_evidence_uid")
                row["source_evidence_uids"] = unique_keep_order(evidence_values)
                row["merged_evidence_uids"] = list(row["source_evidence_uids"])
                row["all_evidence_uids"] = list(row["source_evidence_uids"])
                row["chunk_collapsed"] = True
                row["retrieval_unit"] = "chunk_uid"
                row["r13_score"] = float(candidate.get("final_score") or 0.0)
                row["r13_rank"] = len(order) + 1
                by_chunk[chunk_uid] = row
                order.append(chunk_uid)
            else:
                current["source_evidence_uids"] = unique_keep_order(
                    [*(current.get("source_evidence_uids") or []), *evidence_values]
                )
                current["merged_evidence_uids"] = list(current["source_evidence_uids"])
                current["all_evidence_uids"] = list(current["source_evidence_uids"])
                for field in ("doc_ids", "doc_titles", "source_views", "event_types", "reasons", "matched_fact_ids"):
                    current[field] = _unique_merge(current.get(field), candidate.get(field))
                current["matched_facts"] = _merge_fact_rows(
                    current.get("matched_facts"), candidate.get("matched_facts")
                )
    return [by_chunk[uid] for uid in order]


class QCR3Reranker:
    def __init__(
        self,
        *,
        dataset_dir: str | Path | None = None,
        dataset_dir_provider: Callable[[], str | Path] | None = None,
        cache_dir: str | Path,
        model_dir: str | Path,
        ce_model_path: str | Path,
        ce_batch_size: int = 16,
        ce_max_length: int = 512,
        ce_scorer: Any | None = None,
        model_ensemble: Any | None = None,
        store: QCR3ContextStore | None = None,
        pool_size: int = 10,
    ) -> None:
        self.dataset_dir_provider = dataset_dir_provider
        self.dataset_dir = Path(dataset_dir).expanduser().resolve() if dataset_dir else None
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.ce_model_path = Path(ce_model_path).expanduser().resolve()
        self.ce_batch_size = int(ce_batch_size)
        self.ce_max_length = int(ce_max_length)
        self.pool_size = max(1, int(pool_size))
        self._ce_scorer = ce_scorer or BGERerankerV2M3(
            self.ce_model_path,
            batch_size=self.ce_batch_size,
            max_length=self.ce_max_length,
        )
        self._ensemble = model_ensemble or QCR3ModelEnsemble(self.model_dir)
        self._store = store
        self._store_dir: Path | None = store.dataset_dir if store is not None else None
        self._lock = threading.RLock()

    def _current_dataset_dir(self) -> Path:
        if self.dataset_dir_provider is not None:
            return Path(self.dataset_dir_provider()).expanduser().resolve()
        if self.dataset_dir is None:
            raise RuntimeError("QCR-3 未配置知识库目录")
        return self.dataset_dir

    def _ensure_store(self) -> QCR3ContextStore:
        target = self._current_dataset_dir()
        if self._store is not None and self._store_dir == target:
            return self._store.ensure_loaded()
        store = QCR3ContextStore(target, self.cache_dir)
        store.ensure_loaded()
        self._store = store
        self._store_dir = target
        return store

    def warmup(self) -> Dict[str, Any]:
        with self._lock:
            store = self._ensure_store()
            self._ensemble._ensure_loaded() if hasattr(self._ensemble, "_ensure_loaded") else None
            if hasattr(self._ce_scorer, "_ensure_loaded"):
                self._ce_scorer._ensure_loaded()
            return self.status()

    def status(self) -> Dict[str, Any]:
        store = self._store
        dataset_dir = self._store_dir or self.dataset_dir
        if dataset_dir is None and self.dataset_dir_provider is not None:
            try:
                dataset_dir = self._current_dataset_dir()
            except Exception:
                dataset_dir = None
        model_status = (
            self._ensemble.status()
            if hasattr(self._ensemble, "status")
            else {"model": QCR3_MODEL_NAME}
        )
        return {
            **model_status,
            "enabled": True,
            "dataset_dir": str(dataset_dir) if dataset_dir else None,
            "index_loaded": bool(store is not None and store.index is not None),
            "chunk_count": len(store._chunks) if store is not None else 0,
            "ce_model_path": str(self.ce_model_path),
            "ce_loaded": bool(getattr(self._ce_scorer, "loaded", False)),
            "ce_load_error": str(getattr(self._ce_scorer, "load_error", "") or ""),
            "pool_size": self.pool_size,
            "features": list(QCR3_FEATURES),
        }

    def _ce_scores(self, question: str, passages: Sequence[str]) -> List[float]:
        try:
            return [float(value) for value in self._ce_scorer.score_pairs(question, passages)]
        except Exception as exc:
            print(f"[QCR3][WARN] CE 打分失败，改用常量分数：{exc}", flush=True)
            return [0.0 for _ in passages]

    def rerank(
        self,
        *,
        question: str,
        plan: Mapping[str, Any] | None,
        candidates: Sequence[Mapping[str, Any]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            store = self._ensure_store()
            collapsed = collapse_candidates_to_chunks(candidates)
            pool = collapsed[: self.pool_size]
            if not pool:
                return []

            uids = [str(row["chunk_uid"]) for row in pool]
            r13_raw = [float(row.get("r13_score") or 0.0) for row in pool]
            r13_norm = minmax(r13_raw)

            passages = [
                passage_text(store.chunk(uid), store.context(uid))
                for uid in uids
            ]
            ce_raw = self._ce_scores(question, passages)
            ce_norm = minmax(ce_raw)
            if store.index is not None:
                try:
                    f3_scores = store.index.score_f3(question, uids)
                except Exception as exc:
                    print(
                        f"[QCR3][WARN] F3 词法特征计算失败，回退为常量 0.5：{exc}",
                        flush=True,
                    )
                    f3_scores = {uid: 0.5 for uid in uids}
            else:
                f3_scores = {uid: 0.5 for uid in uids}

            features = [
                [
                    float(r13_norm[position]),
                    float(ce_norm[position]),
                    float(f3_scores.get(uid, 0.5)),
                ]
                for position, uid in enumerate(uids)
            ]
            qcr_scores = self._ensemble.predict(features)

            ranked: List[Dict[str, Any]] = []
            for position, row in enumerate(pool):
                item = dict(row)
                ce_raw_value = ce_raw[position] if position < len(ce_raw) else 0.0
                ce_norm_value = ce_norm[position] if position < len(ce_norm) else 1.0
                f3_value = float(f3_scores.get(uids[position], 0.5))
                qcr_value = float(qcr_scores[position]) if position < len(qcr_scores) else 0.0
                item["r13_score"] = float(r13_raw[position])
                item["rerank"] = {
                    "model": QCR3_MODEL_NAME,
                    "r13_score": round(float(r13_raw[position]), 6),
                    "r13_normalized": round(float(r13_norm[position]), 6),
                    "ce_score": round(float(ce_raw_value), 6),
                    "ce_normalized": round(float(ce_norm_value), 6),
                    "f3_score": round(f3_value, 6),
                    "qcr_score": round(qcr_value, 6),
                }
                item["final_score"] = qcr_value
                item["score_kind"] = "qcr3"
                item["reasons"] = unique_keep_order(
                    [
                        *(item.get("reasons") or []),
                        (
                            "QCR-3 协同排序："
                            f"r13={r13_raw[position]:.4f}, "
                            f"ce={ce_raw_value:.4f}, "
                            f"f3={f3_value:.4f}"
                        ),
                    ]
                )
                ranked.append(item)

            ranked.sort(
                key=lambda item: (
                    -float(item.get("final_score") or 0.0),
                    int(item.get("r13_rank") or 0),
                    str(item.get("chunk_uid") or ""),
                )
            )
            for rank, item in enumerate(ranked, start=1):
                item["rerank_rank"] = rank
            return ranked[: max(1, int(top_k))]

    def __call__(
        self,
        *,
        question: str,
        plan: Mapping[str, Any] | None,
        candidates: Sequence[Mapping[str, Any]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        return self.rerank(
            question=question,
            plan=plan,
            candidates=candidates,
            top_k=top_k,
        )


def build_qcr3_context_store(
    dataset_dir: str | Path,
    cache_dir: str | Path,
) -> QCR3ContextStore:
    return QCR3ContextStore(dataset_dir, cache_dir).ensure_loaded()


def qcr3_feature_rows(
    *,
    question: str,
    chunk_uids: Sequence[str],
    r13_scores: Sequence[float],
    ce_scores: Sequence[float],
    f3_scores: Mapping[str, float],
) -> List[List[float]]:
    r13_norm = minmax(r13_scores)
    ce_norm = minmax(ce_scores)
    return [
        [
            float(r13_norm[position]),
            float(ce_norm[position]),
            float(f3_scores.get(str(uid), 0.5)),
        ]
        for position, uid in enumerate(chunk_uids)
    ]
