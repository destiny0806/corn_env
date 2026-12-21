from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set


METRIC_FIELDS = [
    "hit_at_1", "hit_at_3", "hit_at_5", "hit_at_10",
    "mrr_at_10", "recall_at_5", "recall_at_10",
    "ndcg_at_5", "ndcg_at_10",
]


def parse_gold_evidence_uids(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, (list, tuple, set)):
        values = list(value)
    else:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "null"}:
            return []
        values = []
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
                if isinstance(parsed, (list, tuple, set)):
                    values = list(parsed)
                    break
            except Exception:
                pass
        if not values:
            values = re.split(r"[,，;；|\s]+", text)
    out: List[str] = []
    seen = set()
    for item in values:
        uid = str(item).strip().strip("'\"")
        if uid and uid not in seen:
            seen.add(uid)
            out.append(uid)
    return out


def candidate_uid_set(candidate: Dict[str, Any]) -> Set[str]:
    values = [
        candidate.get("evidence_uid"),
        candidate.get("primary_evidence_uid"),
        *parse_gold_evidence_uids(candidate.get("merged_evidence_uids")),
        *parse_gold_evidence_uids(candidate.get("all_evidence_uids")),
    ]
    return {str(value).strip() for value in values if str(value or "").strip()}


def evidence_uid_to_chunk_uid(evidence_uid: Any) -> str:
    """Convert doc_chunk_keypoint_evidence UID to globally unique doc_chunk UID."""
    text = str(evidence_uid or "").strip()
    if text.startswith("evidence::"):
        text = text[len("evidence::"):]
    parts = [part.strip() for part in text.split("_") if part.strip()]
    if len(parts) < 2:
        return ""
    return f"{parts[0]}_{parts[1]}"


def gold_evidence_uids_to_chunk_uids(gold_evidence_uids: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for evidence_uid in gold_evidence_uids:
        chunk_uid = evidence_uid_to_chunk_uid(evidence_uid)
        if chunk_uid and chunk_uid not in seen:
            seen.add(chunk_uid)
            out.append(chunk_uid)
    return out


def candidate_chunk_uid_set(candidate: Dict[str, Any]) -> Set[str]:
    values = [
        candidate.get("chunk_uid"),
        *parse_gold_evidence_uids(candidate.get("chunk_uids")),
    ]
    chunk_uids = {
        str(value).strip()
        for value in values
        if str(value or "").strip()
    }
    if chunk_uids:
        return chunk_uids

    # Fallback for old rankings that did not persist chunk_uids.
    return {
        chunk_uid
        for chunk_uid in (
            evidence_uid_to_chunk_uid(uid) for uid in candidate_uid_set(candidate)
        )
        if chunk_uid
    }


def collapse_to_chunk_ranking(
    ranked_candidates: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Collapse evidence-level ranking into a unique chunk-level ranking.

    The first occurrence of a chunk determines its rank. This is important for
    chunk-level Hit/MRR/Recall/nDCG: repeated evidences from the same chunk must
    not consume multiple chunk ranks.
    """
    out: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for evidence_rank, candidate in enumerate(ranked_candidates, start=1):
        chunk_uids = sorted(candidate_chunk_uid_set(candidate))
        for chunk_uid in chunk_uids:
            if chunk_uid in seen:
                continue
            seen.add(chunk_uid)
            row = {
                "chunk_uid": chunk_uid,
                "chunk_uids": [chunk_uid],
                "source_evidence_rank": evidence_rank,
                "source_evidence_uid": candidate.get("evidence_uid", ""),
                "source_evidence_uids": sorted(candidate_uid_set(candidate)),
                "final_score": candidate.get("final_score", 0.0),
                "source_views": candidate.get("source_views") or [],
                "evidence_text": candidate.get("evidence_text", ""),
            }
            # 路径一致性验证（可选后处理）的诊断字段：仅在真正跑过验证时才透出，
            # 默认（KG_PATH_VERIFY!=1）不写，保证既有输出逐位不变。
            if candidate.get("path_verify_hop") is not None:
                row["path_verify_hop"] = candidate.get("path_verify_hop")
                row["path_verify_score"] = candidate.get("path_verify_score")
            out.append(row)
    return out


def _dcg(relevance: Sequence[int], k: int) -> float:
    return sum(float(rel) / math.log2(rank + 1) for rank, rel in enumerate(relevance[:k], start=1))


def compute_retrieval_metrics(
    ranked_candidates: Sequence[Dict[str, Any]],
    gold_evidence_uids: Iterable[str],
) -> Dict[str, float | int | None]:
    gold = {str(uid).strip() for uid in gold_evidence_uids if str(uid).strip()}
    flags = [1 if candidate_uid_set(row) & gold else 0 for row in ranked_candidates]
    first_rank = next((index for index, flag in enumerate(flags, start=1) if flag), None)

    def hit_at(k: int) -> int:
        return int(any(flags[:k]))

    def recall_at(k: int) -> float:
        if not gold:
            return 0.0
        found: Set[str] = set()
        for row in ranked_candidates[:k]:
            found.update(candidate_uid_set(row) & gold)
        return len(found) / len(gold)

    def ndcg_at(k: int) -> float:
        if not gold:
            return 0.0
        actual = _dcg(flags, k)
        ideal = _dcg([1] * min(len(gold), k), k)
        return actual / ideal if ideal else 0.0

    return {
        "first_relevant_rank": first_rank,
        "hit_at_1": hit_at(1),
        "hit_at_3": hit_at(3),
        "hit_at_5": hit_at(5),
        "hit_at_10": hit_at(10),
        "mrr_at_10": (1.0 / first_rank) if first_rank is not None and first_rank <= 10 else 0.0,
        "recall_at_5": recall_at(5),
        "recall_at_10": recall_at(10),
        "ndcg_at_5": ndcg_at(5),
        "ndcg_at_10": ndcg_at(10),
    }


def compute_chunk_retrieval_metrics(
    ranked_candidates: Sequence[Dict[str, Any]],
    gold_chunk_uids: Iterable[str],
) -> Dict[str, float | int | None]:
    """Compute retrieval metrics after converting evidence ranking to unique chunks."""
    chunk_ranking = collapse_to_chunk_ranking(ranked_candidates)
    gold = {str(uid).strip() for uid in gold_chunk_uids if str(uid).strip()}
    flags = [1 if row.get("chunk_uid") in gold else 0 for row in chunk_ranking]
    first_rank = next((index for index, flag in enumerate(flags, start=1) if flag), None)

    def hit_at(k: int) -> int:
        return int(any(flags[:k]))

    def recall_at(k: int) -> float:
        if not gold:
            return 0.0
        found = {
            str(row.get("chunk_uid")).strip()
            for row in chunk_ranking[:k]
            if str(row.get("chunk_uid") or "").strip() in gold
        }
        return len(found) / len(gold)

    def ndcg_at(k: int) -> float:
        if not gold:
            return 0.0
        actual = _dcg(flags, k)
        ideal = _dcg([1] * min(len(gold), k), k)
        return actual / ideal if ideal else 0.0

    return {
        "first_relevant_rank": first_rank,
        "hit_at_1": hit_at(1),
        "hit_at_3": hit_at(3),
        "hit_at_5": hit_at(5),
        "hit_at_10": hit_at(10),
        "mrr_at_10": (1.0 / first_rank) if first_rank is not None and first_rank <= 10 else 0.0,
        "recall_at_5": recall_at(5),
        "recall_at_10": recall_at(10),
        "ndcg_at_5": ndcg_at(5),
        "ndcg_at_10": ndcg_at(10),
    }


def load_qa_rows(path: str | Path) -> List[Dict[str, Any]]:
    source = Path(path).expanduser().resolve()
    suffix = source.suffix.lower()
    if suffix == ".jsonl":
        rows = []
        with source.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"JSONL 第 {line_no} 行不是对象")
                rows.append(row)
        return rows
    if suffix in {".xlsx", ".xlsm"}:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise RuntimeError("读取 XLSX 需要 openpyxl，请执行：pip install openpyxl") from exc
        workbook = load_workbook(source, read_only=True, data_only=True)
        worksheet = workbook.active
        iterator = worksheet.iter_rows(values_only=True)
        try:
            headers = [str(value).strip() if value is not None else "" for value in next(iterator)]
        except StopIteration:
            return []
        rows = [dict(zip(headers, values)) for values in iterator]
        workbook.close()
        return rows
    raise ValueError(f"不支持的数据格式：{source.suffix}；请使用 .xlsx 或 .jsonl")
