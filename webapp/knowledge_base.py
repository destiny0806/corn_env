#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only access to the versioned agricultural knowledge base.

The web demo must not copy or rewrite the large corpus.  This module builds a
small in-process index once, keeps per-document counters, and reads only the
selected evidence/fact lines when a document is opened.
"""
from __future__ import annotations

import json
import re
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


class KnowledgeBaseUnavailable(RuntimeError):
    """Raised when the configured knowledge-base dataset is unavailable."""


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _search_text(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).split()).casefold()


def _matching_field_labels(
    needle: str, fields: Iterable[tuple[str, Any]]
) -> List[str]:
    if not needle:
        return []
    labels: List[str] = []
    for label, value in fields:
        text = _clean_text(value)
        if text and _search_text(text) == needle:
            labels.append(label)
    return labels


def _page_label(start: Any, end: Any) -> str:
    start_value = _as_int(start)
    end_value = _as_int(end)
    if start_value <= 0 or end_value < start_value:
        return ""
    if start_value == end_value:
        return f"第 {start_value} 页"
    return f"第 {start_value}–{end_value} 页"


def stable_risk_finding_id(row: Dict[str, Any]) -> str:
    """Build a deterministic identifier for one boundary-audit record."""
    payload = {
        "doc_id": _as_int(row.get("doc_id"), -1),
        "chunk_uid": _clean_text(row.get("chunk_uid")),
        "chunk_id": _as_int(row.get("chunk_id"), -1),
        "severity": _clean_text(row.get("severity")).lower(),
        "flags": sorted(
            _clean_text(value) for value in (row.get("flags") or []) if _clean_text(value)
        ),
        "snippet": _clean_text(row.get("snippet")),
        "pdf_page_start": _as_int(row.get("pdf_page_start"), -1),
        "pdf_page_end": _as_int(row.get("pdf_page_end"), -1),
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return "rf_" + sha256(canonical.encode("utf-8")).hexdigest()[:20]


def _flatten_sections(tree: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    def walk(node: Dict[str, Any], depth: int = 0) -> None:
        children = node.get("children") or []
        section_id = _as_int(node.get("section_id"), -1)
        if section_id > 0:
            rows.append(
                {
                    "section_id": section_id,
                    "title": _clean_text(node.get("title")) or f"章节 {section_id}",
                    "level": _as_int(node.get("level"), 1),
                    "depth": min(depth, 6),
                    "parent_section_id": node.get("parent_section_id"),
                    "child_count": len(children),
                }
            )
        for child in children:
            if isinstance(child, dict):
                walk(child, depth + 1)

    if isinstance(tree, dict):
        walk(tree)
    return rows


class KnowledgeBaseStore:
    """Lazy, thread-safe index over a v30-style dataset directory."""

    def __init__(self, dataset_dir: Path | str):
        self.dataset_dir = Path(dataset_dir).expanduser()
        self._lock = threading.RLock()
        self._ready = False
        self._documents: Dict[int, Dict[str, Any]] = {}
        self._document_order: List[int] = []
        self._stats: Dict[int, Dict[str, Any]] = {}
        self._section_chunk_counts: Dict[int, Counter] = {}
        self._sections: Dict[int, List[Dict[str, Any]]] = {}
        self._chunk_offsets: Dict[int, List[int]] = defaultdict(list)
        self._keypoint_offsets: Dict[int, List[int]] = defaultdict(list)
        self._evidence_offsets: Dict[int, List[int]] = defaultdict(list)
        self._fact_offsets: Dict[int, List[int]] = defaultdict(list)
        self._evidence_uid_offsets: Dict[str, int] = {}
        self._fact_id_offsets: Dict[str, int] = {}
        self._chunk_uid_offsets: Dict[str, int] = {}
        self._chunk_uids: set[str] = set()
        self._keypoint_uids: set[str] = set()
        self._risk_findings: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        self._asset_search_index: Optional[List[tuple[Any, ...]]] = None
        self._asset_search_thread: Optional[threading.Thread] = None
        self._max_fact_id = 0
        self._summary: Dict[str, Any] = {}
        self._indexed_at = ""

    def _path(self, name: str) -> Path:
        return self.dataset_dir / name

    def _ensure_files(self) -> None:
        required = (
            "01_documents.json",
            "04_chunks.jsonl",
            "05_keypoints.jsonl",
            "06_evidence.jsonl",
            "11_facts.jsonl",
        )
        if not self.dataset_dir.is_dir():
            raise KnowledgeBaseUnavailable("知识库数据目录未配置")
        missing = [name for name in required if not self._path(name).is_file()]
        if missing:
            raise KnowledgeBaseUnavailable(
                "知识库数据文件不完整：" + "、".join(missing)
            )

    def _new_stat(self, doc_id: int) -> Dict[str, Any]:
        return {
            "doc_id": doc_id,
            "sections": 0,
            "paragraphs": 0,
            "chunks": 0,
            "keypoints": 0,
            "evidence": 0,
            "facts": 0,
            "characters": 0,
            "pdf_page_max": 0,
            "risk_high": 0,
            "risk_medium": 0,
        }

    def _iter_jsonl(self, path: Path) -> Iterable[tuple[int, Dict[str, Any]]]:
        with path.open("rb") as handle:
            while True:
                offset = handle.tell()
                raw = handle.readline()
                if not raw:
                    break
                if not raw.strip():
                    continue
                try:
                    row = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if isinstance(row, dict):
                    yield offset, row

    def _load_documents(self) -> None:
        rows = json.loads(self._path("01_documents.json").read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise KnowledgeBaseUnavailable("文献登记文件格式不正确")
        for raw in rows:
            if not isinstance(raw, dict):
                continue
            doc_id = _as_int(raw.get("doc_id"), -1)
            if doc_id < 0:
                continue
            source_name = _clean_text(raw.get("source_name"))
            title = _clean_text(raw.get("doc_title"))
            generic_title = re.sub(r"\s+", "", title)
            source_stem = re.sub(r"\.[A-Za-z0-9]{1,8}$", "", source_name)
            if generic_title in {
                "博士学位论文",
                "硕士学位论文",
                "专业硕士学位论文",
                "独创性声明",
                "学位论文独创性声明",
            } or len(generic_title) < 4:
                title = source_stem or title
            title = title or source_stem
            document = {
                "doc_id": doc_id,
                "title": title,
                "source_name": source_name,
                "num_blocks": _as_int(raw.get("num_blocks")),
            }
            self._documents[doc_id] = document
            self._document_order.append(doc_id)
            self._stats[doc_id] = self._new_stat(doc_id)

    def _load_structure(self) -> None:
        path = self._path("03_structure.json")
        if not path.is_file():
            return
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("documents") if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            return
        for row in rows:
            if not isinstance(row, dict):
                continue
            doc_id = _as_int(row.get("doc_id"), -1)
            if doc_id not in self._stats:
                continue
            sections = _flatten_sections(row.get("tree") or {})
            self._sections[doc_id] = sections
            self._stats[doc_id]["sections"] = _as_int(
                row.get("num_sections"), len(sections)
            )
            self._stats[doc_id]["paragraphs"] = _as_int(
                row.get("num_paragraphs"), len(row.get("paragraphs") or [])
            )

    def _load_chunks(self) -> None:
        for offset, row in self._iter_jsonl(self._path("04_chunks.jsonl")):
            doc_id = _as_int(row.get("doc_id"), -1)
            stat = self._stats.get(doc_id)
            if stat is None:
                continue
            chunk_uid = str(row.get("chunk_uid") or "").strip()
            if chunk_uid:
                self._chunk_uids.add(chunk_uid)
                self._chunk_uid_offsets[chunk_uid] = offset
            self._chunk_offsets[doc_id].append(offset)
            stat["chunks"] += 1
            stat["characters"] += max(0, _as_int(row.get("char_count")))
            page_end = _as_int(row.get("pdf_page_end"))
            if page_end > stat["pdf_page_max"]:
                stat["pdf_page_max"] = page_end
            section_id = _as_int(row.get("section_id"), 0)
            self._section_chunk_counts.setdefault(doc_id, Counter())[section_id] += 1

    def _load_keypoints(self) -> None:
        for offset, row in self._iter_jsonl(self._path("05_keypoints.jsonl")):
            doc_id = _as_int(row.get("doc_id"), -1)
            stat = self._stats.get(doc_id)
            if stat is not None:
                stat["keypoints"] += 1
                self._keypoint_offsets[doc_id].append(offset)
            keypoint_uid = str(row.get("keypoint_uid") or "").strip()
            if keypoint_uid:
                self._keypoint_uids.add(keypoint_uid)

    def _load_evidence(self) -> None:
        for offset, row in self._iter_jsonl(self._path("06_evidence.jsonl")):
            doc_id = _as_int(row.get("doc_id"), -1)
            stat = self._stats.get(doc_id)
            if stat is None:
                continue
            stat["evidence"] += 1
            self._evidence_offsets[doc_id].append(offset)
            evidence_uid = str(row.get("evidence_uid") or "").strip()
            if evidence_uid:
                self._evidence_uid_offsets[evidence_uid] = offset

    def _load_facts(self) -> None:
        fact_count = 0
        for offset, row in self._iter_jsonl(self._path("11_facts.jsonl")):
            fact_count += 1
            fact_id = str(row.get("fact_id") or "").strip()
            if fact_id:
                self._fact_id_offsets[fact_id] = offset
            self._max_fact_id = max(self._max_fact_id, _as_int(row.get("fact_id"), 0))
            doc_ids = {
                _as_int(value, -1) for value in (row.get("source_doc_ids") or [])
            }
            for doc_id in doc_ids:
                stat = self._stats.get(doc_id)
                if stat is None:
                    continue
                stat["facts"] += 1
                self._fact_offsets[doc_id].append(offset)
        self._summary["counts"]["facts"] = fact_count

    def _load_quality(self) -> None:
        audit_path = self._path("_audit/177_boundary_audit.jsonl")
        if not audit_path.is_file():
            return
        findings_total = 0
        severity = Counter()
        for _offset, row in self._iter_jsonl(audit_path):
            findings_total += 1
            level = _clean_text(row.get("severity")).lower() or "unknown"
            severity[level] += 1
            doc_id = _as_int(row.get("doc_id"), -1)
            stat = self._stats.get(doc_id)
            if stat is None:
                continue
            self._risk_findings[doc_id].append(
                {
                    "finding_id": stable_risk_finding_id(row),
                    "doc_id": doc_id,
                    "severity": level,
                    "chunk_uid": _clean_text(row.get("chunk_uid")),
                    "chunk_id": row.get("chunk_id"),
                    "title_path": [
                        _clean_text(value)
                        for value in (row.get("title_path") or [])
                        if _clean_text(value)
                    ],
                    "pdf_page_start": row.get("pdf_page_start"),
                    "pdf_page_end": row.get("pdf_page_end"),
                    "flags": [
                        _clean_text(value)
                        for value in (row.get("flags") or [])
                        if _clean_text(value)
                    ],
                    "snippet": _clean_text(row.get("snippet")),
                }
            )
            if level == "high":
                stat["risk_high"] += 1
            elif level == "medium":
                stat["risk_medium"] += 1
        quality = self._summary.setdefault("quality", {})
        quality.update(
            {
                "audit_findings": findings_total,
                "severity": dict(severity),
                "documents_with_high_risk": sum(
                    1 for stat in self._stats.values() if stat["risk_high"] > 0
                ),
            }
        )

    def _load_pipeline_summary(self) -> None:
        path = self._path("pipeline_summary.json")
        if not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(raw, dict):
            return
        audit = raw.get("audit") if isinstance(raw.get("audit"), dict) else {}
        quality = self._summary.setdefault("quality", {})
        quality["execution_status"] = raw.get("execution_status")
        quality["quality_status"] = raw.get("quality_status")
        quality["completed_at"] = raw.get("completed_at")
        if audit:
            quality["audit_note"] = audit.get("note")
            if isinstance(audit.get("downstream"), dict):
                quality["downstream"] = audit.get("downstream")

    def _build_summary(self) -> None:
        label = self.dataset_dir.name
        if label in {"03_dataset", "dataset"} and self.dataset_dir.parent.name:
            label = self.dataset_dir.parent.name
        version_match = re.search(r"(v\d+)", label, flags=re.IGNORECASE)
        counts = {
            "documents": len(self._documents),
            "sections": sum(stat["sections"] for stat in self._stats.values()),
            "chunks": sum(stat["chunks"] for stat in self._stats.values()),
            "keypoints": sum(stat["keypoints"] for stat in self._stats.values()),
            "evidence": sum(stat["evidence"] for stat in self._stats.values()),
            "facts": 0,
        }
        self._summary = {
            "ok": True,
            "dataset": {
                "label": label,
                "version": version_match.group(1) if version_match else "",
                "indexed_at": self._indexed_at,
            },
            "counts": counts,
            "quality": {},
        }

    def _ensure_loaded(self) -> None:
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            self._ensure_files()
            started = time.time()
            self._indexed_at = time.strftime("%Y-%m-%d %H:%M:%S")
            self._load_documents()
            self._load_structure()
            self._build_summary()
            self._load_chunks()
            self._load_keypoints()
            self._load_evidence()
            self._load_facts()
            self._load_quality()
            self._load_pipeline_summary()
            # Recompute document-derived counts after all files are indexed.
            counts = self._summary["counts"]
            counts["documents"] = len(self._documents)
            counts["sections"] = sum(stat["sections"] for stat in self._stats.values())
            counts["chunks"] = sum(stat["chunks"] for stat in self._stats.values())
            counts["keypoints"] = sum(stat["keypoints"] for stat in self._stats.values())
            counts["evidence"] = sum(stat["evidence"] for stat in self._stats.values())
            self._summary["dataset"]["indexed_at"] = self._indexed_at
            self._summary["index"] = {
                "ready": True,
                "elapsed_seconds": round(time.time() - started, 3),
            }
            self._ready = True

    def _document_row(self, doc_id: int) -> Dict[str, Any]:
        document = self._documents[doc_id]
        stat = self._stats[doc_id]
        return {
            "doc_id": doc_id,
            "title": document["title"],
            "source_name": document["source_name"],
            "num_blocks": document["num_blocks"],
            "sections": stat["sections"],
            "paragraphs": stat["paragraphs"],
            "chunks": stat["chunks"],
            "keypoints": stat["keypoints"],
            "evidence": stat["evidence"],
            "facts": stat["facts"],
            "characters": stat["characters"],
            "pdf_page_max": stat["pdf_page_max"],
            "risk_high": stat["risk_high"],
            "risk_medium": stat["risk_medium"],
        }

    def summary(self) -> Dict[str, Any]:
        self._ensure_loaded()
        return json.loads(json.dumps(self._summary, ensure_ascii=False))

    def document_rows(self) -> List[Dict[str, Any]]:
        """Return detached document counters for management-layer overlays."""
        self._ensure_loaded()
        return [self._document_row(doc_id) for doc_id in self._document_order]

    def has_document(self, doc_id: int) -> bool:
        self._ensure_loaded()
        return int(doc_id) in self._documents

    def chunk_exists(self, chunk_uid: str) -> bool:
        self._ensure_loaded()
        return str(chunk_uid or "").strip() in self._chunk_uids

    def keypoint_exists(self, keypoint_uid: str) -> bool:
        self._ensure_loaded()
        return str(keypoint_uid or "").strip() in self._keypoint_uids

    def list_documents(
        self,
        *,
        query: str = "",
        page: int = 1,
        page_size: int = 15,
        sort: str = "doc_id",
    ) -> Dict[str, Any]:
        self._ensure_loaded()
        self.prewarm_asset_search_index()
        needle = _search_text(query)
        asset_search = (
            self.search_assets(needle, per_kind_limit=12) if needle else {
                "items": [],
                "counts": {},
                "total": 0,
                "document_counts": {},
            }
        )
        asset_doc_ids = set(asset_search.get("document_counts", {}))
        rows = []
        for doc_id in self._document_order:
            row = self._document_row(doc_id)
            if needle:
                title_match = bool(
                    _matching_field_labels(
                        needle,
                        (
                            ("文献编号", row["doc_id"]),
                            ("标题", row["title"]),
                            ("来源文件", row["source_name"]),
                        ),
                    )
                )
                asset_match_count = int(asset_search["document_counts"].get(doc_id, 0))
                if not title_match and not asset_match_count:
                    continue
                row["asset_match_count"] = asset_match_count
                row["search_match_source"] = "both" if title_match and asset_match_count else (
                    "metadata" if title_match else "content"
                )
            rows.append(row)

        safe_sort = sort if sort in {
            "doc_id",
            "title",
            "evidence",
            "facts",
            "risk",
        } else "doc_id"
        if safe_sort == "title":
            rows.sort(key=lambda row: (row["title"], row["doc_id"]))
        elif safe_sort == "evidence":
            rows.sort(key=lambda row: (-row["evidence"], -row["facts"], row["doc_id"]))
        elif safe_sort == "facts":
            rows.sort(key=lambda row: (-row["facts"], -row["evidence"], row["doc_id"]))
        elif safe_sort == "risk":
            rows.sort(
                key=lambda row: (
                    -row["risk_high"],
                    -row["risk_medium"],
                    row["doc_id"],
                )
            )
        else:
            rows.sort(key=lambda row: row["doc_id"])

        page_size = max(1, min(_as_int(page_size, 15), 100))
        total = len(rows)
        pages = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(_as_int(page, 1), pages))
        start = (page - 1) * page_size
        return {
            "ok": True,
            "items": rows[start : start + page_size],
            "pagination": {
                "page": page,
                "page_size": page_size,
                "total": total,
                "pages": pages,
            },
            "query": _clean_text(query),
            "sort": safe_sort,
            "asset_matches": asset_search["items"],
            "asset_match_counts": asset_search["counts"],
            "asset_match_total": asset_search["total"],
        }

    def prewarm_asset_search_index(self) -> None:
        self._ensure_loaded()
        with self._lock:
            if self._asset_search_index is not None:
                return
            if self._asset_search_thread and self._asset_search_thread.is_alive():
                return

            def build() -> None:
                with self._lock:
                    try:
                        self._ensure_asset_search_index()
                    except Exception:
                        pass

            thread = threading.Thread(
                target=build,
                name="kb-asset-search-index",
                daemon=True,
            )
            self._asset_search_thread = thread
            thread.start()

    def _ensure_asset_search_index(self) -> None:
        if self._asset_search_index is not None:
            return
        rows: List[tuple[Any, ...]] = []
        chunk_meta: Dict[str, Dict[str, Any]] = {}

        def add_row(
            kind: str,
            doc_id: int,
            uid: str,
            context_label: str,
            page_label: str,
            text: str,
            fields: tuple[tuple[str, Any], ...],
        ) -> None:
            document = self._documents.get(doc_id) or {}
            search_fields = tuple(
                (label, _clean_text(value), _search_text(value))
                for label, value in fields
                if _clean_text(value)
            )
            rows.append(
                (
                    kind,
                    doc_id,
                    str(document.get("title") or f"文献 {doc_id}"),
                    uid,
                    context_label,
                    page_label,
                    text,
                    search_fields,
                )
            )

        for _, row in self._iter_jsonl(self._path("04_chunks.jsonl")):
            item = self._chunk_public(row)
            uid = str(item["chunk_uid"] or "")
            doc_id = _as_int(item["doc_id"], -1)
            if not uid or doc_id < 0:
                continue
            title_path = " / ".join(item["title_path"])
            chunk_meta[uid] = item
            add_row(
                "chunks",
                doc_id,
                uid,
                title_path or item["title"],
                item["page_label"],
                item["content"],
                (
                    ("UID", uid),
                    ("章节标题", item["title"]),
                    ("章节路径", title_path),
                    ("正文", item["content"]),
                    ("页码", item["page_label"]),
                ),
            )

        for _, row in self._iter_jsonl(self._path("05_keypoints.jsonl")):
            item = self._keypoint_public(row)
            uid = str(item["keypoint_uid"] or "")
            doc_id = _as_int(item["doc_id"], -1)
            if not uid or doc_id < 0:
                continue
            chunk = chunk_meta.get(str(item["chunk_uid"])) or {}
            context_label = " / ".join(chunk.get("title_path") or []) or item["event_type_name"]
            add_row(
                "keypoints",
                doc_id,
                uid,
                context_label,
                item["page_label"] or str(chunk.get("page_label") or ""),
                item["summary"],
                (
                    ("UID", uid),
                    ("摘要", item["summary"]),
                    ("事件类型", item["event_type_name"]),
                    ("文本块 UID", item["chunk_uid"]),
                    ("章节路径", context_label),
                    ("页码", item["page_label"] or chunk.get("page_label")),
                ),
            )

        evidence_pages: Dict[str, tuple[int, int, str]] = {}
        for _, row in self._iter_jsonl(self._path("06_evidence.jsonl")):
            item = self._evidence_public(row)
            uid = str(item["evidence_uid"] or "")
            doc_id = _as_int(item["doc_id"], -1)
            if not uid or doc_id < 0:
                continue
            evidence_pages[uid] = (
                _as_int(item.get("pdf_page_start")),
                _as_int(item.get("pdf_page_end")),
                _page_label(item.get("pdf_page_start"), item.get("pdf_page_end")),
            )
            chunk = chunk_meta.get(str(item["chunk_uid"])) or {}
            context_label = " / ".join(chunk.get("title_path") or []) or item["event_type_name"]
            add_row(
                "evidence",
                doc_id,
                uid,
                context_label,
                str(item.get("page_label") or chunk.get("page_label") or ""),
                item["text"],
                (
                    ("UID", uid),
                    ("证据原文", item["text"]),
                    ("知识点摘要", item["keypoint_summary"]),
                    ("事件类型", item["event_type_name"]),
                    ("文本块 UID", item["chunk_uid"]),
                    ("章节路径", context_label),
                    ("页码", item.get("page_label") or chunk.get("page_label")),
                ),
            )

        for _, row in self._iter_jsonl(self._path("11_facts.jsonl")):
            item = self._fact_public(row)
            doc_id = -1
            for candidate in row.get("source_doc_ids") or []:
                doc_id = _as_int(candidate, -1)
                if doc_id >= 0:
                    break
            if doc_id < 0:
                continue
            evidence_uid = next(iter(item["source_evidence_uids"]), "")
            page_start, page_end, page_label = evidence_pages.get(evidence_uid, (0, 0, ""))
            uid = str(item["fact_id"] or "")
            if not uid:
                continue
            qualifier_text = "；".join(
                f"{key}={value}" for key, value in item["qualifiers"].items()
            )
            evidence_text = " ".join(item["evidence_texts"][:1])
            text = " · ".join(part for part in (item["s"], item["p"], item["o"]) if part)
            if evidence_text:
                text = f"{text} — {evidence_text}"
            add_row(
                "facts",
                doc_id,
                uid,
                qualifier_text or "结构化事实",
                page_label,
                text,
                (
                    ("事实 ID", uid),
                    ("主体", item["s"]),
                    ("谓词", item["p"]),
                    ("客体", item["o"]),
                    ("条件", qualifier_text),
                    *tuple(("来源证据", source_uid) for source_uid in item["source_evidence_uids"]),
                ),
            )

        self._asset_search_index = rows

    @staticmethod
    def _search_excerpt(text: str, needle: str, radius: int = 90, max_chars: int = 260) -> str:
        source = _clean_text(text)
        if not source or not needle:
            return source[:max_chars]
        position = _search_text(source).find(needle)
        if position < 0:
            return source[:max_chars] + ("…" if len(source) > max_chars else "")
        start = max(0, position - radius)
        end = min(len(source), position + len(needle) + max_chars - radius)
        return (
            ("…" if start > 0 else "")
            + source[start:end]
            + ("…" if end < len(source) else "")
        )

    def search_assets(self, query: str, *, per_kind_limit: int = 12) -> Dict[str, Any]:
        needle = _search_text(query)
        if not needle:
            return {"items": [], "counts": {}, "total": 0, "document_counts": {}}
        self._ensure_loaded()
        with self._lock:
            self._ensure_asset_search_index()
            index = self._asset_search_index or []
        counts: Counter[str] = Counter()
        document_counts: Counter[int] = Counter()
        items: List[Dict[str, Any]] = []
        limit = max(1, min(_as_int(per_kind_limit, 12), 50))
        for kind, doc_id, doc_title, uid, context_label, page_label, text, search_fields in index:
            matched = [
                (label, value)
                for label, value, normalised in search_fields
                if normalised == needle
            ]
            if not matched:
                continue
            counts[kind] += 1
            document_counts[doc_id] += 1
            if counts[kind] > limit:
                continue
            items.append(
                {
                    "kind": kind,
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "uid": uid,
                    "context_label": context_label,
                    "page_label": page_label,
                    "text": self._search_excerpt(text, needle),
                    "matched_fields": [label for label, _ in matched],
                    "matched_field": matched[0][0],
                    "matched_value": matched[0][1],
                }
            )
        return {
            "items": items,
            "counts": dict(counts),
            "total": sum(counts.values()),
            "document_counts": dict(document_counts),
        }

    def _read_rows_at_offsets(
        self, name: str, offsets: Iterable[int], limit: int
    ) -> List[Dict[str, Any]]:
        selected = list(offsets)[: max(0, limit)]
        if not selected:
            return []
        rows: List[Dict[str, Any]] = []
        with self._path(name).open("rb") as handle:
            for offset in selected:
                handle.seek(offset)
                raw = handle.readline()
                try:
                    row = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if isinstance(row, dict):
                    rows.append(row)
        return rows

    def _read_row_at(self, name: str, offset: int) -> Optional[Dict[str, Any]]:
        with self._path(name).open("rb") as handle:
            handle.seek(offset)
            raw = handle.readline()
        try:
            row = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return row if isinstance(row, dict) else None

    def evidence_row(self, evidence_uid: str) -> Optional[Dict[str, Any]]:
        self._ensure_loaded()
        offset = self._evidence_uid_offsets.get(str(evidence_uid or "").strip())
        if offset is None:
            return None
        return self._read_row_at("06_evidence.jsonl", offset)

    def fact_row(self, fact_id: Any) -> Optional[Dict[str, Any]]:
        self._ensure_loaded()
        offset = self._fact_id_offsets.get(str(fact_id or "").strip())
        if offset is None:
            return None
        return self._read_row_at("11_facts.jsonl", offset)

    def chunk_row(self, chunk_uid: str) -> Optional[Dict[str, Any]]:
        self._ensure_loaded()
        offset = self._chunk_uid_offsets.get(str(chunk_uid or "").strip())
        if offset is None:
            return None
        return self._read_row_at("04_chunks.jsonl", offset)

    def evidence_rows_for_document(self, doc_id: int) -> List[Dict[str, Any]]:
        self._ensure_loaded()
        return self._read_rows_at_offsets(
            "06_evidence.jsonl",
            self._evidence_offsets.get(int(doc_id), []),
            len(self._evidence_offsets.get(int(doc_id), [])),
        )

    def fact_rows_for_document(self, doc_id: int) -> List[Dict[str, Any]]:
        self._ensure_loaded()
        offsets = self._fact_offsets.get(int(doc_id), [])
        return self._read_rows_at_offsets("11_facts.jsonl", offsets, len(offsets))

    def chunk_rows_for_document(self, doc_id: int) -> List[Dict[str, Any]]:
        self._ensure_loaded()
        offsets = self._chunk_offsets.get(int(doc_id), [])
        return self._read_rows_at_offsets("04_chunks.jsonl", offsets, len(offsets))

    def risk_findings_for_document(self, doc_id: int) -> List[Dict[str, Any]]:
        """Return detached raw audit findings for a document."""
        self._ensure_loaded()
        return [dict(item) for item in self._risk_findings.get(int(doc_id), [])]

    def keypoint_rows_for_document(self, doc_id: int) -> List[Dict[str, Any]]:
        self._ensure_loaded()
        offsets = self._keypoint_offsets.get(int(doc_id), [])
        return self._read_rows_at_offsets("05_keypoints.jsonl", offsets, len(offsets))

    @property
    def max_fact_id(self) -> int:
        self._ensure_loaded()
        return int(self._max_fact_id)

    @staticmethod
    def _evidence_public(row: Dict[str, Any]) -> Dict[str, Any]:
        start = row.get("pdf_page_start")
        end = row.get("pdf_page_end")
        return {
            "evidence_uid": str(row.get("evidence_uid") or ""),
            "doc_id": _as_int(row.get("doc_id"), 0),
            "chunk_uid": str(row.get("chunk_uid") or ""),
            "keypoint_uid": str(row.get("keypoint_uid") or ""),
            "text": _clean_text(row.get("text")),
            "keypoint_summary": _clean_text(row.get("keypoint_summary")),
            "event_type_name": _clean_text(row.get("event_type_name")),
            "sentence_index_in_chunk": _as_int(row.get("sentence_index_in_chunk")),
            "pdf_page_start": start,
            "pdf_page_end": end,
            "page_label": _page_label(start, end),
        }

    @staticmethod
    def _fact_public(row: Dict[str, Any]) -> Dict[str, Any]:
        qualifiers = row.get("qualifiers")
        if not isinstance(qualifiers, dict):
            qualifiers = {}
        evidence_texts = row.get("evidence_texts")
        if not isinstance(evidence_texts, list):
            evidence_texts = []
        return {
            "fact_id": row.get("fact_id"),
            "s": _clean_text(row.get("s")),
            "p": _clean_text(row.get("p")),
            "o": _clean_text(row.get("o")),
            "qualifiers": {
                str(key): _clean_text(value)
                for key, value in qualifiers.items()
                if _clean_text(value)
            },
            "source_count": _as_int(row.get("source_count"), 1),
            "source_evidence_uids": [
                _clean_text(uid) for uid in (row.get("source_evidence_uids") or []) if _clean_text(uid)
            ],
            "evidence_texts": [_clean_text(text) for text in evidence_texts[:2] if _clean_text(text)],
        }

    @staticmethod
    def _chunk_public(row: Dict[str, Any]) -> Dict[str, Any]:
        title_path = row.get("title_path")
        if not isinstance(title_path, list):
            title_path = []
        start = row.get("pdf_page_start")
        end = row.get("pdf_page_end")
        return {
            "chunk_uid": str(row.get("chunk_uid") or ""),
            "doc_id": _as_int(row.get("doc_id"), 0),
            "chunk_id": _as_int(row.get("chunk_id")),
            "section_id": _as_int(row.get("section_id")),
            "title": _clean_text(row.get("title")),
            "title_path": [
                _clean_text(value) for value in title_path if _clean_text(value)
            ],
            "content": _clean_text(row.get("content")),
            "char_count": _as_int(row.get("char_count")),
            "split_index": _as_int(row.get("split_index")),
            "pdf_page_start": start,
            "pdf_page_end": end,
            "page_label": _page_label(start, end),
        }

    @staticmethod
    def _keypoint_public(row: Dict[str, Any]) -> Dict[str, Any]:
        sentence_ids = row.get("evidence_sentence_ids")
        if not isinstance(sentence_ids, list):
            sentence_ids = []
        start = row.get("pdf_page_start")
        end = row.get("pdf_page_end")
        return {
            "keypoint_uid": str(row.get("keypoint_uid") or ""),
            "doc_id": _as_int(row.get("doc_id"), 0),
            "chunk_uid": str(row.get("chunk_uid") or ""),
            "chunk_id": _as_int(row.get("chunk_id")),
            "keypoint_id": _as_int(row.get("keypoint_id")),
            "summary": _clean_text(row.get("summary")),
            "event_type_name": _clean_text(row.get("event_type_name")) or "其他",
            "evidence_sentence_ids": [
                _as_int(value) for value in sentence_ids if _as_int(value) > 0
            ],
            "pdf_page_start": start,
            "pdf_page_end": end,
            "page_label": _page_label(start, end),
        }

    @staticmethod
    def _risk_public(row: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "finding_id": _clean_text(row.get("finding_id"))
            or stable_risk_finding_id(row),
            "doc_id": _as_int(row.get("doc_id"), 0),
            "severity": _clean_text(row.get("severity")) or "unknown",
            "chunk_uid": _clean_text(row.get("chunk_uid")),
            "chunk_id": row.get("chunk_id"),
            "title_path": [
                _clean_text(value)
                for value in (row.get("title_path") or [])
                if _clean_text(value)
            ],
            "pdf_page_start": row.get("pdf_page_start"),
            "pdf_page_end": row.get("pdf_page_end"),
            "page_label": _page_label(row.get("pdf_page_start"), row.get("pdf_page_end")),
            "flags": [
                _clean_text(value)
                for value in (row.get("flags") or [])
                if _clean_text(value)
            ],
            "snippet": _clean_text(row.get("snippet")),
        }

    def _paginate_public_rows(
        self,
        rows: List[Dict[str, Any]],
        *,
        doc_id: int,
        kind: str,
        query: str,
        page: int,
        page_size: int,
    ) -> Dict[str, Any]:
        page_size = max(1, min(_as_int(page_size, 20), 100))
        total = len(rows)
        pages = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(_as_int(page, 1), pages))
        start = (page - 1) * page_size
        return {
            "ok": True,
            "items": rows[start : start + page_size],
            "pagination": {
                "page": page,
                "page_size": page_size,
                "total": total,
                "pages": pages,
            },
            "doc_id": int(doc_id),
            "kind": kind,
            "query": _clean_text(query),
        }

    def list_chunks(
        self,
        doc_id: int,
        *,
        page: int = 1,
        page_size: int = 20,
        query: str = "",
    ) -> Dict[str, Any]:
        self._ensure_loaded()
        if int(doc_id) not in self._documents:
            raise KeyError(doc_id)
        items = [
            self._chunk_public(row) for row in self.chunk_rows_for_document(doc_id)
        ]
        needle = _search_text(query)
        if needle:
            matched_items = []
            for item in items:
                labels = _matching_field_labels(
                    needle,
                    (
                        ("UID", item["chunk_uid"]),
                        ("章节标题", item["title"]),
                        ("章节路径", " / ".join(item["title_path"])),
                        ("正文", item["content"]),
                    ),
                )
                if labels:
                    item["match_fields"] = labels
                    matched_items.append(item)
            items = matched_items
        return self._paginate_public_rows(
            items,
            doc_id=doc_id,
            kind="chunks",
            query=query,
            page=page,
            page_size=page_size,
        )

    def list_keypoints(
        self,
        doc_id: int,
        *,
        page: int = 1,
        page_size: int = 20,
        query: str = "",
    ) -> Dict[str, Any]:
        self._ensure_loaded()
        if int(doc_id) not in self._documents:
            raise KeyError(doc_id)
        items = [
            self._keypoint_public(row) for row in self.keypoint_rows_for_document(doc_id)
        ]
        needle = _search_text(query)
        if needle:
            matched_items = []
            for item in items:
                labels = _matching_field_labels(
                    needle,
                    (
                        ("UID", item["keypoint_uid"]),
                        ("文本块 UID", item["chunk_uid"]),
                        ("摘要", item["summary"]),
                        ("事件类型", item["event_type_name"]),
                    ),
                )
                if labels:
                    item["match_fields"] = labels
                    matched_items.append(item)
            items = matched_items
        return self._paginate_public_rows(
            items,
            doc_id=doc_id,
            kind="keypoints",
            query=query,
            page=page,
            page_size=page_size,
        )

    def evidence_public(self, row: Dict[str, Any]) -> Dict[str, Any]:
        return self._evidence_public(row)

    def fact_public(self, row: Dict[str, Any]) -> Dict[str, Any]:
        return self._fact_public(row)

    def get_document(self, doc_id: int, *, preview_limit: int = 8) -> Dict[str, Any]:
        self._ensure_loaded()
        document = self._documents.get(doc_id)
        if document is None:
            raise KeyError(doc_id)
        row = self._document_row(doc_id)
        section_chunks = self._section_chunk_counts.get(doc_id, Counter())
        sections = []
        for section in self._sections.get(doc_id, []):
            item = dict(section)
            item["chunks"] = section_chunks.get(item["section_id"], 0)
            sections.append(item)
        evidence_rows = self._read_rows_at_offsets(
            "06_evidence.jsonl", self._evidence_offsets.get(doc_id, []), preview_limit
        )
        fact_rows = self._read_rows_at_offsets(
            "11_facts.jsonl", self._fact_offsets.get(doc_id, []), preview_limit
        )
        row["sections_tree"] = sections
        row["evidence_preview"] = [
            self._evidence_public(item) for item in evidence_rows
        ]
        row["facts_preview"] = [self._fact_public(item) for item in fact_rows]
        row["risk_findings"] = [
            self._risk_public(item)
            for item in self._risk_findings.get(doc_id, [])[:preview_limit]
        ]
        row["quality"] = {
            "risk_high": row["risk_high"],
            "risk_medium": row["risk_medium"],
            "has_high_risk": row["risk_high"] > 0,
        }
        return row


__all__ = [
    "KnowledgeBaseStore",
    "KnowledgeBaseUnavailable",
    "stable_risk_finding_id",
]
