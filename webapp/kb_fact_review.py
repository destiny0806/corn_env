#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Release-level review for facts introduced by an incremental import.

The live dataset is never modified here.  A release keeps an append-only
candidate ledger plus an append-only decision ledger.  Applying a completed
review rewrites only that release's ``11_facts.jsonl``.  Existing fact ids are
kept stable; new facts receive ids above the current maximum.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from kg_clean.id_utils import fact_key, ordered_qualifier_fields
from kg_clean.io_utils import read_json, read_jsonl
from kg_clean.output_paths import CHUNKS, DOCUMENTS, EVIDENCE, FACTS
from webapp.kb_release import ReleaseError, read_release, release_dir, safe_release_id, update_release_meta


REVIEW_DIRNAME = "review"
CANDIDATES_FILE = "fact_candidates.jsonl"
DECISIONS_FILE = "review_decisions.jsonl"
SUMMARY_FILE = "review_summary.json"
AUDIT_FILE = "review_audit.jsonl"
REVIEWED_FACTS_FILE = "11_facts_reviewed.jsonl"
LOCK_FILE = ".review.lock"

DECISION_ACTIONS = {"approve", "reject", "edit", "merge"}
CANDIDATE_TYPES = {
    "new_fact",
    "merge_source",
    "replace_source",
    "remove_fact",
    "conflict",
    "normalization_change",
}
TYPE_LABELS = {
    "new_fact": "新增事实",
    "merge_source": "合并来源",
    "replace_source": "替换来源",
    "remove_fact": "删除事实",
    "conflict": "数值/条件冲突",
    "normalization_change": "归一化变更",
}
RISK_LABELS = {"low": "低风险", "medium": "需复核", "high": "高风险"}
PAGE_FIELDS = (
    "pdf_page_start",
    "pdf_page_end",
    "page_start",
    "page_end",
    "pdf_page",
    "page",
)


class FactReviewError(RuntimeError):
    """Raised when a candidate ledger or decision is invalid."""


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _compact(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _unique(values: Iterable[Any]) -> List[str]:
    result: List[str] = []
    seen = set()
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    try:
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except OSError:
        pass


def _atomic_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        rows = read_jsonl(path)
    except Exception as exc:
        raise FactReviewError(f"无法读取审核账本：{path}") from exc
    return [dict(row) for row in rows if isinstance(row, dict)]


def _candidate_id(
    release_id: str,
    candidate_type: str,
    key: str,
    base_fact: Optional[Dict[str, Any]],
    proposed_fact: Optional[Dict[str, Any]],
) -> str:
    payload = json.dumps(
        [release_id, candidate_type, key, base_fact, proposed_fact],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return "fc_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _fact_identity(fact: Dict[str, Any]) -> str:
    key = _compact(fact.get("fact_key"))
    if key:
        return key
    qualifiers = fact.get("qualifiers") if isinstance(fact.get("qualifiers"), dict) else {}
    return fact_key(
        _compact(fact.get("s")),
        _compact(fact.get("p")),
        _compact(fact.get("o")),
        {str(name): _compact(value) for name, value in qualifiers.items()},
    )


def _source_set(fact: Dict[str, Any], field: str) -> set[str]:
    return {str(value) for value in (fact.get(field) or []) if str(value or "").strip()}


def _fact_sort_number(fact: Dict[str, Any]) -> int:
    return _as_int(fact.get("fact_id"))


def _numbers(value: Any) -> Tuple[str, ...]:
    return tuple(re.findall(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?(?:\s*[%％])?", str(value or "")))


def _qualifier_numbers(fact: Dict[str, Any]) -> Tuple[str, ...]:
    qualifiers = fact.get("qualifiers") if isinstance(fact.get("qualifiers"), dict) else {}
    values: List[str] = []
    for name in sorted(qualifiers):
        values.extend(_numbers(qualifiers.get(name)))
    return tuple(values)


def _document_map(dataset: Path) -> Dict[int, Dict[str, Any]]:
    rows = read_json(dataset / DOCUMENTS, default=[])
    if not isinstance(rows, list):
        return {}
    return {
        _as_int(row.get("doc_id")): row
        for row in rows
        if isinstance(row, dict) and _as_int(row.get("doc_id")) > 0
    }


def _evidence_index(dataset: Path) -> Dict[str, Dict[str, Any]]:
    documents = _document_map(dataset)
    chunks = {
        str(row.get("chunk_uid")): row
        for row in read_jsonl(dataset / CHUNKS)
        if isinstance(row, dict) and row.get("chunk_uid")
    }
    index: Dict[str, Dict[str, Any]] = {}
    for row in read_jsonl(dataset / EVIDENCE):
        if not isinstance(row, dict) or not row.get("evidence_uid"):
            continue
        doc_id = _as_int(row.get("doc_id"))
        chunk = chunks.get(str(row.get("chunk_uid") or ""), {})
        document = documents.get(doc_id, {})
        page = next((row.get(name) for name in PAGE_FIELDS if row.get(name) not in {None, ""}), None)
        page_end = next(
            (row.get(name) for name in ("pdf_page_end", "page_end") if row.get(name) not in {None, ""}),
            page,
        )
        index[str(row["evidence_uid"])] = {
            "evidence_uid": str(row["evidence_uid"]),
            "doc_id": doc_id,
            "doc_title": str(document.get("doc_title") or document.get("title") or ""),
            "chunk_uid": str(row.get("chunk_uid") or ""),
            "section_title": str(chunk.get("title") or ""),
            "title_path": list(chunk.get("title_path") or []),
            "page_start": page,
            "page_end": page_end,
            "text": str(row.get("text") or ""),
        }
    return index


def _evidence_context(fact: Dict[str, Any], evidence_index: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for uid in fact.get("source_evidence_uids") or []:
        item = evidence_index.get(str(uid))
        if item:
            result.append(dict(item))
    if result:
        return result[:12]
    texts = [str(text) for text in (fact.get("evidence_texts") or []) if str(text or "").strip()]
    return [
        {
            "evidence_uid": "",
            "doc_id": _as_int((fact.get("source_doc_ids") or [0])[0]),
            "doc_title": "",
            "chunk_uid": "",
            "section_title": "",
            "title_path": [],
            "page_start": None,
            "page_end": None,
            "text": text,
        }
        for text in texts[:12]
    ]


def _candidate_risk(
    candidate_type: str,
    base_fact: Optional[Dict[str, Any]],
    proposed_fact: Optional[Dict[str, Any]],
) -> Tuple[str, bool, List[str], str]:
    warnings: List[str] = []
    if candidate_type == "remove_fact":
        return "high", True, ["该事实将从发布版本中移除"], "基线事实在新构建结果中缺失"
    if candidate_type == "replace_source":
        return "high", True, ["原有证据来源减少"], "同一事实的来源链发生变化"
    if candidate_type == "conflict":
        return "high", True, ["相同主谓下出现不同的数值或条件"], "需要人工确认是否应作为独立事实保留"
    if candidate_type == "merge_source":
        return "low", False, [], "新文献为已有事实增加了证据来源"
    if candidate_type == "normalization_change":
        return "medium", True, ["归一化结果可能改变事实归并"], "需要确认词项映射"

    reason = "新文献产生的新事实"
    risk = "medium"
    blocking = False
    if base_fact and proposed_fact:
        base_numbers = set(_numbers(base_fact.get("o"))) | set(_qualifier_numbers(base_fact))
        proposed_numbers = set(_numbers(proposed_fact.get("o"))) | set(_qualifier_numbers(proposed_fact))
        if base_numbers and proposed_numbers and base_numbers != proposed_numbers:
            risk, blocking = "high", True
            warnings.append("同主谓事实的数值或条件集合发生变化")
    doc_ids = proposed_fact.get("source_doc_ids") if proposed_fact else []
    if doc_ids:
        reason += f"；来源文献 {', '.join(f'#{_as_int(value)}' for value in doc_ids[:6])}"
    return risk, blocking, warnings, reason


def _find_related_conflicts(
    proposed: Dict[str, Any],
    base_facts: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    s = _compact(proposed.get("s"))
    p = _compact(proposed.get("p"))
    o = _compact(proposed.get("o"))
    numbers = set(_numbers(o)) | set(_qualifier_numbers(proposed))
    related: List[Dict[str, Any]] = []
    for base in base_facts:
        if _compact(base.get("s")) != s or _compact(base.get("p")) != p:
            continue
        if _compact(base.get("o")) == o:
            continue
        base_numbers = set(_numbers(base.get("o"))) | set(_qualifier_numbers(base))
        if numbers and base_numbers:
            related.append(base)
    return related[:8]


def _candidate_payload(
    *,
    release_id: str,
    candidate_type: str,
    base_fact: Optional[Dict[str, Any]],
    proposed_fact: Optional[Dict[str, Any]],
    evidence_index: Dict[str, Dict[str, Any]],
    conflicts: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    reference = proposed_fact or base_fact or {}
    key = _fact_identity(reference)
    risk, blocking, warnings, reason = _candidate_risk(candidate_type, base_fact, proposed_fact)
    related = conflicts or []
    if related:
        warnings.append(
            "可能冲突的既有事实："
            + "；".join(
                f"#{_as_int(row.get('fact_id'))} {row.get('s')} {row.get('p')} {row.get('o')}"
                for row in related[:4]
            )
        )
    return {
        "candidate_id": _candidate_id(
            release_id,
            candidate_type,
            key,
            base_fact,
            proposed_fact,
        ),
        "release_id": release_id,
        "type": candidate_type,
        "type_label": TYPE_LABELS[candidate_type],
        "risk": risk,
        "risk_label": RISK_LABELS[risk],
        "blocking": blocking,
        "status": "pending",
        "reason": reason,
        "warnings": _unique(warnings),
        "fact_key": key,
        "base_fact_id": _as_int((base_fact or {}).get("fact_id")) or None,
        "release_fact_id": _as_int((proposed_fact or {}).get("fact_id")) or None,
        "base_fact": base_fact,
        "proposed_fact": proposed_fact,
        "conflict_with": [
            {
                "fact_id": _as_int(row.get("fact_id")),
                "s": row.get("s"),
                "p": row.get("p"),
                "o": row.get("o"),
                "qualifiers": row.get("qualifiers") or {},
            }
            for row in related
        ],
        "source_doc_ids": sorted(
            {
                _as_int(value)
                for value in ((proposed_fact or base_fact or {}).get("source_doc_ids") or [])
                if _as_int(value) > 0
            }
        ),
        "evidence_context": _evidence_context(reference, evidence_index),
        "created_at": _now(),
    }


def build_fact_candidates(
    release_path: Path | str,
    *,
    base_dataset_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    root = Path(release_path).expanduser().resolve()
    meta = read_release(root)
    release_id = safe_release_id(str(meta.get("release_id") or root.name))
    release_dataset = root / "03_dataset"
    base_value = base_dataset_dir or meta.get("source_dataset")
    if not base_value:
        raise FactReviewError("发布元数据缺少 source_dataset，无法生成事实候选")
    base_dataset = Path(str(base_value)).expanduser().resolve()
    if not (release_dataset / FACTS).is_file():
        raise FactReviewError(f"发布事实表不存在：{release_dataset / FACTS}")

    base_rows = (
        [dict(row) for row in read_jsonl(base_dataset / FACTS) if isinstance(row, dict)]
        if (base_dataset / FACTS).is_file()
        else []
    )
    proposed_rows = [dict(row) for row in read_jsonl(release_dataset / FACTS) if isinstance(row, dict)]
    base_by_key = {_fact_identity(row): row for row in base_rows}
    proposed_by_key = {_fact_identity(row): row for row in proposed_rows}
    evidence_index = _evidence_index(release_dataset)

    candidates: List[Dict[str, Any]] = []
    for key in sorted(set(proposed_by_key) - set(base_by_key)):
        proposed = proposed_by_key[key]
        conflicts = _find_related_conflicts(proposed, base_rows)
        candidate_type = "conflict" if conflicts else "new_fact"
        candidates.append(
            _candidate_payload(
                release_id=release_id,
                candidate_type=candidate_type,
                base_fact=None,
                proposed_fact=proposed,
                evidence_index=evidence_index,
                conflicts=conflicts,
            )
        )

    for key in sorted(set(base_by_key) & set(proposed_by_key)):
        base = base_by_key[key]
        proposed = proposed_by_key[key]
        base_evidence = _source_set(base, "source_evidence_uids")
        proposed_evidence = _source_set(proposed, "source_evidence_uids")
        if base_evidence == proposed_evidence:
            continue
        candidate_type = "merge_source" if proposed_evidence > base_evidence else "replace_source"
        candidates.append(
            _candidate_payload(
                release_id=release_id,
                candidate_type=candidate_type,
                base_fact=base,
                proposed_fact=proposed,
                evidence_index=evidence_index,
            )
        )

    for key in sorted(set(base_by_key) - set(proposed_by_key)):
        base = base_by_key[key]
        candidates.append(
            _candidate_payload(
                release_id=release_id,
                candidate_type="remove_fact",
                base_fact=base,
                proposed_fact=None,
                evidence_index=evidence_index,
            )
        )

    candidates.sort(
        key=lambda row: (
            {"high": 0, "medium": 1, "low": 2}.get(str(row.get("risk")), 9),
            str(row.get("type")),
            str(row.get("fact_key")),
        )
    )
    review = root / REVIEW_DIRNAME
    review.mkdir(parents=True, exist_ok=True)
    _atomic_jsonl(review / CANDIDATES_FILE, candidates)
    if not (review / DECISIONS_FILE).exists():
        _atomic_jsonl(review / DECISIONS_FILE, [])
    _atomic_json(
        review / SUMMARY_FILE,
        _build_summary(
            release_id=release_id,
            candidates=candidates,
            decisions=[],
            base_fact_count=len(base_rows),
            proposed_fact_count=len(proposed_rows),
            applied=not candidates,
        ),
    )
    update_release_meta(
        root,
        review_state="pending" if candidates else "not_required",
        review_candidate_count=len(candidates),
        review_updated_at=_now(),
    )
    return {
        "ok": True,
        "release_id": release_id,
        "candidate_count": len(candidates),
        "base_fact_count": len(base_rows),
        "proposed_fact_count": len(proposed_rows),
        "candidates_path": str(review / CANDIDATES_FILE),
    }


def _latest_decisions(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    latest: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        candidate_id = str(row.get("candidate_id") or "").strip()
        if candidate_id:
            latest[candidate_id] = dict(row)
    return latest


def _effective_status(candidate: Dict[str, Any], decision: Optional[Dict[str, Any]]) -> str:
    if not decision:
        return "pending"
    action = str(decision.get("action") or "")
    return {
        "approve": "approved",
        "reject": "rejected",
        "edit": "edited",
        "merge": "merged",
    }.get(action, "pending")


def _enrich_candidates(
    candidates: Iterable[Dict[str, Any]],
    decisions: Iterable[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    latest = _latest_decisions(decisions)
    result: List[Dict[str, Any]] = []
    for candidate in candidates:
        row = dict(candidate)
        decision = latest.get(str(row.get("candidate_id") or ""))
        row["decision"] = decision
        row["status"] = _effective_status(row, decision)
        result.append(row)
    return result


def _build_summary(
    *,
    release_id: str,
    candidates: List[Dict[str, Any]],
    decisions: List[Dict[str, Any]],
    base_fact_count: int,
    proposed_fact_count: int,
    applied: bool,
    applied_at: Optional[str] = None,
    applied_by: Optional[str] = None,
    final_fact_count: Optional[int] = None,
) -> Dict[str, Any]:
    rows = _enrich_candidates(candidates, decisions)
    status_counts: Dict[str, int] = {}
    type_counts: Dict[str, int] = {}
    risk_counts: Dict[str, int] = {}
    for row in rows:
        status = str(row.get("status") or "pending")
        status_counts[status] = status_counts.get(status, 0) + 1
        candidate_type = str(row.get("type") or "unknown")
        type_counts[candidate_type] = type_counts.get(candidate_type, 0) + 1
        risk = str(row.get("risk") or "unknown")
        risk_counts[risk] = risk_counts.get(risk, 0) + 1
    pending = status_counts.get("pending", 0)
    blocking_pending = sum(1 for row in rows if row.get("blocking") and row.get("status") == "pending")
    planned_changes = sum(
        1
        for row in rows
        if row.get("status") in {"approved", "edited", "merged"}
    )
    return {
        "ok": True,
        "release_id": release_id,
        "generated_at": _now(),
        "total": len(rows),
        "status_counts": status_counts,
        "type_counts": type_counts,
        "risk_counts": risk_counts,
        "blocking_total": sum(1 for row in rows if row.get("blocking")),
        "blocking_pending": blocking_pending,
        "pending": pending,
        "planned_changes": planned_changes,
        "base_fact_count": int(base_fact_count),
        "proposed_fact_count": int(proposed_fact_count),
        "final_fact_count": final_fact_count,
        "review_required": pending > 0,
        "can_apply": bool(rows) and pending == 0 and not applied,
        "can_publish": bool(applied and pending == 0),
        "applied": bool(applied),
        "applied_at": applied_at,
        "applied_by": applied_by,
    }


class FactReviewStore:
    """Read and mutate the review ledger stored inside one release."""

    def __init__(self, release_root: Path | str):
        self.release_root = Path(release_root).expanduser().resolve()
        self._lock = threading.RLock()

    def _root(self, release_id: str) -> Path:
        root = release_dir(self.release_root, release_id)
        if not root.is_dir():
            raise FactReviewError(f"发布目录不存在：{root}")
        return root

    def _review(self, release_id: str) -> Path:
        return self._root(release_id) / REVIEW_DIRNAME

    @contextlib.contextmanager
    def _exclusive(self, release_id: str):
        root = self._root(release_id)
        lock_path = root / REVIEW_DIRNAME / LOCK_FILE
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with lock_path.open("a+", encoding="utf-8") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield root
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _load(self, release_id: str) -> Tuple[Path, List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        root = self._root(release_id)
        review = root / REVIEW_DIRNAME
        candidate_path = review / CANDIDATES_FILE
        if not candidate_path.is_file():
            raise FactReviewError("该发布还没有事实审核账本")
        candidates = _read_rows(candidate_path)
        decisions = _read_rows(review / DECISIONS_FILE)
        summary = read_json(review / SUMMARY_FILE, default={}) or {}
        return root, candidates, decisions, summary

    def summary(self, release_id: str) -> Dict[str, Any]:
        _, candidates, decisions, previous = self._load(release_id)
        meta = read_release(self._root(release_id))
        applied = bool(previous.get("applied"))
        return _build_summary(
            release_id=safe_release_id(release_id),
            candidates=candidates,
            decisions=decisions,
            base_fact_count=_as_int(previous.get("base_fact_count")),
            proposed_fact_count=_as_int(previous.get("proposed_fact_count")),
            applied=applied,
            applied_at=previous.get("applied_at"),
            applied_by=previous.get("applied_by"),
            final_fact_count=_as_int(previous.get("final_fact_count")) or (meta.get("final_fact_count") if applied else None),
        )

    def list_candidates(
        self,
        release_id: str,
        *,
        status: str = "",
        candidate_type: str = "",
        risk: str = "",
        query: str = "",
        page: int = 1,
        page_size: int = 25,
    ) -> Dict[str, Any]:
        _, candidates, decisions, _ = self._load(release_id)
        rows = _enrich_candidates(candidates, decisions)
        status = str(status or "").strip()
        candidate_type = str(candidate_type or "").strip()
        risk = str(risk or "").strip()
        needle = _compact(query).casefold()
        if status:
            rows = [row for row in rows if row.get("status") == status]
        if candidate_type:
            rows = [row for row in rows if row.get("type") == candidate_type]
        if risk:
            rows = [row for row in rows if row.get("risk") == risk]
        if needle:
            def matches(row: Dict[str, Any]) -> bool:
                fact = row.get("proposed_fact") or row.get("base_fact") or {}
                values = [
                    row.get("candidate_id"),
                    row.get("fact_key"),
                    row.get("reason"),
                    row.get("base_fact_id"),
                    row.get("release_fact_id"),
                    fact.get("s"),
                    fact.get("p"),
                    fact.get("o"),
                ]
                values.extend(f"#{_as_int(value)}" for value in (row.get("source_doc_ids") or []))
                values.extend(item.get("text") for item in (row.get("evidence_context") or []))
                return needle in _compact(" ".join(str(value or "") for value in values)).casefold()
            rows = [row for row in rows if matches(row)]
        page_size = max(1, min(int(page_size), 100))
        total = len(rows)
        pages = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(int(page), pages))
        start = (page - 1) * page_size
        items = []
        for row in rows[start : start + page_size]:
            item = {key: value for key, value in row.items() if key not in {"base_fact", "proposed_fact", "evidence_context"}}
            fact = row.get("proposed_fact") or row.get("base_fact") or {}
            item.update(
                {
                    "s": fact.get("s"),
                    "p": fact.get("p"),
                    "o": fact.get("o"),
                    "qualifiers": fact.get("qualifiers") or {},
                    "source_count": fact.get("source_count"),
                    "evidence_count": len(row.get("evidence_context") or []),
                }
            )
            items.append(item)
        return {
            "ok": True,
            "release_id": safe_release_id(release_id),
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "pages": pages,
            "filters": {
                "status": status,
                "type": candidate_type,
                "risk": risk,
                "query": query,
            },
        }

    def get_candidate(self, release_id: str, candidate_id: str) -> Dict[str, Any]:
        _, candidates, decisions, _ = self._load(release_id)
        rows = _enrich_candidates(candidates, decisions)
        for row in rows:
            if str(row.get("candidate_id")) == str(candidate_id):
                return {"ok": True, "item": row}
        raise KeyError(candidate_id)

    def decide(
        self,
        release_id: str,
        *,
        candidate_ids: Iterable[str],
        action: str,
        actor: str,
        note: str = "",
        edited_fact: Optional[Dict[str, Any]] = None,
        target_fact_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        action = str(action or "").strip()
        if action not in DECISION_ACTIONS:
            raise FactReviewError(f"不支持的审核动作：{action}")
        ids = _unique(candidate_ids)
        if not ids:
            raise FactReviewError("至少选择一个候选事实")
        if action in {"edit", "merge"} and len(ids) != 1:
            raise FactReviewError("编辑或合并一次只能处理一个候选事实")
        if action in {"edit", "merge"} and not _compact(note):
            raise FactReviewError("编辑或合并必须填写审核说明")
        if edited_fact is not None and action != "edit":
            raise FactReviewError("只有编辑动作可以提交 edited_fact")
        if target_fact_id is not None and action != "merge":
            raise FactReviewError("只有合并动作可以指定 target_fact_id")

        with self._exclusive(release_id) as root:
            review = root / REVIEW_DIRNAME
            candidates = _read_rows(review / CANDIDATES_FILE)
            decisions = _read_rows(review / DECISIONS_FILE)
            current = _enrich_candidates(candidates, decisions)
            by_id = {str(row.get("candidate_id")): row for row in current}
            chosen = []
            for candidate_id in ids:
                row = by_id.get(candidate_id)
                if row is None:
                    raise FactReviewError(f"候选事实不存在：{candidate_id}")
                if row.get("status") != "pending":
                    raise FactReviewError(f"候选事实已审核：{candidate_id}")
                chosen.append(row)
            if edited_fact is not None:
                fact = chosen[0].get("proposed_fact") or chosen[0].get("base_fact") or {}
                for field in ("s", "p", "o"):
                    if not _compact(edited_fact.get(field)):
                        raise FactReviewError(f"编辑后的事实缺少 {field}")
                qualifiers = edited_fact.get("qualifiers")
                if qualifiers is not None and not isinstance(qualifiers, dict):
                    raise FactReviewError("qualifiers 必须是对象")
                edited = dict(fact)
                edited["s"] = _compact(edited_fact.get("s"))
                edited["p"] = _compact(edited_fact.get("p"))
                edited["o"] = _compact(edited_fact.get("o"))
                if qualifiers is not None:
                    ordered = ordered_qualifier_fields(qualifiers)
                    edited["qualifiers"] = {name: _compact(qualifiers.get(name)) for name in ordered}
                edited["fact_key"] = fact_key(
                    edited["s"], edited["p"], edited["o"], edited.get("qualifiers") or {}
                )
                edited_fact = edited
            if target_fact_id is not None:
                base_dataset = Path(str(read_release(root).get("source_dataset") or "")).expanduser().resolve()
                base_facts = [
                    dict(row)
                    for row in read_jsonl(base_dataset / FACTS)
                    if isinstance(row, dict)
                ]
                if not any(_as_int(row.get("fact_id")) == _as_int(target_fact_id) for row in base_facts):
                    raise FactReviewError(f"合并目标事实不存在：{target_fact_id}")

            now = _now()
            written = []
            for row in chosen:
                decision = {
                    "schema_version": 1,
                    "decision_id": f"fd_{int(time.time() * 1000)}_{hashlib.sha256((str(row['candidate_id']) + now + action).encode()).hexdigest()[:8]}",
                    "release_id": safe_release_id(release_id),
                    "candidate_id": row["candidate_id"],
                    "action": action,
                    "actor": str(actor or "系统管理员")[:160],
                    "note": _compact(note)[:2000],
                    "edited_fact": edited_fact if action == "edit" else None,
                    "target_fact_id": _as_int(target_fact_id) if action == "merge" else None,
                    "created_at": now,
                }
                _append_jsonl(review / DECISIONS_FILE, decision)
                written.append(decision)
            decisions.extend(written)
            previous = read_json(review / SUMMARY_FILE, default={}) or {}
            summary = _build_summary(
                release_id=safe_release_id(release_id),
                candidates=candidates,
                decisions=decisions,
                base_fact_count=_as_int(previous.get("base_fact_count")),
                proposed_fact_count=_as_int(previous.get("proposed_fact_count")),
                applied=False,
            )
            _atomic_json(review / SUMMARY_FILE, summary)
            update_release_meta(
                root,
                review_state="ready_to_apply" if summary["can_apply"] else "pending",
                review_updated_at=now,
            )
            _append_jsonl(
                review / AUDIT_FILE,
                {
                    "event": "review_decision",
                    "actor": str(actor or "系统管理员")[:160],
                    "decision_ids": [row["decision_id"] for row in written],
                    "candidate_ids": ids,
                    "action": action,
                    "note": _compact(note)[:2000],
                    "created_at": now,
                },
            )
            return {"ok": True, "count": len(written), "items": written, "summary": summary}

    def apply(self, release_id: str, *, actor: str) -> Dict[str, Any]:
        with self._exclusive(release_id) as root:
            review = root / REVIEW_DIRNAME
            candidates = _read_rows(review / CANDIDATES_FILE)
            decisions = _read_rows(review / DECISIONS_FILE)
            current = _enrich_candidates(candidates, decisions)
            previous = read_json(review / SUMMARY_FILE, default={}) or {}
            if previous.get("applied"):
                raise FactReviewError("该发布的事实审核已经应用")
            pending = [row for row in current if row.get("status") == "pending"]
            if pending:
                raise FactReviewError(f"仍有 {len(pending)} 条事实候选待审核，不能应用")

            dataset = root / "03_dataset"
            base_dataset = Path(str(read_release(root).get("source_dataset") or "")).expanduser().resolve()
            base_facts = (
                [dict(row) for row in read_jsonl(base_dataset / FACTS) if isinstance(row, dict)]
                if (base_dataset / FACTS).is_file()
                else []
            )
            proposed_facts = [dict(row) for row in read_jsonl(dataset / FACTS) if isinstance(row, dict)]
            proposed_by_key = {_fact_identity(row): row for row in proposed_facts}
            base_by_key = {_fact_identity(row): row for row in base_facts}

            final_by_key: Dict[str, Dict[str, Any]] = {key: dict(row) for key, row in base_by_key.items()}
            max_fact_id = max((_fact_sort_number(row) for row in base_facts), default=0)
            used_ids = {_fact_sort_number(row) for row in base_facts if _fact_sort_number(row) > 0}

            def allocate_id(preferred: Any = None) -> int:
                nonlocal max_fact_id
                max_fact_id += 1
                while max_fact_id in used_ids:
                    max_fact_id += 1
                used_ids.add(max_fact_id)
                return max_fact_id

            def merge_fact(target: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
                merged = dict(target)
                for field in (
                    "source_triple_uids",
                    "source_evidence_uids",
                    "source_keypoint_uids",
                    "source_chunk_uids",
                    "evidence_texts",
                ):
                    merged[field] = _unique(list(target.get(field) or []) + list(incoming.get(field) or []))
                merged["source_doc_ids"] = sorted(
                    {
                        _as_int(value)
                        for value in (list(target.get("source_doc_ids") or []) + list(incoming.get("source_doc_ids") or []))
                        if _as_int(value) > 0
                    }
                )
                merged["source_count"] = len(merged.get("source_triple_uids") or [])
                return merged

            applied_changes: List[Dict[str, Any]] = []
            for row in current:
                candidate_type = str(row.get("type") or "")
                status = str(row.get("status") or "")
                decision = row.get("decision") or {}
                base = row.get("base_fact")
                proposed = row.get("proposed_fact")
                if status == "rejected":
                    continue
                if status not in {"approved", "edited", "merged"}:
                    continue
                action = str(decision.get("action") or "approve")
                if action == "edit":
                    proposed = dict(decision.get("edited_fact") or proposed or {})
                if action == "merge":
                    target_id = _as_int(decision.get("target_fact_id"))
                    target_key = next(
                        (key for key, fact in final_by_key.items() if _fact_sort_number(fact) == target_id),
                        None,
                    )
                    if target_key is None:
                        raise FactReviewError(f"合并目标事实不存在：{target_id}")
                    incoming = proposed or base
                    if not incoming:
                        raise FactReviewError("合并没有可用的来源事实")
                    final_by_key[target_key] = merge_fact(final_by_key[target_key], incoming)
                    if base:
                        base_key = _fact_identity(base)
                        if base_key in final_by_key and _fact_sort_number(final_by_key[base_key]) != target_id:
                            final_by_key.pop(base_key, None)
                    applied_changes.append({"candidate_id": row.get("candidate_id"), "action": "merge"})
                    continue

                if candidate_type == "remove_fact":
                    if base:
                        final_by_key.pop(_fact_identity(base), None)
                    applied_changes.append({"candidate_id": row.get("candidate_id"), "action": "remove"})
                    continue

                incoming = proposed or base
                if not incoming:
                    continue
                key = _fact_identity(incoming)
                if candidate_type in {"merge_source", "replace_source", "normalization_change"} and base:
                    old_key = _fact_identity(base)
                    fact = dict(incoming)
                    fact["fact_id"] = _fact_sort_number(base)
                    if old_key != key:
                        final_by_key.pop(old_key, None)
                    final_by_key[key] = fact
                else:
                    existing_key = key if key in final_by_key else None
                    if existing_key:
                        final_by_key[existing_key] = merge_fact(final_by_key[existing_key], incoming)
                    else:
                        fact = dict(incoming)
                        fact["fact_id"] = allocate_id(fact.get("fact_id"))
                        final_by_key[key] = fact
                applied_changes.append({"candidate_id": row.get("candidate_id"), "action": status})

            final_facts = sorted(
                final_by_key.values(),
                key=lambda row: (_fact_sort_number(row) <= 0, _fact_sort_number(row), _fact_identity(row)),
            )
            expected_docs = {
                _as_int(row.get("doc_id"))
                for row in read_json(dataset / DOCUMENTS, default=[])
                if isinstance(row, dict) and _as_int(row.get("doc_id")) > 0
            }
            evidence_uids = {
                str(row.get("evidence_uid"))
                for row in read_jsonl(dataset / EVIDENCE)
                if isinstance(row, dict) and row.get("evidence_uid")
            }
            chunk_uids = {
                str(row.get("chunk_uid"))
                for row in read_jsonl(dataset / CHUNKS)
                if isinstance(row, dict) and row.get("chunk_uid")
            }
            errors: List[str] = []
            for fact in final_facts:
                fact_id = fact.get("fact_id")
                if any(str(uid) not in evidence_uids for uid in (fact.get("source_evidence_uids") or [])):
                    errors.append(f"事实 {fact_id} 引用了不存在的 evidence_uid")
                    break
                if any(str(uid) not in chunk_uids for uid in (fact.get("source_chunk_uids") or [])):
                    errors.append(f"事实 {fact_id} 引用了不存在的 chunk_uid")
                    break
                if expected_docs and any(_as_int(doc_id) not in expected_docs for doc_id in (fact.get("source_doc_ids") or [])):
                    errors.append(f"事实 {fact_id} 引用了发布目标之外的文献")
                    break
            if errors:
                raise FactReviewError("审核后事实表校验失败：" + "；".join(errors[:5]))
            _atomic_jsonl(dataset / FACTS, final_facts)
            _atomic_jsonl(review / REVIEWED_FACTS_FILE, final_facts)
            compatibility = dataset / "_compat" / "all_facts.jsonl"
            if compatibility.parent.is_dir():
                _atomic_jsonl(compatibility, final_facts)

            now = _now()
            summary = _build_summary(
                release_id=safe_release_id(release_id),
                candidates=candidates,
                decisions=decisions,
                base_fact_count=_as_int(previous.get("base_fact_count")),
                proposed_fact_count=_as_int(previous.get("proposed_fact_count")),
                applied=True,
                applied_at=now,
                applied_by=str(actor or "系统管理员")[:160],
                final_fact_count=len(final_facts),
            )
            _atomic_json(review / SUMMARY_FILE, summary)
            update_release_meta(
                root,
                review_state="applied",
                review_applied_at=now,
                review_applied_by=str(actor or "系统管理员")[:160],
                final_fact_count=len(final_facts),
            )
            _append_jsonl(
                review / AUDIT_FILE,
                {
                    "event": "review_applied",
                    "actor": str(actor or "系统管理员")[:160],
                    "changes": applied_changes,
                    "base_fact_count": len(base_facts),
                    "final_fact_count": len(final_facts),
                    "created_at": now,
                },
            )
            return {
                "ok": True,
                "release_id": safe_release_id(release_id),
                "summary": summary,
                "facts_path": str(dataset / FACTS),
                "changes": applied_changes,
            }


def assert_release_review_ready(release_path: Path | str) -> None:
    """Block publication of a release whose fact review is not applied."""
    root = Path(release_path).expanduser().resolve()
    candidate_path = root / REVIEW_DIRNAME / CANDIDATES_FILE
    if not candidate_path.is_file():
        return
    release_id = safe_release_id(str(read_release(root).get("release_id") or root.name))
    store = FactReviewStore(root.parent)
    summary = store.summary(release_id)
    if summary.get("pending"):
        raise ReleaseError(f"仍有 {summary['pending']} 条事实候选待审核，不能发布")
    if not summary.get("applied"):
        raise ReleaseError("事实审核尚未应用，不能发布该版本")
    if not summary.get("can_publish"):
        raise ReleaseError("事实审核未达到可发布状态")


__all__ = [
    "CANDIDATES_FILE",
    "DECISIONS_FILE",
    "FactReviewError",
    "FactReviewStore",
    "REVIEW_DIRNAME",
    "SUMMARY_FILE",
    "TYPE_LABELS",
    "assert_release_review_ready",
    "build_fact_candidates",
]
