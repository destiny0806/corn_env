#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Auditable draft edits for the knowledge-base management workspace.

The web management page must never mutate an active JSONL corpus or its vector
index in place.  This module stores a small overlay of pending evidence/fact
edits, applies that overlay only to administrator read models, and leaves R13
retrieval untouched until a rebuilt release is published.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import re
import threading
import time
import uuid
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from kg_clean.text_utils import split_sentences
from webapp.knowledge_base import (
    KnowledgeBaseStore,
    _as_int,
    _clean_text,
    _matching_field_labels,
    _search_text,
)


class DraftEditError(ValueError):
    """A draft request violates the management-layer contract."""


class DraftConflictError(DraftEditError):
    """A draft request conflicts with references in the effective dataset."""


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _dataset_key(store: KnowledgeBaseStore) -> str:
    raw = str(store.dataset_dir.expanduser().resolve()).encode("utf-8")
    return sha256(raw).hexdigest()[:16]


def _bounded_text(value: Any, field: str, limit: int, *, required: bool = False) -> str:
    text = _clean_text(value)
    if required and not text:
        raise DraftEditError(f"{field}不能为空")
    if len(text) > limit:
        raise DraftEditError(f"{field}不能超过 {limit} 个字符")
    return text


def _page_number(value: Any, field: str) -> int:
    try:
        number = int(value or 0)
    except (TypeError, ValueError) as exc:
        raise DraftEditError(f"{field}必须是整数") from exc
    if number < 0 or number > 100000:
        raise DraftEditError(f"{field}超出有效范围")
    return number


class KnowledgeBaseDraftStore:
    """File-backed draft overlay guarded by process and advisory locks."""

    def __init__(self, import_dir: Path | str):
        self.root = Path(import_dir).expanduser().resolve() / "kb_edit_drafts"
        self.state_path = self.root / "drafts.json"
        self.audit_path = self.root / "draft_audit.jsonl"
        self.lock_path = self.root / ".drafts.lock"
        self._lock = threading.RLock()

    @contextlib.contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self.lock_path.open("a+", encoding="utf-8") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _read_state(self) -> Dict[str, Any]:
        if not self.state_path.is_file():
            return {"schema_version": 1, "updated_at": "", "entries": []}
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DraftEditError("编辑草稿状态文件损坏，已停止写入") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
            raise DraftEditError("编辑草稿状态文件格式不正确")
        return payload

    def _write_state(self, payload: Dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload["updated_at"] = _now()
        temporary = self.state_path.with_name(
            f".{self.state_path.name}.{uuid.uuid4().hex}.tmp"
        )
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.state_path)

    def _append_audit(self, event: Dict[str, Any]) -> None:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError:
            # The draft remains valid even if the append-only audit sink is full.
            pass

    @staticmethod
    def _entry_public(entry: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "draft_id": entry.get("id"),
            "doc_id": _as_int(entry.get("doc_id"), 0),
            "kind": entry.get("kind"),
            "action": entry.get("action"),
            "target_id": entry.get("target_id"),
            "status": entry.get("status", "draft"),
            "created_at": entry.get("created_at"),
            "updated_at": entry.get("updated_at"),
            "actor": entry.get("actor"),
        }

    def _entries(
        self,
        store: KnowledgeBaseStore,
        *,
        doc_id: Optional[int] = None,
        kind: str = "",
    ) -> List[Dict[str, Any]]:
        dataset_key = _dataset_key(store)
        rows = []
        for entry in self._read_state().get("entries", []):
            if not isinstance(entry, dict) or entry.get("dataset_key") != dataset_key:
                continue
            if doc_id is not None and _as_int(entry.get("doc_id"), -1) != int(doc_id):
                continue
            if kind and entry.get("kind") != kind:
                continue
            rows.append(entry)
        return rows

    def _entry_index(
        self, store: KnowledgeBaseStore, *, doc_id: int, kind: str
    ) -> Dict[str, Dict[str, Any]]:
        return {
            str(entry.get("target_id") or ""): entry
            for entry in self._entries(store, doc_id=doc_id, kind=kind)
        }

    @staticmethod
    def _draft_delta(entries: List[Dict[str, Any]], kind: str) -> Tuple[int, int, int, int]:
        created = sum(
            1 for entry in entries if entry.get("kind") == kind and entry.get("action") == "create"
        )
        updated = sum(
            1 for entry in entries if entry.get("kind") == kind and entry.get("action") == "update"
        )
        deleted = sum(
            1 for entry in entries if entry.get("kind") == kind and entry.get("action") == "delete"
        )
        return created - deleted, created, updated, deleted

    def draft_summary(self, store: KnowledgeBaseStore) -> Dict[str, Any]:
        entries = self._entries(store)
        evidence_delta, evidence_created, evidence_updated, evidence_deleted = self._draft_delta(
            entries, "evidence"
        )
        fact_delta, fact_created, fact_updated, fact_deleted = self._draft_delta(entries, "facts")
        return {
            "pending": len(entries),
            "evidence_delta": evidence_delta,
            "facts_delta": fact_delta,
            "created": evidence_created + fact_created,
            "updated": evidence_updated + fact_updated,
            "deleted": evidence_deleted + fact_deleted,
            "evidence": {
                "created": evidence_created,
                "updated": evidence_updated,
                "deleted": evidence_deleted,
            },
            "facts": {
                "created": fact_created,
                "updated": fact_updated,
                "deleted": fact_deleted,
            },
            "applied_to_retrieval": False,
            "publish_required": True,
        }

    def list_drafts(
        self, store: KnowledgeBaseStore, *, doc_id: Optional[int] = None
    ) -> Dict[str, Any]:
        entries = self._entries(store, doc_id=doc_id)
        return {
            "ok": True,
            "items": [self._entry_public(entry) for entry in entries],
            "summary": self.draft_summary(store),
        }

    def apply_summary(self, store: KnowledgeBaseStore, payload: Dict[str, Any]) -> Dict[str, Any]:
        result = deepcopy(payload)
        counts = result.setdefault("counts", {})
        summary = self.draft_summary(store)
        counts["evidence"] = max(0, _as_int(counts.get("evidence")) + summary["evidence_delta"])
        counts["facts"] = max(0, _as_int(counts.get("facts")) + summary["facts_delta"])
        result["drafts"] = summary
        return result

    def _decorate_document(
        self,
        store: KnowledgeBaseStore,
        row: Dict[str, Any],
        entries: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        result = deepcopy(row)
        doc_id = _as_int(result.get("doc_id"), -1)
        evidence_delta = 0
        fact_delta = 0
        evidence_counts = {"created": 0, "updated": 0, "deleted": 0}
        fact_counts = {"created": 0, "updated": 0, "deleted": 0}
        pending = 0
        for entry in entries:
            kind = entry.get("kind")
            action = str(entry.get("action") or "")
            if kind == "evidence":
                if _as_int(entry.get("doc_id"), -1) != doc_id:
                    continue
                pending += 1
                if action == "create":
                    evidence_delta += 1
                    evidence_counts["created"] += 1
                elif action == "delete":
                    evidence_delta -= 1
                    evidence_counts["deleted"] += 1
                elif action == "update":
                    evidence_counts["updated"] += 1
                continue
            if kind != "facts":
                continue
            before = entry.get("before") if isinstance(entry.get("before"), dict) else {}
            after = entry.get("after") if isinstance(entry.get("after"), dict) else {}
            before_docs = {
                _as_int(value, -1) for value in (before.get("source_doc_ids") or [])
            }
            after_docs = {
                _as_int(value, -1) for value in (after.get("source_doc_ids") or [])
            }
            if not before_docs and action in {"update", "delete"}:
                before_docs = {_as_int(entry.get("doc_id"), -1)}
            if not after_docs and action in {"create", "update"}:
                after_docs = {_as_int(entry.get("doc_id"), -1)}
            if action == "create":
                fact_delta += 1 if doc_id in after_docs else 0
                fact_counts["created"] += 1 if doc_id in after_docs else 0
            elif action == "delete":
                fact_delta -= 1 if doc_id in before_docs else 0
                fact_counts["deleted"] += 1 if doc_id in before_docs else 0
            elif action == "update":
                if doc_id in after_docs and doc_id not in before_docs:
                    fact_delta += 1
                elif doc_id in before_docs and doc_id not in after_docs:
                    fact_delta -= 1
                if doc_id in before_docs | after_docs:
                    fact_counts["updated"] += 1
            if doc_id in before_docs | after_docs:
                pending += 1
        result["base_evidence"] = _as_int(result.get("evidence"))
        result["base_facts"] = _as_int(result.get("facts"))
        result["evidence"] = max(0, result["base_evidence"] + evidence_delta)
        result["facts"] = max(0, result["base_facts"] + fact_delta)
        result["draft_evidence_delta"] = evidence_delta
        result["draft_facts_delta"] = fact_delta
        result["draft_pending"] = pending
        result["draft_breakdown"] = {
            "evidence": evidence_counts,
            "facts": fact_counts,
        }
        return result

    def list_documents(
        self,
        store: KnowledgeBaseStore,
        *,
        query: str = "",
        page: int = 1,
        page_size: int = 15,
        sort: str = "doc_id",
    ) -> Dict[str, Any]:
        entries = self._entries(store)
        store.prewarm_asset_search_index()
        rows = [
            self._decorate_document(store, row, entries)
            for row in store.document_rows()
        ]
        needle = _search_text(query)
        asset_search = (
            store.search_assets(needle, per_kind_limit=12) if needle else {
                "items": [],
                "counts": {},
                "total": 0,
                "document_counts": {},
            }
        )
        if needle:
            matched_rows = []
            for row in rows:
                title_match = bool(
                    _matching_field_labels(
                        needle,
                        (
                            ("文献编号", row.get("doc_id")),
                            ("标题", row.get("title")),
                            ("来源文件", row.get("source_name")),
                        ),
                    )
                )
                doc_id = _as_int(row.get("doc_id"))
                asset_match_count = int(asset_search["document_counts"].get(doc_id, 0))
                if not title_match and not asset_match_count:
                    continue
                row["asset_match_count"] = asset_match_count
                row["search_match_source"] = "both" if title_match and asset_match_count else (
                    "metadata" if title_match else "content"
                )
                matched_rows.append(row)
            rows = matched_rows
        safe_sort = sort if sort in {"doc_id", "title", "evidence", "facts", "risk"} else "doc_id"
        if safe_sort == "title":
            rows.sort(key=lambda row: (row.get("title", ""), row.get("doc_id", 0)))
        elif safe_sort == "evidence":
            rows.sort(key=lambda row: (-row.get("evidence", 0), -row.get("facts", 0), row.get("doc_id", 0)))
        elif safe_sort == "facts":
            rows.sort(key=lambda row: (-row.get("facts", 0), -row.get("evidence", 0), row.get("doc_id", 0)))
        elif safe_sort == "risk":
            rows.sort(
                key=lambda row: (
                    -_as_int(row.get("risk_high")),
                    -_as_int(row.get("risk_medium")),
                    _as_int(row.get("doc_id")),
                )
            )
        else:
            rows.sort(key=lambda row: _as_int(row.get("doc_id")))

        page_size = max(1, min(_as_int(page_size, 15), 100))
        total = len(rows)
        pages = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(_as_int(page, 1), pages))
        start = (page - 1) * page_size
        return {
            "ok": True,
            "items": rows[start : start + page_size],
            "pagination": {"page": page, "page_size": page_size, "total": total, "pages": pages},
            "query": _clean_text(query),
            "sort": safe_sort,
            "drafts": self.draft_summary(store),
            "asset_matches": asset_search["items"],
            "asset_match_counts": asset_search["counts"],
            "asset_match_total": asset_search["total"],
        }

    def _effective_rows(
        self,
        store: KnowledgeBaseStore,
        *,
        doc_id: int,
        kind: str,
    ) -> List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]:
        base = (
            store.evidence_rows_for_document(doc_id)
            if kind == "evidence"
            else store.fact_rows_for_document(doc_id)
        )
        indexed = (
            {str(entry.get("target_id") or ""): entry for entry in self._entries(store, kind=kind)}
            if kind == "facts"
            else self._entry_index(store, doc_id=doc_id, kind=kind)
        )
        rows: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]] = []
        for raw in base:
            target = str(
                raw.get("evidence_uid") if kind == "evidence" else raw.get("fact_id")
            )
            entry = indexed.get(target)
            action = str((entry or {}).get("action") or "")
            if action == "delete":
                continue
            row = deepcopy(raw)
            if entry and action == "update" and isinstance(entry.get("after"), dict):
                row.update(deepcopy(entry["after"]))
            rows.append((row, entry))

        created = []
        for entry in self._entries(store, kind=kind):
            if entry.get("action") != "create" or not isinstance(entry.get("after"), dict):
                continue
            if kind == "evidence" and _as_int(entry.get("doc_id"), -1) != int(doc_id):
                continue
            if kind == "facts":
                source_docs = {
                    _as_int(value, -1) for value in (entry["after"].get("source_doc_ids") or [])
                }
                if int(doc_id) not in source_docs:
                    continue
            created.append(entry)
        created.sort(key=lambda entry: str(entry.get("created_at") or ""), reverse=True)
        for entry in created:
            rows.insert(0, (deepcopy(entry["after"]), entry))
        return rows

    @staticmethod
    def _public_evidence(
        store: KnowledgeBaseStore, row: Dict[str, Any], entry: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        payload = store.evidence_public(row)
        action = str((entry or {}).get("action") or "")
        payload["is_draft"] = bool(entry)
        payload["draft_action"] = action
        payload["draft_id"] = (entry or {}).get("id")
        return payload

    @staticmethod
    def _public_fact(
        store: KnowledgeBaseStore, row: Dict[str, Any], entry: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        payload = store.fact_public(row)
        action = str((entry or {}).get("action") or "")
        payload["is_draft"] = bool(entry)
        payload["draft_action"] = action
        payload["draft_id"] = (entry or {}).get("id")
        return payload

    @staticmethod
    def _evidence_context(
        store: KnowledgeBaseStore,
        item: Dict[str, Any],
        chunk_cache: Dict[str, Optional[Dict[str, Any]]],
    ) -> Optional[Dict[str, Any]]:
        chunk_uid = _clean_text(item.get("chunk_uid"))
        if not chunk_uid:
            return None
        if chunk_uid not in chunk_cache:
            chunk_cache[chunk_uid] = store.chunk_row(chunk_uid)
        chunk = chunk_cache.get(chunk_uid)
        content = _clean_text((chunk or {}).get("content"))
        if not content:
            return None
        sentences = split_sentences(content, lang="zh")
        if not sentences:
            return None
        index = _as_int(item.get("sentence_index_in_chunk"), 0) - 1
        if index < 0 or index >= len(sentences):
            target = _clean_text(item.get("text"))
            index = next(
                (position for position, sentence in enumerate(sentences) if sentence == target),
                -1,
            )
        if index < 0 or index >= len(sentences):
            return None
        return {
            "sentence_index": index + 1,
            "sentence_count": len(sentences),
            "before": sentences[index - 1] if index > 0 else "",
            "after": sentences[index + 1] if index + 1 < len(sentences) else "",
        }

    def _paginate(
        self,
        items: List[Dict[str, Any]],
        *,
        page: int,
        page_size: int,
        extra: Dict[str, Any],
    ) -> Dict[str, Any]:
        page_size = max(1, min(_as_int(page_size, 20), 100))
        total = len(items)
        pages = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(_as_int(page, 1), pages))
        start = (page - 1) * page_size
        return {
            "ok": True,
            "items": items[start : start + page_size],
            "pagination": {"page": page, "page_size": page_size, "total": total, "pages": pages},
            **extra,
        }

    def list_evidence(
        self,
        store: KnowledgeBaseStore,
        doc_id: int,
        *,
        page: int = 1,
        page_size: int = 20,
        query: str = "",
        draft_only: bool = False,
    ) -> Dict[str, Any]:
        if not store.has_document(doc_id):
            raise KeyError(doc_id)
        items = [
            self._public_evidence(store, row, entry)
            for row, entry in self._effective_rows(store, doc_id=doc_id, kind="evidence")
        ]
        needle = _search_text(query)
        if needle:
            matched_items = []
            for item in items:
                labels = _matching_field_labels(
                    needle,
                    (
                        ("UID", item.get("evidence_uid")),
                        ("文本块 UID", item.get("chunk_uid")),
                        ("知识点 UID", item.get("keypoint_uid")),
                        ("证据原文", item.get("text")),
                        ("知识点摘要", item.get("keypoint_summary")),
                        ("事件类型", item.get("event_type_name")),
                    ),
                )
                if labels:
                    item["match_fields"] = labels
                    matched_items.append(item)
            items = matched_items
        if draft_only:
            items = [item for item in items if item.get("is_draft")]
        page_payload = self._paginate(
            items,
            page=page,
            page_size=page_size,
            extra={
                "doc_id": int(doc_id),
                "kind": "evidence",
                "query": _clean_text(query),
                "draft_only": bool(draft_only),
                "drafts": self.draft_summary(store),
            },
        )
        chunk_cache: Dict[str, Optional[Dict[str, Any]]] = {}
        for item in page_payload["items"]:
            item["context"] = self._evidence_context(store, item, chunk_cache)
        return page_payload

    def list_facts(
        self,
        store: KnowledgeBaseStore,
        doc_id: int,
        *,
        page: int = 1,
        page_size: int = 20,
        query: str = "",
        draft_only: bool = False,
    ) -> Dict[str, Any]:
        if not store.has_document(doc_id):
            raise KeyError(doc_id)
        items = [
            self._public_fact(store, row, entry)
            for row, entry in self._effective_rows(store, doc_id=doc_id, kind="facts")
        ]
        needle = _search_text(query)
        if needle:
            matched_items = []
            for item in items:
                labels = _matching_field_labels(
                    needle,
                    (
                        ("事实 ID", item.get("fact_id")),
                        ("主体", item.get("s")),
                        ("谓词", item.get("p")),
                        ("客体", item.get("o")),
                        *tuple(
                            ("条件", f"{key}={value}")
                            for key, value in (item.get("qualifiers") or {}).items()
                        ),
                        *tuple(
                            ("来源证据", uid)
                            for uid in (item.get("source_evidence_uids") or [])
                        ),
                    ),
                )
                if labels:
                    item["match_fields"] = labels
                    matched_items.append(item)
            items = matched_items
        if draft_only:
            items = [item for item in items if item.get("is_draft")]
        return self._paginate(
            items,
            page=page,
            page_size=page_size,
            extra={
                "doc_id": int(doc_id),
                "kind": "facts",
                "query": _clean_text(query),
                "draft_only": bool(draft_only),
                "drafts": self.draft_summary(store),
            },
        )

    def get_document(
        self, store: KnowledgeBaseStore, doc_id: int, *, preview_limit: int = 8
    ) -> Dict[str, Any]:
        payload = store.get_document(doc_id, preview_limit=preview_limit)
        entries = self._entries(store)
        payload = self._decorate_document(store, payload, entries)
        evidence_page = self.list_evidence(store, doc_id, page=1, page_size=preview_limit)
        facts_page = self.list_facts(store, doc_id, page=1, page_size=preview_limit)
        payload["evidence_preview"] = evidence_page["items"]
        payload["facts_preview"] = facts_page["items"]
        payload["drafts"] = self.draft_summary(store)
        return payload

    @staticmethod
    def _normalise_evidence(
        store: KnowledgeBaseStore,
        doc_id: int,
        payload: Dict[str, Any],
        *,
        existing: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        base = deepcopy(existing or {})
        chunk_uid = _bounded_text(
            payload.get("chunk_uid", base.get("chunk_uid")), "文本块 UID", 160, required=True
        )
        keypoint_uid = _bounded_text(
            payload.get("keypoint_uid", base.get("keypoint_uid")),
            "关键点 UID",
            160,
            required=True,
        )
        if existing:
            if chunk_uid != str(existing.get("chunk_uid") or ""):
                raise DraftEditError("已存在的证据不能更换文本块，请新建证据")
            if keypoint_uid != str(existing.get("keypoint_uid") or ""):
                raise DraftEditError("已存在的证据不能更换关键点，请新建证据")
        if not chunk_uid.startswith(f"{int(doc_id)}_"):
            raise DraftEditError("文本块 UID 不属于当前文献")
        if not keypoint_uid.startswith(f"{int(doc_id)}_"):
            raise DraftEditError("关键点 UID 不属于当前文献")
        if not store.chunk_exists(chunk_uid):
            raise DraftEditError("文本块 UID 不存在")
        if not store.keypoint_exists(keypoint_uid):
            raise DraftEditError("关键点 UID 不存在")
        text = _bounded_text(payload.get("text", base.get("text")), "证据原文", 20000, required=True)
        keypoint_summary = _bounded_text(
            payload.get("keypoint_summary", base.get("keypoint_summary")),
            "关键点摘要",
            5000,
        )
        event_type_name = _bounded_text(
            payload.get("event_type_name", base.get("event_type_name") or "其他"),
            "事件类型",
            120,
        ) or "其他"
        start = _page_number(payload.get("pdf_page_start", base.get("pdf_page_start")), "起始页码")
        end = _page_number(payload.get("pdf_page_end", base.get("pdf_page_end")), "结束页码")
        if end == 0 and start > 0:
            end = start
        if start <= 0 or end < start:
            raise DraftEditError("页码必须从正整数开始，且结束页不小于起始页")
        return {
            "doc_id": int(doc_id),
            "chunk_uid": chunk_uid,
            "keypoint_uid": keypoint_uid,
            "text": text,
            "keypoint_summary": keypoint_summary,
            "event_type_name": event_type_name,
            "pdf_page_start": start,
            "pdf_page_end": end,
            "pdf_pages": list(range(start, min(end, start + 20) + 1)),
            "pdf_page_exact": True,
            "page_status": "manual_draft",
        }

    def _resolve_evidence(self, store: KnowledgeBaseStore, evidence_uid: str) -> Dict[str, Any]:
        uid = str(evidence_uid or "").strip()
        if not uid:
            raise DraftEditError("证据 UID 不能为空")
        indexed = {
            str(entry.get("target_id") or ""): entry
            for entry in self._entries(store, kind="evidence")
        }
        entry = indexed.get(uid)
        if entry:
            if entry.get("action") == "delete":
                raise DraftEditError(f"证据 {uid} 已在草稿中删除")
            if isinstance(entry.get("after"), dict):
                return deepcopy(entry["after"])
        row = store.evidence_row(uid)
        if row is None:
            raise DraftEditError(f"证据 {uid} 不存在")
        return row

    def _normalise_fact(
        self,
        store: KnowledgeBaseStore,
        doc_id: int,
        payload: Dict[str, Any],
        *,
        existing: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        base = deepcopy(existing or {})
        subject = _bounded_text(payload.get("s", base.get("s")), "主体", 500, required=True)
        predicate = _bounded_text(payload.get("p", base.get("p")), "关系", 500, required=True)
        object_value = _bounded_text(payload.get("o", base.get("o")), "客体", 500, required=True)
        raw_qualifiers = payload.get("qualifiers", base.get("qualifiers") or {})
        if not isinstance(raw_qualifiers, dict):
            raise DraftEditError("限定条件必须是键值对象")
        qualifiers: Dict[str, str] = {}
        for key, value in list(raw_qualifiers.items())[:32]:
            clean_key = _bounded_text(key, "条件名称", 80)
            clean_value = _bounded_text(value, "条件值", 500)
            if clean_key and clean_value:
                qualifiers[clean_key] = clean_value
        raw_sources = payload.get("source_evidence_uids", base.get("source_evidence_uids") or [])
        if isinstance(raw_sources, str):
            raw_sources = re.split(r"[\s,，;；]+", raw_sources)
        if not isinstance(raw_sources, list):
            raise DraftEditError("来源证据必须是 UID 列表")
        source_uids: List[str] = []
        for value in raw_sources[:50]:
            uid = _bounded_text(value, "来源证据 UID", 160)
            if uid and uid not in source_uids:
                source_uids.append(uid)
        if not source_uids:
            raise DraftEditError("结构化事实至少需要一条来源证据")
        source_rows = [self._resolve_evidence(store, uid) for uid in source_uids]
        source_doc_ids = sorted(
            {_as_int(row.get("doc_id"), -1) for row in source_rows if _as_int(row.get("doc_id"), -1) > 0}
        )
        if int(doc_id) not in source_doc_ids:
            raise DraftEditError("结构化事实必须包含当前文献的证据来源")
        source_chunk_uids = []
        source_keypoint_uids = []
        evidence_texts = []
        for row in source_rows:
            chunk_uid = _clean_text(row.get("chunk_uid"))
            keypoint_uid = _clean_text(row.get("keypoint_uid"))
            text = _clean_text(row.get("text"))
            if chunk_uid and chunk_uid not in source_chunk_uids:
                source_chunk_uids.append(chunk_uid)
            if keypoint_uid and keypoint_uid not in source_keypoint_uids:
                source_keypoint_uids.append(keypoint_uid)
            if text:
                evidence_texts.append(text)
        result = {
            **base,
            "s": subject,
            "p": predicate,
            "o": object_value,
            "qualifiers": qualifiers,
            "source_evidence_uids": source_uids,
            "source_doc_ids": source_doc_ids,
            "source_chunk_uids": source_chunk_uids,
            "source_keypoint_uids": source_keypoint_uids,
            "source_count": len(source_uids),
            "evidence_texts": evidence_texts[:2],
        }
        result["fact_key"] = "||".join(
            [subject, predicate, object_value]
            + [f"{key}={value}" for key, value in sorted(qualifiers.items())]
        )
        return result

    def _replace_entry(
        self,
        state: Dict[str, Any],
        *,
        dataset_key: str,
        doc_id: int,
        kind: str,
        target_id: str,
        action: str,
        before: Dict[str, Any],
        after: Dict[str, Any],
        actor: str,
    ) -> Dict[str, Any]:
        entries = state.setdefault("entries", [])
        existing = next(
            (
                entry
                for entry in entries
                if isinstance(entry, dict)
                and entry.get("dataset_key") == dataset_key
                and entry.get("kind") == kind
                and str(entry.get("target_id") or "") == target_id
                and (kind == "facts" or _as_int(entry.get("doc_id"), -1) == int(doc_id))
            ),
            None,
        )
        timestamp = _now()
        if existing is None:
            existing = {
                "id": f"drf_{uuid.uuid4().hex[:20]}",
                "dataset_key": dataset_key,
                "doc_id": int(doc_id),
                "kind": kind,
                "target_id": target_id,
                "created_at": timestamp,
                "actor": actor,
            }
            entries.append(existing)
        existing.update(
            {
                "action": action,
                "before": deepcopy(before),
                "after": deepcopy(after),
                "status": "draft",
                "updated_at": timestamp,
                "actor": actor,
            }
        )
        return existing

    def create_evidence(
        self, store: KnowledgeBaseStore, doc_id: int, payload: Dict[str, Any], *, actor: str
    ) -> Dict[str, Any]:
        if not store.has_document(doc_id):
            raise KeyError(doc_id)
        with self._exclusive_lock():
            state = self._read_state()
            normalised = self._normalise_evidence(store, doc_id, payload)
            uid = f"draft-e-{int(doc_id)}-{uuid.uuid4().hex[:12]}"
            chunk_parts = normalised["chunk_uid"].split("_")
            keypoint_parts = normalised["keypoint_uid"].split("_")
            row = {
                **normalised,
                "evidence_uid": uid,
                "chunk_id": _as_int(chunk_parts[-1]) if chunk_parts else 0,
                "keypoint_id": _as_int(keypoint_parts[-1]) if keypoint_parts else 0,
                "evidence_id": 0,
                "sentence_index_in_chunk": 0,
                "event_type_id": 0,
                "extraction_prompt_version": "manual_draft_v1",
                "creation_source": "admin_draft",
            }
            entry = self._replace_entry(
                state,
                dataset_key=_dataset_key(store),
                doc_id=doc_id,
                kind="evidence",
                target_id=uid,
                action="create",
                before={},
                after=row,
                actor=actor,
            )
            self._write_state(state)
            self._append_audit(
                {
                    "event": "draft_create",
                    "at": _now(),
                    "actor": actor,
                    "dataset_key": _dataset_key(store),
                    "doc_id": int(doc_id),
                    "kind": "evidence",
                    "target_id": uid,
                    "draft_id": entry["id"],
                }
            )
        return {
            "ok": True,
            "item": self._public_evidence(store, row, entry),
            "draft": self._entry_public(entry),
            "drafts": self.draft_summary(store),
        }

    def update_evidence(
        self,
        store: KnowledgeBaseStore,
        doc_id: int,
        evidence_uid: str,
        payload: Dict[str, Any],
        *,
        actor: str,
    ) -> Dict[str, Any]:
        if not store.has_document(doc_id):
            raise KeyError(doc_id)
        uid = str(evidence_uid or "").strip()
        with self._exclusive_lock():
            state = self._read_state()
            indexed = self._entry_index(store, doc_id=doc_id, kind="evidence")
            draft = indexed.get(uid)
            if draft and draft.get("action") == "delete":
                raise DraftConflictError("该证据已在草稿中删除，请先撤销删除草稿")
            base_row = store.evidence_row(uid)
            if draft and draft.get("action") == "create":
                before = {}
                current = deepcopy(draft.get("after") or {})
                action = "create"
            elif base_row is not None:
                before = deepcopy(base_row)
                current = deepcopy(
                    draft.get("after") if draft and isinstance(draft.get("after"), dict) else base_row
                )
                action = "update"
            else:
                raise KeyError(uid)
            if _as_int(current.get("doc_id"), -1) != int(doc_id):
                raise DraftEditError("证据不属于当前文献")
            normalised = self._normalise_evidence(store, doc_id, payload, existing=current)
            after = {**current, **normalised, "evidence_uid": uid, "doc_id": int(doc_id)}
            entry = self._replace_entry(
                state,
                dataset_key=_dataset_key(store),
                doc_id=doc_id,
                kind="evidence",
                target_id=uid,
                action=action,
                before=before,
                after=after,
                actor=actor,
            )
            self._write_state(state)
            self._append_audit(
                {
                    "event": "draft_update",
                    "at": _now(),
                    "actor": actor,
                    "dataset_key": _dataset_key(store),
                    "doc_id": int(doc_id),
                    "kind": "evidence",
                    "target_id": uid,
                    "draft_id": entry["id"],
                }
            )
        return {
            "ok": True,
            "item": self._public_evidence(store, after, entry),
            "draft": self._entry_public(entry),
            "drafts": self.draft_summary(store),
        }

    def delete_evidence(
        self,
        store: KnowledgeBaseStore,
        doc_id: int,
        evidence_uid: str,
        *,
        actor: str,
    ) -> Dict[str, Any]:
        if not store.has_document(doc_id):
            raise KeyError(doc_id)
        uid = str(evidence_uid or "").strip()
        with self._exclusive_lock():
            state = self._read_state()
            indexed = self._entry_index(store, doc_id=doc_id, kind="evidence")
            draft = indexed.get(uid)
            base_row = store.evidence_row(uid)
            conflict = []
            for row, _entry in self._effective_rows(store, doc_id=doc_id, kind="facts"):
                if uid in {str(value) for value in (row.get("source_evidence_uids") or [])}:
                    conflict.append(str(row.get("fact_id") or ""))
            if conflict:
                raise DraftConflictError(
                    "该证据仍被结构化事实引用，请先删除或修改相关事实：" + "、".join(conflict[:5])
                )
            if draft and draft.get("action") == "create" and base_row is None:
                state["entries"] = [
                    entry
                    for entry in state.get("entries", [])
                    if not (isinstance(entry, dict) and entry.get("id") == draft.get("id"))
                ]
                self._write_state(state)
                self._append_audit(
                    {
                        "event": "draft_cancel_create",
                        "at": _now(),
                        "actor": actor,
                        "dataset_key": _dataset_key(store),
                        "doc_id": int(doc_id),
                        "kind": "evidence",
                        "target_id": uid,
                    }
                )
                return {"ok": True, "cancelled": True, "drafts": self.draft_summary(store)}
            if base_row is None:
                raise KeyError(uid)
            entry = self._replace_entry(
                state,
                dataset_key=_dataset_key(store),
                doc_id=doc_id,
                kind="evidence",
                target_id=uid,
                action="delete",
                before=deepcopy(base_row),
                after={},
                actor=actor,
            )
            self._write_state(state)
            self._append_audit(
                {
                    "event": "draft_delete",
                    "at": _now(),
                    "actor": actor,
                    "dataset_key": _dataset_key(store),
                    "doc_id": int(doc_id),
                    "kind": "evidence",
                    "target_id": uid,
                    "draft_id": entry["id"],
                }
            )
        return {"ok": True, "draft": self._entry_public(entry), "drafts": self.draft_summary(store)}

    def create_fact(
        self, store: KnowledgeBaseStore, doc_id: int, payload: Dict[str, Any], *, actor: str
    ) -> Dict[str, Any]:
        if not store.has_document(doc_id):
            raise KeyError(doc_id)
        with self._exclusive_lock():
            state = self._read_state()
            normalised = self._normalise_fact(store, doc_id, payload)
            fact_id = f"draft-fact-{int(doc_id)}-{uuid.uuid4().hex[:12]}"
            row = {**normalised, "fact_id": fact_id, "creation_source": "admin_draft"}
            entry = self._replace_entry(
                state,
                dataset_key=_dataset_key(store),
                doc_id=doc_id,
                kind="facts",
                target_id=fact_id,
                action="create",
                before={},
                after=row,
                actor=actor,
            )
            self._write_state(state)
            self._append_audit(
                {
                    "event": "draft_create",
                    "at": _now(),
                    "actor": actor,
                    "dataset_key": _dataset_key(store),
                    "doc_id": int(doc_id),
                    "kind": "facts",
                    "target_id": fact_id,
                    "draft_id": entry["id"],
                }
            )
        return {
            "ok": True,
            "item": self._public_fact(store, row, entry),
            "draft": self._entry_public(entry),
            "drafts": self.draft_summary(store),
        }

    def update_fact(
        self,
        store: KnowledgeBaseStore,
        doc_id: int,
        fact_id: str,
        payload: Dict[str, Any],
        *,
        actor: str,
    ) -> Dict[str, Any]:
        if not store.has_document(doc_id):
            raise KeyError(doc_id)
        target = str(fact_id or "").strip()
        with self._exclusive_lock():
            state = self._read_state()
            indexed = {
                str(entry.get("target_id") or ""): entry
                for entry in self._entries(store, kind="facts")
            }
            draft = indexed.get(target)
            if draft and draft.get("action") == "delete":
                raise DraftConflictError("该事实已在草稿中删除，请先撤销删除草稿")
            base_row = store.fact_row(target)
            if draft and draft.get("action") == "create":
                before = {}
                current = deepcopy(draft.get("after") or {})
                action = "create"
            elif base_row is not None:
                before = deepcopy(base_row)
                current = deepcopy(
                    draft.get("after") if draft and isinstance(draft.get("after"), dict) else base_row
                )
                action = "update"
            else:
                raise KeyError(target)
            normalised = self._normalise_fact(store, doc_id, payload, existing=current)
            after = {**current, **normalised, "fact_id": current.get("fact_id", target)}
            entry = self._replace_entry(
                state,
                dataset_key=_dataset_key(store),
                doc_id=doc_id,
                kind="facts",
                target_id=target,
                action=action,
                before=before,
                after=after,
                actor=actor,
            )
            self._write_state(state)
            self._append_audit(
                {
                    "event": "draft_update",
                    "at": _now(),
                    "actor": actor,
                    "dataset_key": _dataset_key(store),
                    "doc_id": int(doc_id),
                    "kind": "facts",
                    "target_id": target,
                    "draft_id": entry["id"],
                }
            )
        return {
            "ok": True,
            "item": self._public_fact(store, after, entry),
            "draft": self._entry_public(entry),
            "drafts": self.draft_summary(store),
        }

    def delete_fact(
        self,
        store: KnowledgeBaseStore,
        doc_id: int,
        fact_id: str,
        *,
        actor: str,
    ) -> Dict[str, Any]:
        if not store.has_document(doc_id):
            raise KeyError(doc_id)
        target = str(fact_id or "").strip()
        with self._exclusive_lock():
            state = self._read_state()
            indexed = {
                str(entry.get("target_id") or ""): entry
                for entry in self._entries(store, kind="facts")
            }
            draft = indexed.get(target)
            base_row = store.fact_row(target)
            if draft and draft.get("action") == "create" and base_row is None:
                state["entries"] = [
                    entry
                    for entry in state.get("entries", [])
                    if not (isinstance(entry, dict) and entry.get("id") == draft.get("id"))
                ]
                self._write_state(state)
                return {"ok": True, "cancelled": True, "drafts": self.draft_summary(store)}
            if base_row is None:
                raise KeyError(target)
            entry = self._replace_entry(
                state,
                dataset_key=_dataset_key(store),
                doc_id=doc_id,
                kind="facts",
                target_id=target,
                action="delete",
                before=deepcopy(base_row),
                after={},
                actor=actor,
            )
            self._write_state(state)
            self._append_audit(
                {
                    "event": "draft_delete",
                    "at": _now(),
                    "actor": actor,
                    "dataset_key": _dataset_key(store),
                    "doc_id": int(doc_id),
                    "kind": "facts",
                    "target_id": target,
                    "draft_id": entry["id"],
                }
            )
        return {"ok": True, "draft": self._entry_public(entry), "drafts": self.draft_summary(store)}

    def discard_draft(
        self, store: KnowledgeBaseStore, draft_id: str, *, actor: str
    ) -> Dict[str, Any]:
        target = str(draft_id or "").strip()
        dataset_key = _dataset_key(store)
        with self._exclusive_lock():
            state = self._read_state()
            removed = None
            kept = []
            for entry in state.get("entries", []):
                if (
                    isinstance(entry, dict)
                    and entry.get("dataset_key") == dataset_key
                    and str(entry.get("id") or "") == target
                ):
                    removed = entry
                else:
                    kept.append(entry)
            if removed is None:
                raise KeyError(target)
            state["entries"] = kept
            self._write_state(state)
            self._append_audit(
                {
                    "event": "draft_discard",
                    "at": _now(),
                    "actor": actor,
                    "dataset_key": dataset_key,
                    "doc_id": removed.get("doc_id"),
                    "kind": removed.get("kind"),
                    "target_id": removed.get("target_id"),
                    "draft_id": target,
                }
            )
        return {
            "ok": True,
            "discarded": self._entry_public(removed),
            "drafts": self.draft_summary(store),
        }


__all__ = [
    "DraftConflictError",
    "DraftEditError",
    "KnowledgeBaseDraftStore",
]
