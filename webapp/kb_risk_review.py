#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Human review overlay for boundary-audit findings.

The boundary audit is an immutable pipeline artifact.  This module groups
related findings for the management UI, translates rule identifiers into
reviewable explanations, and stores reviewer decisions in a separate,
append-only overlay.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import threading
import time
import uuid
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

from webapp.knowledge_base import KnowledgeBaseStore, _as_int, _clean_text, _page_label


VALID_STATUSES = {
    "pending",
    "confirmed",
    "false_positive",
    "deferred",
    "resolved",
}

CLEARED_STATUSES = {"false_positive", "resolved"}

STATUS_LABELS = {
    "pending": "待审核",
    "confirmed": "已确认",
    "false_positive": "已标记误报",
    "deferred": "已暂缓",
    "resolved": "已解决",
    "mixed": "部分已审核",
}

RULE_META = {
    "abstract_keywords_after_first_page": {
        "title": "摘要或关键词出现在首页之后",
        "cause": "首页之后再次出现作者、摘要或关键词，通常意味着 PDF 混入了另一篇文章。",
        "suggestion": "核对异常页的版面边界；确认后拆分第二篇文章，再重建受影响的文本块、证据与事实。",
    },
    "multiple_abstract_sections_in_document": {
        "title": "全文检测到多个摘要段",
        "cause": "同一文献中出现了不止一个摘要起点，可能存在第二篇文章或重复解析。",
        "suggestion": "结合高风险文本块核对原页，确认文章边界；该检查通常作为根因汇总，不单独处理。",
    },
    "foreign_crop_intervention_text": {
        "title": "出现其他作物或病虫害内容",
        "cause": "文本包含与当前文献主题不一致的作物、病虫害或农事操作，可能是引用，也可能是跨文章污染。",
        "suggestion": "核对上下文和原页，区分正常引用与混入正文，再决定确认或标记误报。",
    },
    "multiple_abstract_markers_in_one_chunk": {
        "title": "同一文本块出现多个摘要标记",
        "cause": "单个文本块中同时出现多个摘要标记，可能跨越了两篇文章的版面边界。",
        "suggestion": "查看原文分页与段落顺序，确认是否需要拆分文本块。",
    },
    "common_rust_without_southern_rust": {
        "title": "仅检测到普通锈病",
        "cause": "该证据或事实主要讨论玉米普通锈病，未检测到玉米南方锈病实体，存在病害归属混淆风险。",
        "suggestion": "核对病原名称与上下文，必要时修正实体或从南方锈病主集中排除。",
    },
    "reference_before_later_abstract": {
        "title": "参考文献早于后续摘要",
        "cause": "文献顺序中出现参考文献后再出现摘要，通常说明后续内容来自另一篇文章。",
        "suggestion": "核对后续摘要所在原页，确认并拆分第二篇文章。",
    },
}

DOCUMENT_ROOT_FLAGS = {
    "multiple_abstract_sections_in_document",
    "multiple_abstract_markers_in_one_chunk",
}


class RiskReviewError(ValueError):
    """A reviewer request violates the risk-overlay contract."""


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _dataset_key(store: KnowledgeBaseStore) -> str:
    raw = str(store.dataset_dir.expanduser().resolve()).encode("utf-8")
    return sha256(raw).hexdigest()[:16]


def _normalise_title(value: Any) -> str:
    text = _clean_text(value).casefold()
    return re.sub(r"[\s“”‘’\"'《》〈〉（）()：:，,。.、·\-—_]+", "", text)


def _title_root(row: Dict[str, Any]) -> str:
    title_path = row.get("title_path")
    if isinstance(title_path, list):
        for value in title_path:
            text = _clean_text(value)
            if text:
                return text
    return ""


def _rule_meta(flags: Iterable[str]) -> Dict[str, str]:
    for flag in flags:
        meta = RULE_META.get(_clean_text(flag))
        if meta:
            return meta
    return {
        "title": "边界审计提示",
        "cause": "自动审计发现当前文本与文献边界可能不一致。",
        "suggestion": "核对原文与来源映射，再记录人工审核结论。",
    }


def _chunk_number(chunk_uid: str, doc_id: int) -> int:
    prefix = f"{int(doc_id)}_"
    text = str(chunk_uid or "")
    if text.startswith(prefix):
        return _as_int(text[len(prefix) :], 1000000)
    return 1000000


def _status_label(status: str) -> str:
    return STATUS_LABELS.get(status, "待审核")


class KnowledgeRiskReviewStore:
    """File-backed overlay for human decisions on boundary findings."""

    def __init__(self, import_dir: Path | str):
        self.root = Path(import_dir).expanduser().resolve() / "kb_risk_reviews"
        self.state_path = self.root / "reviews.json"
        self.audit_path = self.root / "review_audit.jsonl"
        self.lock_path = self.root / ".reviews.lock"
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
            raise RiskReviewError("风险审核状态文件损坏，已停止写入") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
            raise RiskReviewError("风险审核状态文件格式不正确")
        return payload

    def _write_state(self, payload: Dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload["updated_at"] = _now()
        temporary = self.state_path.with_name(
            f".{self.state_path.name}.{uuid.uuid4().hex}.tmp"
        )
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.state_path)

    def _append_audit(self, event: Dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _current_entries(self, store: KnowledgeBaseStore) -> Dict[str, Dict[str, Any]]:
        dataset_key = _dataset_key(store)
        result: Dict[str, Dict[str, Any]] = {}
        for entry in self._read_state().get("entries", []):
            if not isinstance(entry, dict) or entry.get("dataset_key") != dataset_key:
                continue
            finding_id = _clean_text(entry.get("finding_id"))
            if finding_id:
                result[finding_id] = dict(entry)
        return result

    def review_map(self, store: KnowledgeBaseStore) -> Dict[str, Dict[str, Any]]:
        return self._current_entries(store)

    @staticmethod
    def _validate_status(status: str) -> str:
        value = _clean_text(status).lower()
        if value not in VALID_STATUSES:
            raise RiskReviewError("审核状态无效")
        return value

    def decide(
        self,
        store: KnowledgeBaseStore,
        doc_id: int,
        finding_ids: Iterable[str],
        *,
        status: str,
        note: str = "",
        reviewer: str = "admin",
    ) -> Dict[str, Any]:
        if not store.has_document(doc_id):
            raise KeyError(doc_id)
        ids = list(dict.fromkeys(_clean_text(item) for item in finding_ids if _clean_text(item)))
        if not ids:
            raise RiskReviewError("至少选择一条审计记录")
        if len(ids) > 50:
            raise RiskReviewError("单次最多审核 50 条审计记录")
        known = {
            _clean_text(item.get("finding_id"))
            for item in store.risk_findings_for_document(doc_id)
            if _clean_text(item.get("finding_id"))
        }
        unknown = [finding_id for finding_id in ids if finding_id not in known]
        if unknown:
            raise RiskReviewError("所选审计记录不属于当前文献")
        status_value = self._validate_status(status)
        note_value = _clean_text(note)
        if len(note_value) > 2000:
            raise RiskReviewError("审核备注不能超过 2000 个字符")
        reviewer_value = _clean_text(reviewer) or "admin"
        if len(reviewer_value) > 160:
            raise RiskReviewError("审核人名称过长")

        dataset_key = _dataset_key(store)
        changed: List[Dict[str, Any]] = []
        with self._exclusive_lock():
            payload = self._read_state()
            entries = [dict(item) for item in payload.get("entries", []) if isinstance(item, dict)]
            index = {
                (item.get("dataset_key"), item.get("finding_id")): offset
                for offset, item in enumerate(entries)
            }
            timestamp = _now()
            for finding_id in ids:
                key = (dataset_key, finding_id)
                offset = index.get(key)
                if offset is None:
                    entry = {
                        "dataset_key": dataset_key,
                        "doc_id": int(doc_id),
                        "finding_id": finding_id,
                        "status": "pending",
                        "reviewer": "",
                        "note": "",
                        "created_at": timestamp,
                        "updated_at": timestamp,
                        "history": [],
                    }
                    entries.append(entry)
                    index[key] = len(entries) - 1
                else:
                    entry = entries[offset]
                if (
                    entry.get("status") == status_value
                    and entry.get("note") == note_value
                    and entry.get("reviewer") == reviewer_value
                ):
                    changed.append(deepcopy(entry))
                    continue
                previous_status = _clean_text(entry.get("status")) or "pending"
                previous_note = _clean_text(entry.get("note"))
                history = list(entry.get("history") or [])
                history.append(
                    {
                        "status": status_value,
                        "previous_status": previous_status,
                        "note": note_value,
                        "previous_note": previous_note,
                        "reviewer": reviewer_value,
                        "reviewed_at": timestamp,
                    }
                )
                entry.update(
                    {
                        "doc_id": int(doc_id),
                        "status": status_value,
                        "reviewer": reviewer_value,
                        "note": note_value,
                        "updated_at": timestamp,
                        "history": history[-50:],
                    }
                )
                changed.append(deepcopy(entry))
                self._append_audit(
                    {
                        "event": "risk_review",
                        "dataset_key": dataset_key,
                        "doc_id": int(doc_id),
                        "finding_id": finding_id,
                        "status": status_value,
                        "previous_status": previous_status,
                        "note": note_value,
                        "reviewer": reviewer_value,
                        "reviewed_at": timestamp,
                    }
                )
            payload["entries"] = entries
            self._write_state(payload)
        return {
            "ok": True,
            "doc_id": int(doc_id),
            "status": status_value,
            "status_label": _status_label(status_value),
            "entries": [self._public_entry(item) for item in changed],
        }

    @staticmethod
    def _public_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "finding_id": _clean_text(entry.get("finding_id")),
            "doc_id": _as_int(entry.get("doc_id")),
            "status": _clean_text(entry.get("status")) or "pending",
            "status_label": _status_label(_clean_text(entry.get("status")) or "pending"),
            "reviewer": _clean_text(entry.get("reviewer")),
            "note": _clean_text(entry.get("note")),
            "reviewed_at": _clean_text(entry.get("updated_at")),
            "history": [dict(item) for item in (entry.get("history") or []) if isinstance(item, dict)][-10:],
        }

    @staticmethod
    def _impact(
        store: KnowledgeBaseStore,
        doc_id: int,
        affected_chunk_uids: List[str],
    ) -> Dict[str, Any]:
        selected = set(affected_chunk_uids)
        evidence = [
            row
            for row in store.evidence_rows_for_document(doc_id)
            if _clean_text(row.get("chunk_uid")) in selected
        ]
        facts = [
            row
            for row in store.fact_rows_for_document(doc_id)
            if selected
            & {
                _clean_text(value)
                for value in (row.get("source_chunk_uids") or [])
                if _clean_text(value)
            }
        ]
        return {
            "chunk_count": len(selected),
            "evidence_count": len(evidence),
            "fact_count": len(facts),
            "chunk_uids": affected_chunk_uids,
            "evidence_uids": [
                _clean_text(row.get("evidence_uid"))
                for row in evidence
                if _clean_text(row.get("evidence_uid"))
            ],
            "fact_ids": [
                row.get("fact_id")
                for row in facts
                if row.get("fact_id") not in {None, ""}
            ],
        }

    @staticmethod
    def _affected_chunks(
        chunks: List[Dict[str, Any]],
        high_finding: Dict[str, Any],
        document_title: str,
    ) -> List[Dict[str, Any]]:
        start_uid = _clean_text(high_finding.get("chunk_uid"))
        if not start_uid:
            return []
        start = next(
            (
                offset
                for offset, row in enumerate(chunks)
                if _clean_text(row.get("chunk_uid")) == start_uid
            ),
            None,
        )
        if start is None:
            return []
        main_root = _normalise_title(document_title)
        selected: List[Dict[str, Any]] = []
        for row in chunks[start:]:
            root = _normalise_title(_title_root(row))
            if selected and main_root and root == main_root:
                break
            selected.append(row)
        if not selected:
            selected = [chunks[start]]
        return selected

    @staticmethod
    def _aggregate_reviews(
        member_ids: List[str], reviews: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        effective = [
            reviews[finding_id]
            for finding_id in member_ids
            if finding_id in reviews and reviews[finding_id].get("status") != "pending"
        ]
        if not effective:
            return {
                "status": "pending",
                "status_label": _status_label("pending"),
                "reviewer": "",
                "note": "",
                "reviewed_at": "",
                "reviewed_count": 0,
                "member_count": len(member_ids),
            }
        statuses = {_clean_text(item.get("status")) or "pending" for item in effective}
        status = next(iter(statuses)) if len(statuses) == 1 else "mixed"
        latest = max(effective, key=lambda item: _clean_text(item.get("updated_at")))
        return {
            "status": status,
            "status_label": _status_label(status),
            "reviewer": _clean_text(latest.get("reviewer")),
            "note": _clean_text(latest.get("note")),
            "reviewed_at": _clean_text(latest.get("updated_at")),
            "reviewed_count": len(effective),
            "member_count": len(member_ids),
            "history": [dict(item) for item in (latest.get("history") or []) if isinstance(item, dict)][-6:],
        }

    def apply_document(
        self,
        store: KnowledgeBaseStore,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        result = deepcopy(payload)
        doc_id = _as_int(result.get("doc_id"), -1)
        if doc_id <= 0:
            return result
        findings = store.risk_findings_for_document(doc_id)
        reviews = self.review_map(store)
        chunks = sorted(
            store.chunk_rows_for_document(doc_id),
            key=lambda row: _chunk_number(_clean_text(row.get("chunk_uid")), doc_id),
        )
        document_title = _clean_text(result.get("title"))
        high_findings = [row for row in findings if row.get("severity") == "high"]
        document_roots = [
            row
            for row in findings
            if row.get("severity") != "high"
            and set(row.get("flags") or []) & DOCUMENT_ROOT_FLAGS
        ]
        used_root_ids: set[str] = set()
        groups: List[Dict[str, Any]] = []

        for finding in high_findings:
            primary_id = _clean_text(finding.get("finding_id"))
            flags = [_clean_text(item) for item in (finding.get("flags") or []) if _clean_text(item)]
            related = list(document_roots)
            for row in related:
                used_root_ids.add(_clean_text(row.get("finding_id")))
            affected = self._affected_chunks(chunks, finding, document_title)
            affected_uids = [_clean_text(row.get("chunk_uid")) for row in affected]
            impact = self._impact(store, doc_id, affected_uids)
            meta = _rule_meta(flags)
            first_path = _title_root(finding)
            foreign_title = ""
            if first_path and _normalise_title(first_path) != _normalise_title(document_title):
                foreign_title = first_path
            member_findings = [finding] + related
            member_ids = [
                _clean_text(row.get("finding_id"))
                for row in member_findings
                if _clean_text(row.get("finding_id"))
            ]
            review = self._aggregate_reviews(member_ids, reviews)
            related_text = ""
            for root in related:
                root_flags = {_clean_text(item) for item in (root.get("flags") or [])}
                if "multiple_abstract_sections_in_document" in root_flags:
                    abstract_chunks = _extract_abstract_chunks(root)
                    chunk_labels = "、".join(
                        f"{doc_id}_{chunk_id}" for chunk_id in abstract_chunks
                    )
                    related_text = (
                        f"同一根因：全文检测到 {len(abstract_chunks) or 2} 个摘要段"
                        f"（文本块 {chunk_labels or '位置见审计记录'}），与当前跨文章风险合并审核。"
                    )
                    break
            groups.append(
                {
                    "group_id": primary_id,
                    "finding_id": primary_id,
                    "member_finding_ids": member_ids,
                    "severity": _clean_text(finding.get("severity")) or "high",
                    "severity_label": "高风险",
                    "title": meta["title"],
                    "cause": meta["cause"],
                    "suggestion": meta["suggestion"],
                    "rule_title": flags[0] if flags else "boundary_audit",
                    "flags": flags,
                    "page_label": _page_label(
                        finding.get("pdf_page_start"), finding.get("pdf_page_end")
                    ),
                    "chunk_uid": _clean_text(finding.get("chunk_uid")),
                    "title_path": list(finding.get("title_path") or []),
                    "foreign_title": foreign_title,
                    "snippet": _clean_text(finding.get("snippet")),
                    "related_summary": related_text,
                    "impact": impact,
                    "members": [
                        {
                            "finding_id": _clean_text(row.get("finding_id")),
                            "severity": _clean_text(row.get("severity")),
                            "chunk_uid": _clean_text(row.get("chunk_uid")),
                            "flags": list(row.get("flags") or []),
                            "snippet": _clean_text(row.get("snippet")),
                            "page_label": _page_label(
                                row.get("pdf_page_start"), row.get("pdf_page_end")
                            ),
                        }
                        for row in member_findings
                    ],
                    "review": review,
                    "primary": True,
                }
            )

        for finding in findings:
            finding_id = _clean_text(finding.get("finding_id"))
            if finding in high_findings or finding_id in used_root_ids:
                continue
            flags = [_clean_text(item) for item in (finding.get("flags") or []) if _clean_text(item)]
            meta = _rule_meta(flags)
            review = self._aggregate_reviews([finding_id], reviews)
            groups.append(
                {
                    "group_id": finding_id,
                    "finding_id": finding_id,
                    "member_finding_ids": [finding_id],
                    "severity": _clean_text(finding.get("severity")) or "medium",
                    "severity_label": (
                        "高风险" if finding.get("severity") == "high" else "需复核"
                    ),
                    "title": meta["title"],
                    "cause": meta["cause"],
                    "suggestion": meta["suggestion"],
                    "rule_title": flags[0] if flags else "boundary_audit",
                    "flags": flags,
                    "page_label": _page_label(
                        finding.get("pdf_page_start"), finding.get("pdf_page_end")
                    ),
                    "chunk_uid": _clean_text(finding.get("chunk_uid")),
                    "title_path": list(finding.get("title_path") or []),
                    "foreign_title": "",
                    "snippet": _clean_text(finding.get("snippet")),
                    "related_summary": "",
                    "impact": self._impact(
                        store,
                        doc_id,
                        [_clean_text(finding.get("chunk_uid"))]
                        if _clean_text(finding.get("chunk_uid"))
                        else [],
                    ),
                    "members": [
                        {
                            "finding_id": finding_id,
                            "severity": _clean_text(finding.get("severity")),
                            "chunk_uid": _clean_text(finding.get("chunk_uid")),
                            "flags": flags,
                            "snippet": _clean_text(finding.get("snippet")),
                            "page_label": _page_label(
                                finding.get("pdf_page_start"), finding.get("pdf_page_end")
                            ),
                        }
                    ],
                    "review": review,
                    "primary": False,
                }
            )

        review_counts = {"pending": 0, "confirmed": 0, "false_positive": 0, "deferred": 0, "resolved": 0, "mixed": 0}
        for group in groups:
            status = _clean_text(group.get("review", {}).get("status")) or "pending"
            review_counts[status] = review_counts.get(status, 0) + 1
        active_groups = [
            group
            for group in groups
            if (_clean_text(group.get("review", {}).get("status")) or "pending")
            not in CLEARED_STATUSES
        ]
        cleared_groups = [group for group in groups if group not in active_groups]
        active_finding_ids = {
            _clean_text(finding_id)
            for group in active_groups
            for finding_id in (group.get("member_finding_ids") or [])
            if _clean_text(finding_id)
        }
        risk_high_raw = sum(1 for row in findings if row.get("severity") == "high")
        risk_medium_raw = sum(1 for row in findings if row.get("severity") == "medium")
        risk_active_high = sum(
            1
            for row in findings
            if row.get("severity") == "high"
            and _clean_text(row.get("finding_id")) in active_finding_ids
        )
        risk_active_medium = sum(
            1
            for row in findings
            if row.get("severity") == "medium"
            and _clean_text(row.get("finding_id")) in active_finding_ids
        )
        result["risk_groups"] = groups
        result["risk_high_raw"] = risk_high_raw
        result["risk_medium_raw"] = risk_medium_raw
        result["risk_active_high"] = risk_active_high
        result["risk_active_medium"] = risk_active_medium
        result["risk_cleared_findings"] = len(findings) - len(active_finding_ids)
        result["risk_summary"] = {
            "raw_findings": len(findings),
            "grouped_findings": len(groups),
            "high": risk_high_raw,
            "medium": risk_medium_raw,
            "active_high": risk_active_high,
            "active_medium": risk_active_medium,
            "review_counts": review_counts,
            "pending_groups": review_counts.get("pending", 0),
            "reviewed_groups": len(groups) - review_counts.get("pending", 0),
            "active_groups": len(active_groups),
            "cleared_groups": len(cleared_groups),
            "audit_source": "_audit/177_boundary_audit.jsonl",
            "review_overlay": "kb_risk_reviews/reviews.json",
            "source_mutated": False,
        }
        return result

    def summary(self, store: KnowledgeBaseStore, payload: Dict[str, Any]) -> Dict[str, Any]:
        result = deepcopy(payload)
        entries = self.review_map(store)
        counts = {status: 0 for status in VALID_STATUSES}
        for entry in entries.values():
            status = _clean_text(entry.get("status")) or "pending"
            counts[status] = counts.get(status, 0) + 1
        active_high = 0
        active_medium = 0
        open_findings = 0
        cleared_findings = 0
        documents_with_active_high_risk = 0
        for row in store.document_rows():
            doc_id = _as_int(row.get("doc_id"), -1)
            doc_active_high = 0
            for finding in store.risk_findings_for_document(doc_id):
                finding_id = _clean_text(finding.get("finding_id"))
                status = _clean_text((entries.get(finding_id) or {}).get("status")) or "pending"
                if status in CLEARED_STATUSES:
                    cleared_findings += 1
                    continue
                open_findings += 1
                severity = _clean_text(finding.get("severity"))
                if severity == "high":
                    active_high += 1
                    doc_active_high += 1
                elif severity == "medium":
                    active_medium += 1
            if doc_active_high > 0:
                documents_with_active_high_risk += 1
        quality = result.setdefault("quality", {})
        quality["risk_active_high"] = active_high
        quality["risk_active_medium"] = active_medium
        quality["documents_with_active_high_risk"] = documents_with_active_high_risk
        result["risk_review"] = {
            "status_counts": counts,
            "reviewed": sum(count for status, count in counts.items() if status != "pending"),
            "pending": counts.get("pending", 0),
            "open_findings": open_findings,
            "cleared_findings": cleared_findings,
            "active_high": active_high,
            "active_medium": active_medium,
            "documents_with_active_high_risk": documents_with_active_high_risk,
        }
        return result

    def apply_list(self, store: KnowledgeBaseStore, payload: Dict[str, Any]) -> Dict[str, Any]:
        result = deepcopy(payload)
        reviews = self.review_map(store)
        for item in result.get("items", []):
            if not isinstance(item, dict):
                continue
            doc_id = _as_int(item.get("doc_id"), -1)
            findings = store.risk_findings_for_document(doc_id)
            active = []
            for finding in findings:
                finding_id = _clean_text(finding.get("finding_id"))
                status = _clean_text((reviews.get(finding_id) or {}).get("status")) or "pending"
                if status not in CLEARED_STATUSES:
                    active.append(finding)
            raw_high = sum(1 for finding in findings if _clean_text(finding.get("severity")) == "high")
            raw_medium = sum(1 for finding in findings if _clean_text(finding.get("severity")) == "medium")
            active_high = sum(1 for finding in active if _clean_text(finding.get("severity")) == "high")
            active_medium = sum(1 for finding in active if _clean_text(finding.get("severity")) == "medium")
            item["risk_high_raw"] = raw_high
            item["risk_medium_raw"] = raw_medium
            item["risk_high"] = active_high
            item["risk_medium"] = active_medium
            item["risk_cleared"] = len(findings) - len(active)
            item["risk_review_status"] = (
                "open" if active else ("cleared" if findings else "clear")
            )
        return result

    def cancel_open(
        self,
        store: KnowledgeBaseStore,
        *,
        status: str = "false_positive",
        note: str = "",
        reviewer: str = "admin",
    ) -> Dict[str, Any]:
        status_value = self._validate_status(status)
        if status_value not in CLEARED_STATUSES:
            raise RiskReviewError("批量取消只能使用误报或已解决状态")
        reviews = self.review_map(store)
        documents = 0
        findings_total = 0
        for row in store.document_rows():
            doc_id = _as_int(row.get("doc_id"), -1)
            finding_ids = []
            for finding in store.risk_findings_for_document(doc_id):
                finding_id = _clean_text(finding.get("finding_id"))
                if not finding_id:
                    continue
                current = _clean_text((reviews.get(finding_id) or {}).get("status")) or "pending"
                if current not in CLEARED_STATUSES:
                    finding_ids.append(finding_id)
            if not finding_ids:
                continue
            documents += 1
            for offset in range(0, len(finding_ids), 50):
                batch = finding_ids[offset : offset + 50]
                self.decide(
                    store,
                    doc_id,
                    batch,
                    status=status_value,
                    note=note,
                    reviewer=reviewer,
                )
                findings_total += len(batch)
        return {
            "ok": True,
            "documents": documents,
            "findings": findings_total,
            "status": status_value,
            "status_label": _status_label(status_value),
        }


def _extract_abstract_chunks(row: Dict[str, Any]) -> List[int]:
    values = re.findall(r"\d+", _clean_text(row.get("snippet")))
    return [int(value) for value in values]


__all__ = [
    "KnowledgeRiskReviewStore",
    "RiskReviewError",
    "VALID_STATUSES",
    "CLEARED_STATUSES",
    "STATUS_LABELS",
]
