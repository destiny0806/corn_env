#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Review and apply unresolved terms from incremental normalization."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from kg_clean.io_utils import read_json, read_jsonl
from kg_clean.output_paths import NORMALIZATION_RESULT_DIR
from webapp.kb_release import (
    DATASET_DIRNAME,
    ReleaseError,
    read_release,
    release_dir,
    safe_release_id,
    update_release_meta,
)


ROOT = Path(__file__).resolve().parents[1]
NORMALIZATION_REVIEW_DIRNAME = "normalization_review"
DECISIONS_FILE = "normalization_decisions.jsonl"
SUMMARY_FILE = "normalization_summary.json"
AUDIT_FILE = "normalization_audit.jsonl"
LOCK_FILE = ".normalization_review.lock"
REVIEW_CANDIDATES_FILE = "10_normalization_review.jsonl"
MAP_FILES = {
    "entities": "10_entities_replace_map.json",
    "relations": "10_relations_replace_map.json",
    "locations": "10_locations_replace_map.json",
    "times": "10_times_replace_map.json",
    "crops": "10_crops_replace_map.json",
    "diseases": "10_diseases_replace_map.json",
}
VALID_ACTIONS = {"approve", "reject", "edit"}


class NormalizationReviewError(RuntimeError):
    pass


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return [dict(row) for row in read_jsonl(path) if isinstance(row, dict)]


def _candidate_id(release_id: str, row: Dict[str, Any]) -> str:
    payload = json.dumps(
        [
            release_id,
            row.get("category"),
            row.get("term"),
            row.get("normalized_term"),
            row.get("canonical"),
            row.get("numeric_signature"),
        ],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return "nc_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _effective_status(decision: Optional[Dict[str, Any]]) -> str:
    if not decision:
        return "pending"
    return {
        "approve": "approved",
        "reject": "rejected",
        "edit": "edited",
    }.get(str(decision.get("action") or ""), "pending")


def _latest_decisions(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    latest: Dict[str, Dict[str, Any]] = {}
    for raw in rows:
        candidate_id = str(raw.get("candidate_id") or "").strip()
        if candidate_id:
            latest[candidate_id] = dict(raw)
    return latest


def _build_summary(
    *,
    release_id: str,
    candidates: List[Dict[str, Any]],
    decisions: List[Dict[str, Any]],
    previous: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    previous = previous or {}
    latest = _latest_decisions(decisions)
    status_counts: Dict[str, int] = {}
    category_counts: Dict[str, int] = {}
    for candidate in candidates:
        status = _effective_status(latest.get(str(candidate.get("candidate_id"))))
        status_counts[status] = status_counts.get(status, 0) + 1
        category = str(candidate.get("category") or "unknown")
        category_counts[category] = category_counts.get(category, 0) + 1
    pending = status_counts.get("pending", 0)
    applied = bool(previous.get("applied"))
    total = len(candidates)
    return {
        "ok": True,
        "release_id": release_id,
        "generated_at": _now(),
        "total": total,
        "pending": pending,
        "status_counts": status_counts,
        "category_counts": category_counts,
        "review_required": total > 0 and (pending > 0 or not applied),
        "can_apply": total > 0 and pending == 0 and not applied,
        "can_publish": total == 0 or applied,
        "applied": applied,
        "applied_at": previous.get("applied_at"),
        "applied_by": previous.get("applied_by"),
        "fact_review_required": previous.get("fact_review_required"),
        "fact_candidate_count": previous.get("fact_candidate_count"),
    }


def _load_candidates(root: Path, release_id: str) -> List[Dict[str, Any]]:
    path = root / DATASET_DIRNAME / NORMALIZATION_RESULT_DIR / REVIEW_CANDIDATES_FILE
    candidates: List[Dict[str, Any]] = []
    for raw in _read_rows(path):
        row = dict(raw)
        if not row.get("category") or not row.get("term") or not row.get("canonical"):
            continue
        row["candidate_id"] = _candidate_id(release_id, row)
        row["blocking"] = True
        candidates.append(row)
    candidates.sort(key=lambda row: (str(row.get("category")), str(row.get("term"))))
    return candidates


def _enrich_candidates(
    candidates: Iterable[Dict[str, Any]],
    decisions: Iterable[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    latest = _latest_decisions(decisions)
    result: List[Dict[str, Any]] = []
    for candidate in candidates:
        row = dict(candidate)
        decision = latest.get(str(row.get("candidate_id")))
        row["decision"] = decision
        row["status"] = _effective_status(decision)
        result.append(row)
    return result


def _run_fact_rebuild(root: Path) -> Dict[str, Any]:
    dataset = root / DATASET_DIRNAME
    log_path = root / NORMALIZATION_REVIEW_DIRNAME / "fact_rebuild.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "KG_OUTPUT_ROOT": str(dataset),
    }
    command = [sys.executable, str(ROOT / "scripts" / "11_build_facts.py"), "--output", str(dataset), "--force"]
    result = subprocess.run(
        command,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    log_path.write_text(
        "$ " + " ".join(command) + "\n" + (result.stdout or "") + (result.stderr or ""),
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise NormalizationReviewError(f"归一化应用后重建事实失败，日志：{log_path}")

    review_path = root / "review"
    if review_path.is_dir() and any(review_path.iterdir()):
        archive = (
            root
            / NORMALIZATION_REVIEW_DIRNAME
            / f"fact_review_invalidated_{time.strftime('%Y%m%d_%H%M%S')}"
        )
        shutil.move(str(review_path), str(archive))

    from webapp.kb_fact_review import FactReviewStore, build_fact_candidates

    meta = read_release(root)
    source_dataset = str(meta.get("source_dataset") or "")
    candidate_result = build_fact_candidates(
        root,
        base_dataset_dir=Path(source_dataset) if source_dataset else None,
    )
    release_id = safe_release_id(str(meta.get("release_id") or root.name))
    fact_summary = FactReviewStore(root.parent).summary(release_id)
    return {"candidate_result": candidate_result, "fact_summary": fact_summary}


class NormalizationReviewStore:
    """Review unresolved normalization terms and apply the approved mappings."""

    def __init__(self, release_root: Path | str):
        self.release_root = Path(release_root).expanduser().resolve()
        self._lock = threading.RLock()

    def _root(self, release_id: str) -> Path:
        root = release_dir(self.release_root, release_id)
        if not root.is_dir():
            raise NormalizationReviewError(f"发布目录不存在：{root}")
        return root

    def _review(self, release_id: str) -> Path:
        return self._root(release_id) / NORMALIZATION_REVIEW_DIRNAME

    @contextlib.contextmanager
    def _exclusive(self, release_id: str):
        root = self._root(release_id)
        lock_path = root / NORMALIZATION_REVIEW_DIRNAME / LOCK_FILE
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with lock_path.open("a+", encoding="utf-8") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield root
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _load(self, release_id: str) -> tuple[Path, List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        root = self._root(release_id)
        review = root / NORMALIZATION_REVIEW_DIRNAME
        candidates = _load_candidates(root, safe_release_id(release_id))
        decisions = _read_rows(review / DECISIONS_FILE)
        previous = read_json(review / SUMMARY_FILE, default={}) or {}
        return root, candidates, decisions, previous

    def summary(self, release_id: str) -> Dict[str, Any]:
        root, candidates, decisions, previous = self._load(release_id)
        summary = _build_summary(
            release_id=safe_release_id(release_id),
            candidates=candidates,
            decisions=decisions,
            previous=previous,
        )
        review = root / NORMALIZATION_REVIEW_DIRNAME
        review.mkdir(parents=True, exist_ok=True)
        _atomic_json(review / SUMMARY_FILE, summary)
        update_release_meta(
            root,
            normalization_review={
                "total": summary["total"],
                "pending": summary["pending"],
                "applied": summary["applied"],
                "review_required": summary["review_required"],
            },
        )
        return summary

    def list_candidates(
        self,
        release_id: str,
        *,
        status: str = "",
        category: str = "",
        query: str = "",
        page: int = 1,
        page_size: int = 30,
    ) -> Dict[str, Any]:
        _, candidates, decisions, _ = self._load(release_id)
        rows = _enrich_candidates(candidates, decisions)
        if status:
            rows = [row for row in rows if row.get("status") == status]
        if category:
            rows = [row for row in rows if row.get("category") == category]
        needle = str(query or "").strip().casefold()
        if needle:
            rows = [
                row
                for row in rows
                if needle in " ".join(
                    str(row.get(key) or "")
                    for key in ("term", "normalized_term", "canonical", "reason", "category")
                ).casefold()
            ]
        page_size = max(1, min(int(page_size), 200))
        pages = max(1, (len(rows) + page_size - 1) // page_size)
        page = max(1, min(int(page), pages))
        start = (page - 1) * page_size
        return {
            "ok": True,
            "items": rows[start:start + page_size],
            "total": len(rows),
            "page": page,
            "pages": pages,
            "page_size": page_size,
        }

    def get_candidate(self, release_id: str, candidate_id: str) -> Dict[str, Any]:
        _, candidates, decisions, _ = self._load(release_id)
        for row in _enrich_candidates(candidates, decisions):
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
        edited_canonical: str = "",
    ) -> Dict[str, Any]:
        action = str(action or "").strip()
        if action not in VALID_ACTIONS:
            raise NormalizationReviewError(f"不支持的审核动作：{action}")
        with self._exclusive(release_id) as root:
            review = root / NORMALIZATION_REVIEW_DIRNAME
            _, candidates, decisions, previous = self._load(release_id)
            if previous.get("applied"):
                raise NormalizationReviewError("归一化审核已经应用，不能再修改决定")
            by_id = {str(row.get("candidate_id")): row for row in candidates}
            ids = [str(value) for value in candidate_ids if str(value)]
            if not ids:
                raise NormalizationReviewError("至少选择一条归一化候选")
            missing = [value for value in ids if value not in by_id]
            if missing:
                raise NormalizationReviewError(f"未找到归一化候选：{missing[:5]}")
            canonical = str(edited_canonical or "").strip()
            if action == "edit" and not canonical:
                raise NormalizationReviewError("编辑批准必须填写目标 canonical")
            now = _now()
            for candidate_id in ids:
                candidate = by_id[candidate_id]
                target = canonical if action == "edit" else str(candidate.get("canonical") or "")
                _append_jsonl(
                    review / DECISIONS_FILE,
                    {
                        "release_id": safe_release_id(release_id),
                        "candidate_id": candidate_id,
                        "category": candidate.get("category"),
                        "term": candidate.get("term"),
                        "normalized_term": candidate.get("normalized_term"),
                        "action": action,
                        "canonical": target,
                        "note": str(note or "")[:2000],
                        "actor": str(actor or "系统管理员")[:160],
                        "created_at": now,
                    },
                )
            updated_decisions = _read_rows(review / DECISIONS_FILE)
            summary = _build_summary(
                release_id=safe_release_id(release_id),
                candidates=candidates,
                decisions=updated_decisions,
                previous=previous,
            )
            _atomic_json(review / SUMMARY_FILE, summary)
            _append_jsonl(
                review / AUDIT_FILE,
                {
                    "event": "normalization_decisions_recorded",
                        "actor": str(actor or "系统管理员")[:160],
                    "action": action,
                    "candidate_ids": ids,
                    "note": str(note or "")[:2000],
                    "created_at": now,
                },
            )
            return {"ok": True, "summary": summary, "count": len(ids)}

    def apply(self, release_id: str, *, actor: str) -> Dict[str, Any]:
        with self._exclusive(release_id) as root:
            review = root / NORMALIZATION_REVIEW_DIRNAME
            _, candidates, decisions, previous = self._load(release_id)
            if not candidates:
                return {"ok": True, "summary": self.summary(release_id), "changes": [], "fact_review": None}
            latest = _latest_decisions(decisions)
            pending = [
                row
                for row in candidates
                if _effective_status(latest.get(str(row.get("candidate_id")))) == "pending"
            ]
            if pending:
                raise NormalizationReviewError(f"仍有 {len(pending)} 条归一化候选待审核")

            dataset = root / DATASET_DIRNAME
            result_dir = dataset / NORMALIZATION_RESULT_DIR
            changes: List[Dict[str, Any]] = []
            for category, filename in MAP_FILES.items():
                path = result_dir / filename
                payload = read_json(path, default={}) or {}
                mapping = payload.get("global_replace_map", payload.get("replace_map", payload)) if isinstance(payload, dict) else {}
                mapping = dict(mapping) if isinstance(mapping, dict) else {}
                changed = 0
                for candidate in candidates:
                    if candidate.get("category") != category:
                        continue
                    decision = latest.get(str(candidate.get("candidate_id"))) or {}
                    action = str(decision.get("action") or "")
                    if action not in {"approve", "edit"}:
                        continue
                    normalized = str(candidate.get("normalized_term") or candidate.get("term") or "").strip()
                    canonical = str(
                        decision.get("canonical")
                        if action == "edit"
                        else candidate.get("canonical") or ""
                    ).strip()
                    if not normalized or not canonical or normalized == canonical:
                        continue
                    if mapping.get(normalized) != canonical:
                        mapping[normalized] = canonical
                        changed += 1
                if isinstance(payload, dict):
                    payload = dict(payload)
                    payload["global_replace_map"] = dict(sorted(mapping.items()))
                    payload["num_replacements"] = len(mapping)
                    payload["normalization_review_applied"] = True
                else:
                    payload = {"global_replace_map": dict(sorted(mapping.items())), "num_replacements": len(mapping)}
                _atomic_json(path, payload)
                changes.append({"category": category, "added": changed, "map_path": str(path)})

            rebuild = _run_fact_rebuild(root)
            fact_summary = rebuild["fact_summary"]
            fact_pending = int(fact_summary.get("total") or 0)
            now = _now()
            summary = _build_summary(
                release_id=safe_release_id(release_id),
                candidates=candidates,
                decisions=decisions,
                previous={
                    **previous,
                    "applied": True,
                    "applied_at": now,
                    "applied_by": str(actor or "系统管理员")[:160],
                    "fact_review_required": fact_pending > 0,
                    "fact_candidate_count": fact_pending,
                },
            )
            _atomic_json(review / SUMMARY_FILE, summary)
            state = "review_required" if fact_pending else "prepared"
            update_release_meta(
                root,
                state=state,
                review_stage="facts" if fact_pending else "none",
                normalization_review_state="applied",
                normalization_review_applied_at=now,
                normalization_review_applied_by=str(actor or "系统管理员")[:160],
                normalization_review={
                    "total": summary["total"],
                    "pending": 0,
                    "applied": True,
                    "review_required": False,
                    "fact_candidate_count": fact_pending,
                },
                review_candidate_count=fact_pending,
                prepared_at=now if not fact_pending else None,
            )
            _append_jsonl(
                review / AUDIT_FILE,
                {
                    "event": "normalization_review_applied",
                    "actor": str(actor or "系统管理员")[:160],
                    "changes": changes,
                    "fact_review_required": fact_pending > 0,
                    "fact_candidate_count": fact_pending,
                    "created_at": now,
                },
            )
            return {
                "ok": True,
                "summary": summary,
                "changes": changes,
                "fact_review": fact_summary,
                "state": state,
            }


def assert_normalization_review_ready(release_path: Path | str) -> None:
    root = Path(release_path).expanduser().resolve()
    candidate_path = root / DATASET_DIRNAME / NORMALIZATION_RESULT_DIR / REVIEW_CANDIDATES_FILE
    if not candidate_path.is_file():
        return
    release_id = safe_release_id(str(read_release(root).get("release_id") or root.name))
    summary = NormalizationReviewStore(root.parent).summary(release_id)
    if summary.get("pending"):
        raise ReleaseError(f"仍有 {summary['pending']} 条归一化词项待审核，不能发布")
    if summary.get("total") and not summary.get("applied"):
        raise ReleaseError("归一化审核尚未应用，不能发布该版本")


__all__ = [
    "DECISIONS_FILE",
    "NORMALIZATION_REVIEW_DIRNAME",
    "NormalizationReviewError",
    "NormalizationReviewStore",
    "SUMMARY_FILE",
    "assert_normalization_review_ready",
]
