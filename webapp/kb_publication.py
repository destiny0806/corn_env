#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Atomic publication and rollback for immutable knowledge-base releases."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from webapp.kb_release import (
    DATASET_DIRNAME,
    ReleaseError,
    list_releases,
    read_release,
    release_dir,
    safe_release_id,
    update_release_meta,
    validate_release,
)
from webapp.kb_fact_review import REVIEW_DIRNAME, SUMMARY_FILE, assert_release_review_ready
from webapp.kb_normalization_review import (
    NORMALIZATION_REVIEW_DIRNAME,
    SUMMARY_FILE as NORMALIZATION_SUMMARY_FILE,
    assert_normalization_review_ready,
)


PUBLICATION_FILE = "active_release.json"
HISTORY_FILE = "publication_history.jsonl"
RELEASE_MANIFEST_FILE = "release_manifest.json"
ACTIVE_MANIFEST_FILE = "active_release_manifest.json"
FINGERPRINT_FILES = (
    "01_documents.json",
    "03_structure.json",
    "04_chunks.jsonl",
    "05_keypoints.jsonl",
    "06_evidence.jsonl",
    "07_triple_mentions.jsonl",
    "11_facts.jsonl",
)


class PublicationError(RuntimeError):
    """Raised when a release cannot be validated or activated safely."""


PrepareCallback = Callable[[Path, Dict[str, Any], Dict[str, Any]], Any]


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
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


def _append_history(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _dataset_signature(dataset_dir: Path) -> str:
    """Cheap signature used by the frequently-read baseline pointer."""
    digest = hashlib.sha256()
    for name in FINGERPRINT_FILES:
        path = dataset_dir / name
        try:
            stat = path.stat()
        except OSError:
            digest.update(f"{name}:missing\n".encode("utf-8"))
            continue
        digest.update(f"{name}:{stat.st_size}:{stat.st_mtime_ns}\n".encode("utf-8"))
    return digest.hexdigest()[:20]


def dataset_fingerprint(dataset_dir: Path | str) -> str:
    """Return a reproducible content fingerprint for the release manifest."""
    root = Path(dataset_dir).expanduser().resolve()
    digest = hashlib.sha256()
    for name in FINGERPRINT_FILES:
        path = root / name
        digest.update(f"{name}\0".encode("utf-8"))
        if not path.is_file():
            digest.update(b"missing\0")
            continue
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        digest.update(b"\0")
    return f"sha256:{digest.hexdigest()}"


def _read_document_ids(dataset_dir: Path) -> List[int]:
    path = dataset_dir / "01_documents.json"
    if not path.is_file():
        raise PublicationError(f"数据集缺少 01_documents.json：{dataset_dir}")
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PublicationError(f"无法读取文献登记：{path}") from exc
    if not isinstance(rows, list):
        raise PublicationError(f"文献登记格式错误：{path}")
    result: List[int] = []
    for row in rows:
        if not isinstance(row, dict) or row.get("doc_id") is None:
            continue
        try:
            result.append(int(row["doc_id"]))
        except (TypeError, ValueError):
            continue
    return sorted(set(result))


class KnowledgePublicationManager:
    """Manage one active dataset pointer shared by KB, graph and retrieval."""

    def __init__(
        self,
        base_dataset_dir: Path | str,
        *,
        release_root: Path | str | None = None,
        state_dir: Path | str | None = None,
    ):
        self.base_dataset_dir = Path(base_dataset_dir).expanduser().resolve()
        self.release_root = (
            Path(release_root).expanduser().resolve()
            if release_root
            else self.base_dataset_dir.parent / "05_ingest" / "releases"
        )
        self.state_dir = (
            Path(state_dir).expanduser().resolve()
            if state_dir
            else self.base_dataset_dir.parent / "05_ingest"
        )
        self.pointer_path = self.state_dir / PUBLICATION_FILE
        self.history_path = self.state_dir / HISTORY_FILE
        self.active_manifest_path = self.state_dir / ACTIVE_MANIFEST_FILE
        self.manifest_archive_dir = self.state_dir / "release_manifests"
        self.lock_path = self.state_dir / ".publication.lock"
        self._lock = threading.RLock()

    @contextlib.contextmanager
    def _exclusive_lock(self):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self.lock_path.open("a+", encoding="utf-8") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _baseline_pointer(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "source": "baseline",
            "active_release_id": None,
            "release_path": None,
            "dataset_dir": str(self.base_dataset_dir),
            "version": f"baseline:{_dataset_signature(self.base_dataset_dir)}",
            "previous_release_id": None,
            "activated_at": None,
            "activated_by": None,
            "action": "baseline",
        }

    def _pointer_unlocked(self) -> Dict[str, Any]:
        if not self.pointer_path.is_file():
            return self._baseline_pointer()
        try:
            raw = json.loads(self.pointer_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PublicationError(f"发布指针损坏：{self.pointer_path}") from exc
        if not isinstance(raw, dict):
            raise PublicationError(f"发布指针格式错误：{self.pointer_path}")
        release_id = str(raw.get("active_release_id") or "").strip()
        if not release_id:
            active = self._baseline_pointer()
            active.update(
                {
                    "previous_release_id": raw.get("previous_release_id"),
                    "activated_at": raw.get("activated_at"),
                    "activated_by": raw.get("activated_by"),
                    "action": raw.get("action") or "rollback",
                }
            )
            return active
        release_id = safe_release_id(release_id)
        path = release_dir(self.release_root, release_id)
        dataset = path / DATASET_DIRNAME
        if not dataset.is_dir():
            raise PublicationError(f"活动发布缺少数据集目录：{dataset}")
        meta = read_release(path)
        return {
            "schema_version": 1,
            "source": "release",
            "active_release_id": release_id,
            "release_path": str(path),
            "dataset_dir": str(dataset),
            "version": f"release:{release_id}",
            "previous_release_id": raw.get("previous_release_id"),
            "activated_at": raw.get("activated_at"),
            "activated_by": raw.get("activated_by"),
            "action": raw.get("action") or "publish",
            "job_doc_id": meta.get("job_doc_id"),
            "target_doc_ids": list(meta.get("target_doc_ids") or []),
            "document_count": meta.get("document_count"),
        }

    def active(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._pointer_unlocked())

    def _release_candidate(self, release_id: str) -> Dict[str, Any]:
        release = safe_release_id(release_id)
        path = release_dir(self.release_root, release)
        if not path.is_dir():
            raise PublicationError(f"发布目录不存在：{path}")
        meta = read_release(path)
        dataset = path / DATASET_DIRNAME
        if not dataset.is_dir():
            raise PublicationError(f"发布缺少数据集目录：{dataset}")
        target_ids = sorted({int(value) for value in (meta.get("target_doc_ids") or [])})
        if not target_ids:
            raise PublicationError("发布元数据缺少 target_doc_ids")
        return {
            "release_id": release,
            "release_path": str(path),
            "dataset_dir": str(dataset),
            "meta": meta,
            "target_doc_ids": target_ids,
        }

    def _validated_candidate(self, release_id: str) -> Dict[str, Any]:
        candidate = self._release_candidate(release_id)
        meta = candidate["meta"]
        state = str(meta.get("state") or "")
        if state not in {"prepared", "published"}:
            raise PublicationError(f"发布状态为 {state or 'unknown'}，不能激活")
        validation = validate_release(
            candidate["release_path"],
            expected_doc_ids=candidate["target_doc_ids"],
            through_step=12,
        )
        if not validation.get("ok"):
            try:
                update_release_meta(
                    candidate["release_path"],
                    last_validation=validation,
                    last_validation_at=_now(),
                )
            except Exception:
                pass
            errors = "；".join(validation.get("errors", [])[:5])
            raise PublicationError(f"发布完整性校验失败：{errors or '未知错误'}")
        try:
            assert_normalization_review_ready(candidate["release_path"])
            assert_release_review_ready(candidate["release_path"])
        except ReleaseError as exc:
            raise PublicationError(str(exc)) from exc
        candidate["validation"] = validation
        return candidate

    def _activate(
        self,
        *,
        release_id: Optional[str],
        dataset_dir: Path,
        action: str,
        actor: str,
        target_doc_ids: Iterable[int],
        validation: Optional[Dict[str, Any]],
        previous: Dict[str, Any],
        prepare: Optional[PrepareCallback],
        prepare_result: Any = None,
        release_path: Optional[Path] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if prepare is not None:
            prepare_result = prepare(
                dataset_dir,
                dict(meta or {}),
                dict(validation or {}),
            )
        previous_release_id = previous.get("active_release_id")
        activated_at = _now()
        fingerprint = dataset_fingerprint(dataset_dir)
        signature = _dataset_signature(dataset_dir)
        version = f"release:{release_id}" if release_id else f"baseline:{signature}"
        target_ids = sorted({int(value) for value in target_doc_ids})
        context = prepare_result if isinstance(prepare_result, dict) else {}
        validation_payload = validation or {}
        manifest = {
            "schema_version": 1,
            "release_id": release_id,
            "source": "release" if release_id else "baseline",
            "version": version,
            "dataset_dir": str(dataset_dir),
            "dataset_fingerprint": fingerprint,
            "dataset_signature": signature,
            "document_count": len(target_ids),
            "target_doc_ids": target_ids,
            "validation": {
                "ok": bool(validation_payload.get("ok", validation is None)),
                "counts": validation_payload.get("counts") or {},
                "errors": list(validation_payload.get("errors") or []),
            },
            "runtime": context.get("runtime") or {},
            "external_indices": context.get("external_indices") or {
                "milvus": {
                    "status": "not_synced",
                    "detail": "Web 本地快照已切换；未执行 Milvus 版本同步",
                },
                "neo4j": {
                    "status": "not_synced",
                    "detail": "Web 本地快照已切换；未执行 Neo4j 版本同步",
                },
            },
            "status": "activated",
            "action": action,
            "generated_at": activated_at,
            "generated_by": str(actor or "系统管理员")[:160],
        }
        manifest_path = self.manifest_archive_dir / f"{version.replace(':', '_')}.json"
        _atomic_write_json(manifest_path, manifest)
        if release_path is not None:
            try:
                _atomic_write_json(release_path / RELEASE_MANIFEST_FILE, manifest)
            except OSError:
                pass
        pointer = {
            "schema_version": 1,
            "source": "release" if release_id else "baseline",
            "active_release_id": release_id,
            "release_path": str(release_path) if release_path else None,
            "dataset_dir": str(dataset_dir),
            "previous_release_id": previous_release_id,
            "activated_at": activated_at,
            "activated_by": str(actor or "系统管理员")[:160],
            "action": action,
        }
        _atomic_write_json(self.pointer_path, pointer)
        manifest_warning = None
        try:
            _atomic_write_json(self.active_manifest_path, manifest)
        except OSError as exc:
            manifest_warning = f"活动版本已切换，但活动清单写入失败：{exc}"
        if release_path is not None:
            try:
                update_release_meta(
                    release_path,
                    state="published",
                    activated_at=activated_at,
                    activated_by=pointer["activated_by"],
                    validation=validation,
                )
            except Exception:
                pass
        history = {
            "schema_version": 1,
            "action": action,
            "release_id": release_id,
            "previous_release_id": previous_release_id,
            "dataset_dir": str(dataset_dir),
            "target_doc_ids": target_ids,
            "document_count": len(target_ids),
            "dataset_fingerprint": fingerprint,
            "manifest_path": str(manifest_path),
            "validation": validation,
            "activated_at": activated_at,
            "activated_by": pointer["activated_by"],
        }
        try:
            _append_history(self.history_path, history)
        except OSError:
            pass
        active = self._pointer_unlocked()
        return {
            "ok": True,
            "action": action,
            "active": active,
            "previous": previous,
            "target_doc_ids": target_ids,
            "validation": validation,
            "dataset_fingerprint": fingerprint,
            "manifest_path": str(manifest_path),
            "manifest": manifest,
            "manifest_warning": manifest_warning,
        }

    def publish(
        self,
        release_id: str,
        *,
        actor: str = "系统管理员",
        prepare: Optional[PrepareCallback] = None,
    ) -> Dict[str, Any]:
        with self._exclusive_lock():
            previous = self._pointer_unlocked()
            candidate = self._validated_candidate(release_id)
            if previous.get("active_release_id") == candidate["release_id"]:
                raise PublicationError("该发布已经是当前活动版本")
            prepare_result = None
            if prepare is not None:
                prepare_result = prepare(
                    Path(candidate["dataset_dir"]),
                    dict(candidate["meta"]),
                    dict(candidate["validation"]),
                )
            return self._activate(
                release_id=candidate["release_id"],
                dataset_dir=Path(candidate["dataset_dir"]),
                action="publish",
                actor=actor,
                target_doc_ids=candidate["target_doc_ids"],
                validation=candidate["validation"],
                previous=previous,
                prepare=None,
                prepare_result=prepare_result,
                release_path=Path(candidate["release_path"]),
                meta=candidate["meta"],
            )

    def rollback(
        self,
        target_release_id: Optional[str] = None,
        *,
        actor: str = "系统管理员",
        prepare: Optional[PrepareCallback] = None,
    ) -> Dict[str, Any]:
        with self._exclusive_lock():
            previous = self._pointer_unlocked()
            target = str(target_release_id or "").strip() or str(previous.get("previous_release_id") or "").strip()
            if target:
                candidate = self._validated_candidate(target)
                if previous.get("active_release_id") == candidate["release_id"]:
                    raise PublicationError("目标发布已经是当前活动版本")
                prepare_result = None
                if prepare is not None:
                    prepare_result = prepare(
                        Path(candidate["dataset_dir"]),
                        dict(candidate["meta"]),
                        dict(candidate["validation"]),
                    )
                return self._activate(
                    release_id=candidate["release_id"],
                    dataset_dir=Path(candidate["dataset_dir"]),
                    action="rollback",
                    actor=actor,
                    target_doc_ids=candidate["target_doc_ids"],
                    validation=candidate["validation"],
                    previous=previous,
                    prepare=None,
                    prepare_result=prepare_result,
                    release_path=Path(candidate["release_path"]),
                    meta=candidate["meta"],
                )
            if previous.get("source") == "baseline":
                raise PublicationError("当前已经是基线版本，没有可回滚的目标")
            target_ids = _read_document_ids(self.base_dataset_dir)
            prepare_result = None
            if prepare is not None:
                prepare_result = prepare(
                    self.base_dataset_dir,
                    {"source": "baseline"},
                    {},
                )
            return self._activate(
                release_id=None,
                dataset_dir=self.base_dataset_dir,
                action="rollback",
                actor=actor,
                target_doc_ids=target_ids,
                validation=None,
                previous=previous,
                prepare=None,
                prepare_result=prepare_result,
                meta={"source": "baseline"},
            )

    def releases(self) -> List[Dict[str, Any]]:
        active = self.active()
        active_doc_ids = _read_document_ids(Path(active["dataset_dir"]))
        active_doc_set = set(active_doc_ids)
        items: List[Dict[str, Any]] = []
        for meta in list_releases(self.release_root):
            release_id = str(meta.get("release_id") or "").strip()
            if not release_id:
                continue
            try:
                path = release_dir(self.release_root, release_id)
            except ReleaseError:
                continue
            target_ids = meta.get("target_doc_ids") or []
            target_doc_ids = sorted({int(value) for value in target_ids})
            target_doc_set = set(target_doc_ids)
            added_ids = sorted(target_doc_set - active_doc_set)
            removed_ids = sorted(active_doc_set - target_doc_set)
            retained_ids = sorted(active_doc_set & target_doc_set)
            state = str(meta.get("state") or "")
            manifest_path = path / RELEASE_MANIFEST_FILE
            review_summary = {}
            review_path = path / REVIEW_DIRNAME / SUMMARY_FILE
            if review_path.is_file():
                try:
                    loaded_review = json.loads(review_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_review, dict):
                        review_summary = loaded_review
                except (OSError, json.JSONDecodeError):
                    review_summary = {}
            normalization_summary = {}
            normalization_path = path / NORMALIZATION_REVIEW_DIRNAME / NORMALIZATION_SUMMARY_FILE
            if normalization_path.is_file():
                try:
                    loaded_normalization = json.loads(normalization_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_normalization, dict):
                        normalization_summary = loaded_normalization
                except (OSError, json.JSONDecodeError):
                    normalization_summary = {}
            items.append(
                {
                    **meta,
                    "release_path": str(path),
                    "dataset_dir": str(path / DATASET_DIRNAME),
                    "manifest_path": str(manifest_path),
                    "has_manifest": manifest_path.is_file(),
                    "target_document_count": len(target_ids),
                    "active": active.get("active_release_id") == release_id,
                    "activatable": state in {"prepared", "published"},
                    "review": {
                        "required": bool(review_summary.get("review_required") or review_summary.get("total")),
                        "total": int(review_summary.get("total") or 0),
                        "pending": int(review_summary.get("pending") or 0),
                        "blocking_pending": int(review_summary.get("blocking_pending") or 0),
                        "applied": bool(review_summary.get("applied")),
                        "can_publish": bool(review_summary.get("can_publish")),
                        "applied_at": review_summary.get("applied_at"),
                    } if review_summary else None,
                    "normalization_review": {
                        "total": int(normalization_summary.get("total") or 0),
                        "pending": int(normalization_summary.get("pending") or 0),
                        "required": bool(normalization_summary.get("review_required")),
                        "applied": bool(normalization_summary.get("applied")),
                        "can_apply": bool(normalization_summary.get("can_apply")),
                        "applied_at": normalization_summary.get("applied_at"),
                    } if normalization_summary else None,
                    "change_preview": {
                        "base_document_count": len(active_doc_ids),
                        "target_document_count": len(target_doc_ids),
                        "added_document_ids": added_ids,
                        "removed_document_ids": removed_ids,
                        "retained_document_ids": retained_ids,
                        "added_count": len(added_ids),
                        "removed_count": len(removed_ids),
                        "retained_count": len(retained_ids),
                        "has_changes": bool(added_ids or removed_ids),
                    },
                }
            )
        items.sort(key=lambda row: str(row.get("created_at") or row.get("release_id") or ""), reverse=True)
        return items

    def history(self, limit: int = 30) -> List[Dict[str, Any]]:
        if not self.history_path.is_file():
            return []
        limit = max(1, min(int(limit), 200))
        rows: List[Dict[str, Any]] = []
        with self.history_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
        return rows[-limit:][::-1]

    def status(self) -> Dict[str, Any]:
        active = self.active()
        releases = self.releases()
        manifest = self.active_manifest()
        if manifest is not None:
            manifest = dict(manifest)
            manifest["stale"] = bool(
                manifest.get("dataset_dir") != active.get("dataset_dir")
                or manifest.get("version") != active.get("version")
                or manifest.get("dataset_signature") != _dataset_signature(Path(active["dataset_dir"]))
            )
        return {
            "ok": True,
            "active": active,
            "release_root": str(self.release_root),
            "pointer_path": str(self.pointer_path),
            "manifest_path": str(self.active_manifest_path),
            "manifest": manifest,
            "release_count": len(releases),
            "prepared_count": len([row for row in releases if row.get("state") == "prepared"]),
            "history": self.history(20),
        }

    def active_manifest(self) -> Optional[Dict[str, Any]]:
        if not self.active_manifest_path.is_file():
            return None
        try:
            payload = json.loads(self.active_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def manifest_matches_active(self) -> bool:
        active = self.active()
        manifest = self.active_manifest()
        if manifest is None:
            return False
        dataset_dir = Path(active.get("dataset_dir") or "")
        return bool(
            manifest.get("dataset_dir") == str(dataset_dir)
            and manifest.get("version") == active.get("version")
            and manifest.get("dataset_signature") == _dataset_signature(dataset_dir)
        )


__all__ = [
    "ACTIVE_MANIFEST_FILE",
    "HISTORY_FILE",
    "KnowledgePublicationManager",
    "PUBLICATION_FILE",
    "PublicationError",
    "RELEASE_MANIFEST_FILE",
    "dataset_fingerprint",
]
