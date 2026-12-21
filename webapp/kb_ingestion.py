#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Incremental document-ingestion registry and staging area.

The canonical corpus is immutable from the web application's perspective:

* a PDF's SHA-256 is its content identity;
* ``doc_id`` is allocated once and never reused or reordered;
* re-uploading identical bytes is a no-op;
* a changed file published as a new revision receives a new ``doc_id`` while
  recording which active document it supersedes;
* deletion is a status transition, not immediate physical removal.

The staging service only reserves an ID and stores the file.  It deliberately
does not run MinerU/LLM stages or mutate the canonical dataset; those operations
belong to the background ingestion worker that consumes ``status=staged`` rows.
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
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional


SCHEMA_VERSION = 1
REGISTRY_FILE = "document_registry.json"
VALID_STATUSES = {
    "active",
    "staged",
    "processing",
    "review_required",
    "prepared",
    "failed",
    "superseded",
    "deleted",
}
TERMINAL_INACTIVE = {"superseded", "deleted"}
DELETABLE_STATUSES = {"active", "staged", "prepared", "failed"}
PENDING_STATUSES = {"staged", "processing", "review_required", "prepared", "failed"}
DEFAULT_LEASE_SECONDS = max(30, int(os.getenv("WEB_KB_IMPORT_LEASE_SECONDS", "1800")))


class IngestionError(RuntimeError):
    """Base class for a user-facing ingestion failure."""


class InvalidUpload(IngestionError):
    pass


class InvalidTransition(IngestionError):
    pass


class RevisionConfirmationRequired(IngestionError):
    def __init__(self, candidates: List[Dict[str, Any]]):
        super().__init__("检测到同名但内容不同的文献，需要确认版本关系")
        self.candidates = candidates


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _epoch_text(value: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(value)))


def _text_epoch(value: Any) -> float:
    try:
        return time.mktime(time.strptime(str(value or ""), "%Y-%m-%d %H:%M:%S"))
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def _safe_filename(value: str) -> str:
    name = Path(str(value or "").replace("\\", "/")).name.strip()
    name = re.sub(r"[\x00-\x1f\x7f]", "", name)
    if not name:
        raise InvalidUpload("文件名不能为空")
    if len(name) > 220:
        stem, suffix = os.path.splitext(name)
        name = stem[: 220 - len(suffix)] + suffix
    if Path(name).suffix.lower() != ".pdf":
        raise InvalidUpload("当前只接受 PDF 文件")
    return name


def _source_stem(value: str) -> str:
    stem = Path(str(value or "")).stem
    stem = re.sub(r"_1$", "", stem)
    return re.sub(r"[\s_\-—–]+", "", stem).casefold()


class DocumentIngestionRegistry:
    """Atomic, process-local registry backed by one JSON file."""

    def __init__(
        self,
        dataset_dir: Path | str,
        *,
        import_dir: Path | str | None = None,
        manifest_path: Path | str | None = None,
        max_upload_bytes: int | None = None,
        lease_seconds: int | None = None,
    ):
        self.dataset_dir = Path(dataset_dir).expanduser().resolve()
        default_import_dir = self.dataset_dir.parent / "05_ingest"
        self.import_dir = Path(import_dir).expanduser().resolve() if import_dir else default_import_dir
        self.inbox_dir = self.import_dir / "inbox"
        self.registry_path = self.import_dir / REGISTRY_FILE
        self.lock_path = self.import_dir / ".registry.lock"
        self.manifest_path = (
            Path(manifest_path).expanduser().resolve()
            if manifest_path
            else self.dataset_dir.parent / "00_manifest" / "pdf_manifest.jsonl"
        )
        self.max_upload_bytes = int(
            max_upload_bytes
            if max_upload_bytes is not None
            else os.getenv("WEB_KB_IMPORT_MAX_BYTES", str(100 * 1024 * 1024))
        )
        self.lease_seconds = max(
            1 if lease_seconds is not None else 30,
            int(
                lease_seconds
                if lease_seconds is not None
                else os.getenv("WEB_KB_IMPORT_LEASE_SECONDS", str(DEFAULT_LEASE_SECONDS))
            ),
        )
        self._lock = threading.RLock()

    @contextlib.contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        self.import_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self.lock_path.open("a+", encoding="utf-8") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _read_manifest(self) -> List[Dict[str, Any]]:
        path = self.manifest_path
        if not path.is_file():
            documents_path = self.dataset_dir / "01_documents.json"
            if not documents_path.is_file():
                return []
            rows = json.loads(documents_path.read_text(encoding="utf-8"))
            return rows if isinstance(rows, list) else []
        rows: List[Dict[str, Any]] = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
        return rows

    def _bootstrap_documents(self) -> List[Dict[str, Any]]:
        documents: List[Dict[str, Any]] = []
        for row in self._read_manifest():
            try:
                doc_id = int(row.get("doc_id"))
            except (TypeError, ValueError):
                continue
            sha = str(row.get("sha256") or "").strip().lower()
            file_name = str(row.get("pdf_name") or row.get("source_name") or "").strip()
            documents.append(
                {
                    "doc_id": doc_id,
                    "sha256": sha,
                    "file_name": file_name,
                    "size": int(row.get("size") or 0),
                    "status": "active",
                    "revision_of": None,
                    "superseded_by": None,
                    "created_at": None,
                    "updated_at": None,
                    "staged_path": row.get("staged_pdf"),
                    "source_path": row.get("source_pdf"),
                }
            )
        return documents

    def _load(self) -> Dict[str, Any]:
        documents = self._bootstrap_documents()
        by_id = {int(row["doc_id"]): row for row in documents}
        if self.registry_path.is_file():
            try:
                payload = json.loads(self.registry_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = {}
            stored = payload.get("documents") if isinstance(payload, dict) else None
            if isinstance(stored, list):
                for raw in stored:
                    if not isinstance(raw, dict):
                        continue
                    try:
                        doc_id = int(raw.get("doc_id"))
                    except (TypeError, ValueError):
                        continue
                    row = dict(raw)
                    row["doc_id"] = doc_id
                    row["status"] = str(row.get("status") or "active")
                    if row["status"] not in VALID_STATUSES:
                        row["status"] = "failed"
                    by_id[doc_id] = row
        ordered = sorted(by_id.values(), key=lambda row: int(row["doc_id"]))
        max_doc_id = max((int(row["doc_id"]) for row in ordered), default=0)
        stored_next = 1
        if self.registry_path.is_file():
            try:
                raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
                stored_next = int(raw.get("next_doc_id") or 1)
            except (OSError, ValueError, json.JSONDecodeError):
                stored_next = 1
        return {
            "schema_version": SCHEMA_VERSION,
            "next_doc_id": max(max_doc_id + 1, stored_next),
            "documents": ordered,
        }

    @staticmethod
    def _index_by_sha(documents: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        index: Dict[str, Dict[str, Any]] = {}
        for row in documents:
            sha = str(row.get("sha256") or "").strip().lower()
            if sha and sha not in index:
                index[sha] = row
        return index

    @staticmethod
    def _public_document(row: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "doc_id": int(row["doc_id"]),
            "file_name": str(row.get("file_name") or ""),
            "size": int(row.get("size") or 0),
            "sha256": str(row.get("sha256") or ""),
            "status": str(row.get("status") or ""),
            "revision_of": row.get("revision_of"),
            "superseded_by": row.get("superseded_by"),
            "created_at": row.get("created_at"),
            "updated_at": row.get("updated_at"),
            "attempts": int(row.get("attempts") or 0),
            "last_error": row.get("last_error"),
            "worker_id": row.get("worker_id"),
            "lease_acquired_at": row.get("lease_acquired_at"),
            "lease_expires_at": row.get("lease_expires_at"),
            "lease_expires_at_epoch": row.get("lease_expires_at_epoch"),
            "heartbeat_at": row.get("heartbeat_at"),
            "heartbeat_at_epoch": row.get("heartbeat_at_epoch"),
            "lease_recoveries": int(row.get("lease_recoveries") or 0),
            "lease_expired": bool(
                str(row.get("status") or "") == "processing"
                and row.get("lease_expires_at_epoch") is not None
                and _as_float(row.get("lease_expires_at_epoch")) <= time.time()
            ),
            "staged_path": row.get("staged_path"),
            "source_path": row.get("source_path"),
            "processing_started_at": row.get("processing_started_at"),
            "processing_finished_at": row.get("processing_finished_at"),
            "review_candidate_count": int(row.get("review_candidate_count") or 0),
            "review_kind": row.get("review_kind"),
            "review_started_at": row.get("review_started_at"),
            "review_completed_at": row.get("review_completed_at"),
            "prepared_at": row.get("prepared_at"),
            "artifacts_dir": row.get("artifacts_dir"),
            "release_id": row.get("release_id"),
            "published_at": row.get("published_at"),
            "deleted_at": row.get("deleted_at"),
            "delete_reason": row.get("delete_reason"),
        }

    @staticmethod
    def _find_document(registry: Dict[str, Any], doc_id: int) -> Dict[str, Any]:
        for row in registry["documents"]:
            if int(row["doc_id"]) == int(doc_id):
                return row
        raise InvalidUpload(f"未找到 doc_id={doc_id}")

    def _save(self, registry: Dict[str, Any], now: str) -> None:
        registry["documents"].sort(key=lambda row: int(row["doc_id"]))
        registry["updated_at"] = now
        _atomic_write_json(self.registry_path, registry)

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            payload = self._load()
        documents = payload["documents"]
        counts: Dict[str, int] = {}
        for row in documents:
            status = str(row.get("status") or "unknown")
            counts[status] = counts.get(status, 0) + 1
        now_epoch = time.time()
        return {
            "ok": True,
            "schema_version": payload["schema_version"],
            "next_doc_id": payload["next_doc_id"],
            "registry_initialized": self.registry_path.is_file(),
            "documents": len(documents),
            "status_counts": counts,
            "processing": counts.get("processing", 0),
            "expired_processing": sum(
                1 for row in documents if self._lease_expired(row, now_epoch)
            ),
            "lease_seconds": self.lease_seconds,
            "max_upload_bytes": self.max_upload_bytes,
        }

    def preflight(self, file_name: str, sha256: str, size: int) -> Dict[str, Any]:
        safe_name = _safe_filename(file_name)
        digest = str(sha256 or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise InvalidUpload("SHA-256 格式不正确")
        with self._lock:
            payload = self._load()
        by_sha = self._index_by_sha(payload["documents"])
        existing = by_sha.get(digest)
        if existing is not None:
            return {
                "decision": "duplicate",
                "requires_confirmation": False,
                "sha256": digest,
                "file_name": safe_name,
                "size": int(size),
                "existing": self._public_document(existing),
                "revision_candidates": [],
                "proposed_doc_id": None,
            }

        stem_key = _source_stem(safe_name)
        candidates = [
            self._public_document(row)
            for row in payload["documents"]
            if _source_stem(str(row.get("file_name") or "")) == stem_key
            and str(row.get("status") or "") not in TERMINAL_INACTIVE
            and str(row.get("sha256") or "").lower() != digest
        ]
        candidates.sort(key=lambda row: int(row["doc_id"]), reverse=True)
        return {
            "decision": "revision_candidate" if candidates else "new",
            "requires_confirmation": bool(candidates),
            "sha256": digest,
            "file_name": safe_name,
            "size": int(size),
            "existing": None,
            "revision_candidates": candidates,
            "proposed_doc_id": int(payload["next_doc_id"]),
        }

    def stage_upload(
        self,
        file_name: str,
        payload: bytes,
        *,
        revision_of: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not payload:
            raise InvalidUpload("上传文件为空")
        if len(payload) > self.max_upload_bytes:
            raise InvalidUpload(
                f"文件超过大小限制：{len(payload)} > {self.max_upload_bytes} bytes"
            )
        if not payload.startswith(b"%PDF-"):
            raise InvalidUpload("文件头不是 PDF")
        safe_name = _safe_filename(file_name)
        digest = sha256_bytes(payload)
        with self._exclusive_lock():
            registry = self._load()
            by_sha = self._index_by_sha(registry["documents"])
            existing = by_sha.get(digest)
            if existing is not None:
                return {
                    "decision": "duplicate",
                    "staged": False,
                    "document": self._public_document(existing),
                    "sha256": digest,
                }

            stem_key = _source_stem(safe_name)
            candidates = [
                row
                for row in registry["documents"]
                if _source_stem(str(row.get("file_name") or "")) == stem_key
                and str(row.get("status") or "") not in TERMINAL_INACTIVE
            ]
            candidates.sort(key=lambda row: int(row["doc_id"]), reverse=True)
            if candidates and revision_of is None:
                raise RevisionConfirmationRequired(
                    [self._public_document(row) for row in candidates]
                )
            if revision_of is not None and not any(
                int(row["doc_id"]) == int(revision_of) for row in candidates
            ):
                raise InvalidUpload("指定的旧版本与当前同名文献不匹配")

            doc_id = int(registry["next_doc_id"])
            self.inbox_dir.mkdir(parents=True, exist_ok=True)
            target = self.inbox_dir / f"{digest}.pdf"
            if not target.is_file():
                tmp = target.with_suffix(".pdf.tmp")
                tmp.write_bytes(payload)
                tmp.replace(target)
            now = _now()
            document = {
                "doc_id": doc_id,
                "sha256": digest,
                "file_name": safe_name,
                "size": len(payload),
                "status": "staged",
                "revision_of": int(revision_of) if revision_of is not None else None,
                "superseded_by": None,
                "created_at": now,
                "updated_at": now,
                "attempts": 0,
                "last_error": None,
                "release_id": None,
                "published_at": None,
                "deleted_at": None,
                "delete_reason": None,
                "staged_path": str(target),
                "source_path": None,
            }
            registry["documents"].append(document)
            registry["documents"].sort(key=lambda row: int(row["doc_id"]))
            registry["next_doc_id"] = doc_id + 1
            registry["updated_at"] = now
            _atomic_write_json(self.registry_path, registry)
            return {
                "decision": "new_revision" if revision_of is not None else "new",
                "staged": True,
                "document": self._public_document(document),
                "sha256": digest,
                "next_doc_id": registry["next_doc_id"],
            }

    def list_jobs(
        self,
        *,
        status: Optional[str] = None,
        limit: int = 50,
        order: str = "asc",
    ) -> Dict[str, Any]:
        normalized = str(status or "").strip().lower()
        if normalized and normalized not in VALID_STATUSES:
            raise InvalidUpload(f"未知导入状态：{normalized}")
        normalized_order = str(order or "asc").strip().lower()
        if normalized_order not in {"asc", "desc"}:
            raise InvalidUpload(f"未知任务排序：{normalized_order}")
        with self._lock:
            registry = self._load()
        rows = [
            row
            for row in registry["documents"]
            if not normalized or str(row.get("status") or "") == normalized
        ]
        rows.sort(
            key=lambda row: int(row["doc_id"]),
            reverse=normalized_order == "desc",
        )
        return {
            "ok": True,
            "status": normalized or "all",
            "order": normalized_order,
            "total": len(rows),
            "items": [self._public_document(row) for row in rows[: max(1, min(limit, 200))]],
        }

    def snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            registry = self._load()
        return [self._public_document(row) for row in registry["documents"]]

    def get_job(self, doc_id: int) -> Dict[str, Any]:
        with self._lock:
            registry = self._load()
        document = self._find_document(registry, doc_id)
        return {"ok": True, "document": self._public_document(document)}

    def staged_jobs(self, *, limit: int = 50) -> Dict[str, Any]:
        return self.list_jobs(status="staged", limit=limit)

    def _lease_expired(self, document: Dict[str, Any], now_epoch: float) -> bool:
        if document.get("status") != "processing":
            return False
        expires = _as_float(document.get("lease_expires_at_epoch"))
        if expires <= 0:
            started = _text_epoch(
                document.get("processing_started_at")
                or document.get("updated_at")
                or document.get("created_at")
            )
            expires = started + self.lease_seconds if started > 0 else 0.0
        return expires > 0 and expires <= now_epoch

    @staticmethod
    def _clear_lease(document: Dict[str, Any]) -> None:
        document.update(
            {
                "worker_id": None,
                "lease_token": None,
                "lease_acquired_at": None,
                "lease_expires_at": None,
                "lease_expires_at_epoch": None,
                "heartbeat_at": None,
                "heartbeat_at_epoch": None,
            }
        )

    def _recover_expired_locked(
        self,
        registry: Dict[str, Any],
        now_epoch: float,
        *,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        recovered: List[Dict[str, Any]] = []
        now = _epoch_text(now_epoch)
        for document in registry["documents"]:
            if limit is not None and len(recovered) >= limit:
                break
            if not self._lease_expired(document, now_epoch):
                continue
            previous_worker = str(document.get("worker_id") or "unknown")
            document.update(
                {
                    "status": "staged",
                    "processing_finished_at": now,
                    "last_error": f"工作进程租约超时，任务已重新排队；原 worker={previous_worker}"[:4000],
                    "lease_recoveries": int(document.get("lease_recoveries") or 0) + 1,
                    "recovered_at": now,
                    "updated_at": now,
                }
            )
            self._clear_lease(document)
            recovered.append(self._public_document(document))
        return recovered

    @staticmethod
    def _assert_lease_owner(
        document: Dict[str, Any],
        *,
        worker_id: Optional[str],
        lease_token: Optional[str],
    ) -> None:
        stored_token = str(document.get("lease_token") or "")
        if stored_token:
            if not worker_id or not lease_token:
                raise InvalidTransition(
                    f"doc_id={document.get('doc_id')} 正在由其他 worker 构建，必须提供租约令牌"
                )
        elif lease_token:
            raise InvalidTransition(f"doc_id={document.get('doc_id')} 当前没有有效租约")
        if worker_id and str(document.get("worker_id") or "") != str(worker_id):
            raise InvalidTransition(
                f"doc_id={document.get('doc_id')} 的租约属于 {document.get('worker_id') or '未知 worker'}"
            )
        if lease_token and stored_token != str(lease_token):
            raise InvalidTransition(f"doc_id={document.get('doc_id')} 的租约令牌不匹配")

    def recover_expired_jobs(self, *, limit: int = 200) -> Dict[str, Any]:
        """Requeue processing jobs whose worker lease has expired."""
        with self._exclusive_lock():
            registry = self._load()
            now_epoch = time.time()
            recovered = self._recover_expired_locked(
                registry,
                now_epoch,
                limit=max(1, min(int(limit), 1000)),
            )
            if recovered:
                self._save(registry, _epoch_text(now_epoch))
            return {
                "ok": True,
                "recovered_count": len(recovered),
                "items": recovered,
            }

    def heartbeat(
        self,
        doc_id: int,
        *,
        worker_id: str,
        lease_token: str,
    ) -> Dict[str, Any]:
        """Renew a processing lease owned by the supplied worker."""
        worker = str(worker_id or "").strip()
        token = str(lease_token or "").strip()
        if not worker or not token:
            raise InvalidUpload("worker_id 和 lease_token 不能为空")
        with self._exclusive_lock():
            registry = self._load()
            now_epoch = time.time()
            self._recover_expired_locked(registry, now_epoch)
            document = self._find_document(registry, doc_id)
            if document.get("status") != "processing":
                self._save(registry, _epoch_text(now_epoch))
                raise InvalidTransition(
                    f"doc_id={doc_id} 当前为 {document.get('status')}，不能续租"
                )
            self._assert_lease_owner(document, worker_id=worker, lease_token=token)
            expires = now_epoch + self.lease_seconds
            now = _epoch_text(now_epoch)
            document.update(
                {
                    "heartbeat_at": now,
                    "heartbeat_at_epoch": now_epoch,
                    "lease_expires_at": _epoch_text(expires),
                    "lease_expires_at_epoch": expires,
                    "updated_at": now,
                }
            )
            self._save(registry, now)
            return {
                "ok": True,
                "document": self._public_document(document),
                "lease_expires_at": document["lease_expires_at"],
            }

    def claim_next_job(self, *, worker_id: str) -> Dict[str, Any]:
        """Atomically recover expired leases and move the oldest staged job to processing."""
        worker = str(worker_id or "").strip()
        if not worker:
            raise InvalidUpload("worker_id 不能为空")
        with self._exclusive_lock():
            registry = self._load()
            now_epoch = time.time()
            recovered = self._recover_expired_locked(registry, now_epoch)
            rows = [row for row in registry["documents"] if row.get("status") == "staged"]
            rows.sort(key=lambda row: int(row["doc_id"]))
            if not rows:
                if recovered:
                    self._save(registry, _epoch_text(now_epoch))
                return {
                    "ok": True,
                    "claimed": None,
                    "lease_token": None,
                    "recovered_doc_ids": [int(row["doc_id"]) for row in recovered],
                }
            document = rows[0]
            token = uuid.uuid4().hex
            expires = now_epoch + self.lease_seconds
            now = _epoch_text(now_epoch)
            document.update(
                {
                    "status": "processing",
                    "worker_id": worker,
                    "lease_token": token,
                    "lease_acquired_at": now,
                    "lease_expires_at": _epoch_text(expires),
                    "lease_expires_at_epoch": expires,
                    "heartbeat_at": now,
                    "heartbeat_at_epoch": now_epoch,
                    "processing_started_at": now,
                    "processing_finished_at": None,
                    "attempts": int(document.get("attempts") or 0) + 1,
                    "last_error": None,
                    "updated_at": now,
                }
            )
            self._save(registry, now)
            return {
                "ok": True,
                "claimed": self._public_document(document),
                "lease_token": token,
                "lease_expires_at": document["lease_expires_at"],
                "recovered_doc_ids": [int(row["doc_id"]) for row in recovered],
            }

    def mark_failed(
        self,
        doc_id: int,
        error: str,
        *,
        worker_id: Optional[str] = None,
        lease_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._exclusive_lock():
            registry = self._load()
            recovered = self._recover_expired_locked(registry, time.time())
            document = self._find_document(registry, doc_id)
            if document.get("status") not in {"processing", "prepared"}:
                if recovered:
                    self._save(registry, _now())
                raise InvalidTransition(
                    f"doc_id={doc_id} 当前为 {document.get('status')}，只有 processing/prepared 可以标记失败"
                )
            if document.get("status") == "processing":
                self._assert_lease_owner(
                    document,
                    worker_id=worker_id,
                    lease_token=lease_token,
                )
            now = _now()
            document.update(
                {
                    "status": "failed",
                    "last_error": str(error or "未知错误")[:4000],
                    "processing_finished_at": now,
                    "updated_at": now,
                }
            )
            self._clear_lease(document)
            self._save(registry, now)
            return {"ok": True, "document": self._public_document(document)}

    def mark_prepared(
        self,
        doc_id: int,
        *,
        release_id: str,
        artifacts_dir: str,
        worker_id: Optional[str] = None,
        lease_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        release = str(release_id or "").strip()
        artifacts = str(artifacts_dir or "").strip()
        if not release or not artifacts:
            raise InvalidUpload("release_id 和 artifacts_dir 不能为空")
        with self._exclusive_lock():
            registry = self._load()
            recovered = self._recover_expired_locked(registry, time.time())
            document = self._find_document(registry, doc_id)
            if document.get("status") != "processing":
                if recovered:
                    self._save(registry, _now())
                raise InvalidTransition(
                    f"doc_id={doc_id} 当前为 {document.get('status')}，只有 processing 可以标记 prepared"
                )
            self._assert_lease_owner(
                document,
                worker_id=worker_id,
                lease_token=lease_token,
            )
            now = _now()
            document.update(
                {
                    "status": "prepared",
                    "release_id": release,
                    "artifacts_dir": artifacts,
                    "prepared_at": now,
                    "processing_finished_at": now,
                    "last_error": None,
                    "updated_at": now,
                }
            )
            self._clear_lease(document)
            self._save(registry, now)
            return {"ok": True, "document": self._public_document(document)}

    def mark_review_required(
        self,
        doc_id: int,
        *,
        release_id: str,
        artifacts_dir: str,
        candidate_count: int,
        review_kind: str = "facts",
        worker_id: Optional[str] = None,
        lease_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        release = str(release_id or "").strip()
        artifacts = str(artifacts_dir or "").strip()
        if not release or not artifacts:
            raise InvalidUpload("release_id 和 artifacts_dir 不能为空")
        with self._exclusive_lock():
            registry = self._load()
            recovered = self._recover_expired_locked(registry, time.time())
            document = self._find_document(registry, doc_id)
            if document.get("status") != "processing":
                if recovered:
                    self._save(registry, _now())
                raise InvalidTransition(
                    f"doc_id={doc_id} 当前为 {document.get('status')}，只有 processing 可以进入事实审核"
                )
            self._assert_lease_owner(
                document,
                worker_id=worker_id,
                lease_token=lease_token,
            )
            now = _now()
            document.update(
                {
                    "status": "review_required",
                    "release_id": release,
                    "artifacts_dir": artifacts,
                    "review_candidate_count": max(0, int(candidate_count)),
                    "review_kind": str(review_kind or "facts"),
                    "review_started_at": now,
                    "review_completed_at": None,
                    "prepared_at": None,
                    "processing_finished_at": now,
                    "last_error": None,
                    "updated_at": now,
                }
            )
            self._clear_lease(document)
            self._save(registry, now)
            return {"ok": True, "document": self._public_document(document)}

    def mark_review_applied(
        self,
        doc_id: int,
        *,
        release_id: str,
    ) -> Dict[str, Any]:
        release = str(release_id or "").strip()
        if not release:
            raise InvalidUpload("release_id 不能为空")
        with self._exclusive_lock():
            registry = self._load()
            document = self._find_document(registry, doc_id)
            if document.get("status") != "review_required":
                raise InvalidTransition(
                    f"doc_id={doc_id} 当前为 {document.get('status')}，只有 review_required 可以完成事实审核"
                )
            if document.get("release_id") not in {None, release}:
                raise InvalidTransition(
                    f"doc_id={doc_id} 正在构建 {document.get('release_id')}，不能用 {release} 完成审核"
                )
            now = _now()
            document.update(
                {
                    "status": "prepared",
                    "release_id": release,
                    "review_completed_at": now,
                    "review_kind": None,
                    "prepared_at": now,
                    "last_error": None,
                    "updated_at": now,
                }
            )
            self._save(registry, now)
            return {"ok": True, "document": self._public_document(document)}

    def update_review_stage(
        self,
        doc_id: int,
        *,
        release_id: str,
        review_kind: str,
        candidate_count: int,
    ) -> Dict[str, Any]:
        release = str(release_id or "").strip()
        kind = str(review_kind or "").strip()
        if not release:
            raise InvalidUpload("release_id 不能为空")
        if kind not in {"normalization", "facts"}:
            raise InvalidUpload(f"未知审核阶段：{kind or 'empty'}")
        with self._exclusive_lock():
            registry = self._load()
            document = self._find_document(registry, doc_id)
            if document.get("status") != "review_required":
                raise InvalidTransition(
                    f"doc_id={doc_id} 当前为 {document.get('status')}，只有 review_required 可以切换审核阶段"
                )
            if document.get("release_id") not in {None, release}:
                raise InvalidTransition(
                    f"doc_id={doc_id} 正在构建 {document.get('release_id')}，不能切换到 {release}"
                )
            now = _now()
            document.update(
                {
                    "release_id": release,
                    "review_kind": kind,
                    "review_candidate_count": max(0, int(candidate_count)),
                    "review_started_at": now,
                    "review_completed_at": None,
                    "updated_at": now,
                }
            )
            self._save(registry, now)
            return {"ok": True, "document": self._public_document(document)}

    def retry(self, doc_id: int) -> Dict[str, Any]:
        with self._exclusive_lock():
            registry = self._load()
            document = self._find_document(registry, doc_id)
            if document.get("status") != "failed":
                raise InvalidTransition(
                    f"doc_id={doc_id} 当前为 {document.get('status')}，只有 failed 可以重试"
                )
            now = _now()
            document.update(
                {
                    "status": "staged",
                    "processing_started_at": None,
                    "processing_finished_at": None,
                    "prepared_at": None,
                    "artifacts_dir": None,
                    "release_id": None,
                    "last_error": None,
                    "updated_at": now,
                }
            )
            self._clear_lease(document)
            self._save(registry, now)
            return {"ok": True, "document": self._public_document(document)}

    def publish(self, doc_id: int, *, release_id: str) -> Dict[str, Any]:
        """Publish a processed document and atomically retire older revisions."""
        release = str(release_id or "").strip()
        if not release:
            raise InvalidUpload("release_id 不能为空")
        with self._exclusive_lock():
            registry = self._load()
            document = self._find_document(registry, doc_id)
            if document.get("status") not in {"processing", "prepared"}:
                raise InvalidTransition(
                    f"doc_id={doc_id} 当前为 {document.get('status')}，只有 processing/prepared 可以发布"
                )
            if document.get("status") == "prepared" and document.get("release_id") not in {None, release}:
                raise InvalidTransition(
                    f"doc_id={doc_id} 准备的是 {document.get('release_id')}，不能用 {release} 发布"
                )

            stem_key = _source_stem(str(document.get("file_name") or ""))
            by_id = {int(row["doc_id"]): row for row in registry["documents"]}
            ancestors: List[Dict[str, Any]] = []
            current = document
            seen = {int(document["doc_id"])}
            while current.get("revision_of") is not None:
                parent = by_id.get(int(current["revision_of"]))
                if parent is None or int(parent["doc_id"]) in seen:
                    break
                ancestors.append(parent)
                seen.add(int(parent["doc_id"]))
                current = parent

            blocking = [
                row
                for row in registry["documents"]
                if _source_stem(str(row.get("file_name") or "")) == stem_key
                and int(row["doc_id"]) < int(document["doc_id"])
                and row.get("status") == "processing"
            ]
            if blocking:
                ids = ", ".join(f"#{int(row['doc_id'])}" for row in blocking)
                raise InvalidTransition(f"同名旧版本仍在处理中，不能发布：{ids}")

            newer_active = [
                row
                for row in registry["documents"]
                if _source_stem(str(row.get("file_name") or "")) == stem_key
                and int(row["doc_id"]) > int(document["doc_id"])
                and row.get("status") in {"active", "processing"}
            ]
            if newer_active:
                ids = ", ".join(f"#{int(row['doc_id'])}" for row in newer_active)
                raise InvalidTransition(
                    f"同名更新版本已在线或正在处理，不能发布旧编号：{ids}；请将其作为新修订重新导入"
                )

            now = _now()
            document.update(
                {
                    "status": "active",
                    "release_id": release,
                    "published_at": now,
                    "processing_finished_at": now,
                    "prepared_at": document.get("prepared_at") or now,
                    "last_error": None,
                    "updated_at": now,
                }
            )
            self._clear_lease(document)

            # A revision supersedes its own ancestor chain.  Any older document
            # with the same normalized filename is also retired, which prevents
            # a failed/gapped revision chain from leaving two active copies.
            for row in registry["documents"]:
                if int(row["doc_id"]) == int(document["doc_id"]):
                    continue
                same_stem = _source_stem(str(row.get("file_name") or "")) == stem_key
                older_revision = same_stem and int(row["doc_id"]) < int(document["doc_id"])
                ancestor = any(int(row["doc_id"]) == int(item["doc_id"]) for item in ancestors)
                if row.get("status") in {"active", "staged", "failed"} and (ancestor or older_revision):
                    row.update(
                        {
                            "status": "superseded",
                            "superseded_by": int(document["doc_id"]),
                            "updated_at": now,
                        }
                    )

            self._save(registry, now)
            return {"ok": True, "document": self._public_document(document)}

    def sync_active_release(
        self,
        *,
        release_id: Optional[str],
        target_doc_ids: Iterable[int],
        activated_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Align registry statuses with the dataset selected by the active pointer."""
        target = {int(value) for value in target_doc_ids}
        if not target:
            raise InvalidUpload("活动发布的目标文献集合不能为空")
        release = str(release_id or "").strip() or None
        with self._exclusive_lock():
            registry = self._load()
            by_id = {int(row["doc_id"]): row for row in registry["documents"]}
            missing = sorted(target - set(by_id))
            if missing:
                raise InvalidTransition(f"活动发布包含未登记文献：{missing[:20]}")
            processing = [
                doc_id
                for doc_id in target
                if by_id[doc_id].get("status") == "processing"
            ]
            if processing:
                raise InvalidTransition(
                    f"目标文献仍在构建中，不能切换活动版本：{sorted(processing)[:20]}"
                )
            now = str(activated_at or _now())
            activated = 0
            superseded = 0
            for doc_id, document in by_id.items():
                if doc_id in target:
                    document.update(
                        {
                            "status": "active",
                            "release_id": release,
                            "published_at": document.get("published_at") or now,
                            "superseded_by": None,
                            "deleted_at": None,
                            "delete_reason": None,
                            "last_error": None,
                            "updated_at": now,
                        }
                    )
                    self._clear_lease(document)
                    activated += 1
                elif document.get("status") == "active":
                    document.update(
                        {
                            "status": "superseded",
                            "superseded_by": None,
                            "updated_at": now,
                        }
                    )
                    superseded += 1
            self._save(registry, now)
            return {
                "ok": True,
                "release_id": release,
                "activated": activated,
                "superseded": superseded,
                "activated_at": now,
            }

    def soft_delete(self, doc_id: int, *, reason: str = "") -> Dict[str, Any]:
        """Mark a document deleted without removing its source or history.

        For an ``active`` document the caller must switch the online release
        before invoking this method; the registry intentionally does not delete
        vectors or graph nodes itself.
        """
        with self._exclusive_lock():
            registry = self._load()
            document = self._find_document(registry, doc_id)
            if document.get("status") not in DELETABLE_STATUSES:
                raise InvalidTransition(
                    f"doc_id={doc_id} 当前为 {document.get('status')}，不能删除"
                )
            now = _now()
            document.update(
                {
                    "status": "deleted",
                    "deleted_at": now,
                    "delete_reason": str(reason or "")[:1000],
                    "updated_at": now,
                }
            )
            self._save(registry, now)
            return {"ok": True, "document": self._public_document(document)}

    def restore(self, doc_id: int) -> Dict[str, Any]:
        """Requeue a soft-deleted document, preserving its original doc_id."""
        with self._exclusive_lock():
            registry = self._load()
            document = self._find_document(registry, doc_id)
            if document.get("status") != "deleted":
                raise InvalidTransition(
                    f"doc_id={doc_id} 当前为 {document.get('status')}，只有 deleted 可以恢复"
                )
            now = _now()
            document.update(
                {
                    "status": "staged",
                    "processing_started_at": None,
                    "processing_finished_at": None,
                    "prepared_at": None,
                    "artifacts_dir": None,
                    "release_id": None,
                    "published_at": None,
                    "superseded_by": None,
                    "deleted_at": None,
                    "delete_reason": None,
                    "last_error": None,
                    "updated_at": now,
                }
            )
            self._clear_lease(document)
            self._save(registry, now)
            return {"ok": True, "document": self._public_document(document)}


__all__ = [
    "DocumentIngestionRegistry",
    "IngestionError",
    "InvalidUpload",
    "InvalidTransition",
    "RevisionConfirmationRequired",
]
