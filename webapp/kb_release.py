#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Isolated release workspaces for incremental knowledge-base imports."""
from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set

from kg_clean.io_utils import jsonl_exists, read_json, read_jsonl, write_json, write_jsonl
from kg_clean.output_paths import (
    CHUNKS,
    DOCUMENTS,
    EVIDENCE,
    FACTS,
    KEYPOINTS,
    STRUCTURE,
    TITLE_LEVELS,
    TRIPLE_MENTIONS,
)
from webapp.kb_ingestion import _source_stem


RELEASE_FILE = "release.json"
MANIFEST_FILE = "00_manifest/pdf_manifest.jsonl"
DATASET_DIRNAME = "03_dataset"

# A release only needs canonical artifacts and the normalization working sets.
# Build logs, caches, debug dumps, quarantined copies and compatibility mirrors
# are either rebuilt deterministically or irrelevant to publication.
RELEASE_COPY_EXCLUDED_NAMES = {
    "_logs",
    "_debug",
    "_checkpoints",
    "_compat",
}
RELEASE_COPY_EXCLUDED_PREFIXES = ("_quarantine",)


class ReleaseError(RuntimeError):
    pass


def new_release_id(prefix: str = "release") -> str:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}"


def safe_release_id(value: str) -> str:
    release_id = str(value or "").strip()
    if not release_id:
        raise ReleaseError("release_id 不能为空")
    if any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in release_id):
        raise ReleaseError("release_id 只能包含字母、数字、下划线和短横线")
    return release_id


def release_dir(release_root: Path | str, release_id: str) -> Path:
    return Path(release_root).expanduser().resolve() / safe_release_id(release_id)


def read_release(path: Path | str) -> Dict[str, Any]:
    release_path = Path(path).expanduser().resolve()
    meta_path = release_path / RELEASE_FILE if release_path.is_dir() else release_path
    payload = read_json(meta_path, default={})
    if not isinstance(payload, dict):
        raise ReleaseError(f"发布元数据格式错误：{meta_path}")
    return payload


def update_release_meta(path: Path | str, **fields: Any) -> Dict[str, Any]:
    root = Path(path).expanduser().resolve()
    meta_path = root / RELEASE_FILE
    payload = read_json(meta_path, default={}) or {}
    if not isinstance(payload, dict):
        payload = {}
    payload.update(fields)
    write_json(meta_path, payload)
    return payload


def _original_documents(dataset_dir: Path) -> Dict[int, Dict[str, Any]]:
    path = dataset_dir / DOCUMENTS
    if not path.is_file():
        return {}
    rows = read_json(path, default=[])
    if not isinstance(rows, list):
        return {}
    return {
        int(row["doc_id"]): row
        for row in rows
        if isinstance(row, dict) and row.get("doc_id") is not None
    }


def _release_copy_ignore(_directory: str, names: List[str]) -> Set[str]:
    return {
        name
        for name in names
        if name in RELEASE_COPY_EXCLUDED_NAMES
        or any(name.startswith(prefix) for prefix in RELEASE_COPY_EXCLUDED_PREFIXES)
    }


def target_documents(
    registry_rows: Iterable[Dict[str, Any]],
    job_doc: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Return the documents that should exist in the new immutable release."""
    rows = [dict(row) for row in registry_rows]
    job_id = int(job_doc["doc_id"])
    job_stem = _source_stem(str(job_doc.get("file_name") or ""))
    active = {
        int(row["doc_id"]): row
        for row in rows
        if row.get("status") == "active" and int(row["doc_id"]) != job_id
    }
    newer_conflicts = [
        row
        for row in rows
        if row.get("status") in {"active", "processing"}
        and _source_stem(str(row.get("file_name") or "")) == job_stem
        and int(row["doc_id"]) > job_id
    ]
    if newer_conflicts:
        ids = ", ".join(f"#{int(row['doc_id'])}" for row in newer_conflicts)
        raise ReleaseError(f"同名更新版本已在线或正在处理，不能构建旧编号：{ids}")

    processing_ancestors = [
        row
        for row in rows
        if row.get("status") == "processing"
        and _source_stem(str(row.get("file_name") or "")) == job_stem
        and int(row["doc_id"]) < job_id
    ]
    if processing_ancestors:
        ids = ", ".join(f"#{int(row['doc_id'])}" for row in processing_ancestors)
        raise ReleaseError(f"同名旧版本仍在处理中，不能构建新版本：{ids}")

    if job_doc.get("revision_of") is not None:
        current_id = int(job_doc["revision_of"])
        seen = set()
        while current_id in active and current_id not in seen:
            seen.add(current_id)
            parent = active[current_id]
            active.pop(current_id, None)
            if parent.get("revision_of") is None:
                break
            current_id = int(parent["revision_of"])

    for doc_id, row in list(active.items()):
        if _source_stem(str(row.get("file_name") or "")) == job_stem and doc_id < job_id:
            active.pop(doc_id, None)

    selected = list(active.values())
    selected.append(dict(job_doc))
    selected.sort(key=lambda row: int(row["doc_id"]))
    return selected


def build_layout_manifest(
    source_dataset: Path | str,
    target_rows: Iterable[Dict[str, Any]],
    job_doc: Dict[str, Any],
    job_layout_path: Path | str,
) -> List[Dict[str, Any]]:
    dataset = Path(source_dataset).expanduser().resolve()
    originals = _original_documents(dataset)
    job_id = int(job_doc["doc_id"])
    manifest: List[Dict[str, Any]] = []
    for row in target_rows:
        doc_id = int(row["doc_id"])
        if doc_id == job_id:
            manifest.append(
                {
                    "doc_id": doc_id,
                    "pdf_name": str(job_doc.get("file_name") or ""),
                    "source_name": str(job_doc.get("file_name") or ""),
                    "source_pdf": str(job_doc.get("source_path") or job_doc.get("staged_path") or ""),
                    "staged_pdf": str(job_doc.get("staged_path") or ""),
                    "sha256": str(job_doc.get("sha256") or ""),
                    "size": int(job_doc.get("size") or 0),
                    "layout_path": str(Path(job_layout_path).expanduser().resolve()),
                    "source_layout_path": str(Path(job_layout_path).expanduser().resolve()),
                }
            )
            continue

        original = originals.get(doc_id)
        if not original:
            raise ReleaseError(f"原知识库缺少 doc_id={doc_id} 的文档元数据")
        layout_path = Path(str(original.get("source_layout_path") or ""))
        if not layout_path.is_file():
            layout_path = dataset.parent / "02_layout" / f"doc_{doc_id:06d}" / "layout.json"
        if not layout_path.is_file():
            raise ReleaseError(f"doc_id={doc_id} 缺少 layout.json：{layout_path}")
        manifest.append(
            {
                "doc_id": doc_id,
                "pdf_name": str(original.get("source_name") or ""),
                "source_name": str(original.get("source_name") or ""),
                "source_pdf": str(original.get("source_pdf") or ""),
                "staged_pdf": str(original.get("source_pdf") or ""),
                "sha256": str(original.get("source_sha256") or ""),
                "size": 0,
                "layout_path": str(layout_path),
                "source_layout_path": str(layout_path),
            }
        )
    return manifest


def create_release_workspace(
    source_dataset: Path | str,
    release_root: Path | str,
    release_id: str,
    *,
    target_rows: Iterable[Dict[str, Any]],
    manifest_rows: Iterable[Dict[str, Any]],
    job_doc: Dict[str, Any],
) -> Path:
    source = Path(source_dataset).expanduser().resolve()
    if not (source / DOCUMENTS).is_file():
        raise ReleaseError(f"正式知识库缺少 {DOCUMENTS}：{source}")
    root = Path(release_root).expanduser().resolve()
    final_dir = release_dir(root, release_id)
    if final_dir.exists():
        raise ReleaseError(f"发布目录已存在：{final_dir}")

    temp_dir = root / f".{safe_release_id(release_id)}.tmp-{uuid.uuid4().hex[:8]}"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True)
    try:
        shutil.copytree(
            source,
            temp_dir / DATASET_DIRNAME,
            ignore=_release_copy_ignore,
        )
        manifest = list(manifest_rows)
        write_jsonl(temp_dir / MANIFEST_FILE, manifest)
        write_json(
            temp_dir / RELEASE_FILE,
            {
                "schema_version": 1,
                "release_id": safe_release_id(release_id),
                "state": "building",
                "source_dataset": str(source),
                "dataset_dir": str(final_dir / DATASET_DIRNAME),
                "job_doc_id": int(job_doc["doc_id"]),
                "target_doc_ids": [int(row["doc_id"]) for row in target_rows],
                "document_count": len(manifest),
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        )
        temp_dir.replace(final_dir)
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    return final_dir


def _validate_target_doc_ids(
    rows: Iterable[Dict[str, Any]],
    expected: set[int],
    label: str,
    errors: List[str],
) -> None:
    found = {
        int(row["doc_id"])
        for row in rows
        if row.get("doc_id") is not None
    }
    unexpected = sorted(found - expected)
    if unexpected:
        errors.append(f"{label} 含目标集之外的 doc_id：{unexpected[:20]}")


def validate_release(
    release_path: Path | str,
    *,
    expected_doc_ids: Iterable[int],
    through_step: int = 12,
) -> Dict[str, Any]:
    root = Path(release_path).expanduser().resolve()
    dataset = root / DATASET_DIRNAME
    expected = {int(value) for value in expected_doc_ids}
    errors: List[str] = []
    counts: Dict[str, int] = {}

    required = [DOCUMENTS, TITLE_LEVELS, STRUCTURE, CHUNKS, KEYPOINTS, EVIDENCE, TRIPLE_MENTIONS]
    if through_step >= 11:
        required.append(FACTS)
    for name in required:
        path = dataset / name
        if not path.exists() and not (path.suffix == ".jsonl" and jsonl_exists(path)):
            errors.append(f"缺少产物：{path}")
    if errors:
        return {"ok": False, "errors": errors, "counts": counts}

    documents = read_json(dataset / DOCUMENTS, default=[])
    if not isinstance(documents, list):
        errors.append("01_documents.json 不是列表")
        documents = []
    document_ids = {int(row["doc_id"]) for row in documents if isinstance(row, dict) and row.get("doc_id") is not None}
    counts["documents"] = len(documents)
    if document_ids != expected:
        errors.append(
            f"文档集合不一致：缺少 {sorted(expected - document_ids)[:20]}，多出 {sorted(document_ids - expected)[:20]}"
        )

    chunks = read_jsonl(dataset / CHUNKS)
    keypoints = read_jsonl(dataset / KEYPOINTS)
    evidence = read_jsonl(dataset / EVIDENCE)
    triples = read_jsonl(dataset / TRIPLE_MENTIONS)
    counts.update(
        {
            "chunks": len(chunks),
            "keypoints": len(keypoints),
            "evidence": len(evidence),
            "triples": len(triples),
        }
    )
    for rows, label in [
        (chunks, "chunks"),
        (keypoints, "keypoints"),
        (evidence, "evidence"),
        (triples, "triples"),
    ]:
        _validate_target_doc_ids(rows, expected, label, errors)

    chunk_uids = {str(row.get("chunk_uid")) for row in chunks if row.get("chunk_uid")}
    keypoint_uids = {str(row.get("keypoint_uid")) for row in keypoints if row.get("keypoint_uid")}
    evidence_uids = {str(row.get("evidence_uid")) for row in evidence if row.get("evidence_uid")}
    triple_uids = {str(row.get("triple_uid")) for row in triples if row.get("triple_uid")}

    for row in evidence:
        if row.get("chunk_uid") and str(row["chunk_uid"]) not in chunk_uids:
            errors.append(f"evidence {row.get('evidence_uid')} 引用了不存在的 chunk_uid")
            break
        if row.get("keypoint_uid") and str(row["keypoint_uid"]) not in keypoint_uids:
            errors.append(f"evidence {row.get('evidence_uid')} 引用了不存在的 keypoint_uid")
            break
    for row in triples:
        if row.get("evidence_uid") and str(row["evidence_uid"]) not in evidence_uids:
            errors.append(f"triple {row.get('triple_uid')} 引用了不存在的 evidence_uid")
            break

    if through_step >= 11:
        facts = read_jsonl(dataset / FACTS)
        counts["facts"] = len(facts)
        for row in facts:
            source_docs = {int(value) for value in (row.get("source_doc_ids") or []) if value is not None}
            if source_docs - expected:
                errors.append(f"fact {row.get('fact_id')} 含目标集之外的 source_doc_ids")
                break
            if any(str(uid) not in evidence_uids for uid in (row.get("source_evidence_uids") or [])):
                errors.append(f"fact {row.get('fact_id')} 引用了不存在的 evidence_uid")
                break
            if any(str(uid) not in chunk_uids for uid in (row.get("source_chunk_uids") or [])):
                errors.append(f"fact {row.get('fact_id')} 引用了不存在的 chunk_uid")
                break
            if any(str(uid) not in triple_uids for uid in (row.get("source_triple_uids") or [])):
                errors.append(f"fact {row.get('fact_id')} 引用了不存在的 triple_uid")
                break

    return {"ok": not errors, "errors": errors, "counts": counts}


def list_releases(release_root: Path | str) -> List[Dict[str, Any]]:
    root = Path(release_root).expanduser().resolve()
    if not root.is_dir():
        return []
    rows: List[Dict[str, Any]] = []
    for path in sorted(root.iterdir(), reverse=True):
        if not path.is_dir() or path.name.startswith("."):
            continue
        meta_path = path / RELEASE_FILE
        if not meta_path.is_file():
            continue
        try:
            row = read_json(meta_path, default={})
        except Exception:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


__all__ = [
    "DATASET_DIRNAME",
    "MANIFEST_FILE",
    "RELEASE_COPY_EXCLUDED_NAMES",
    "RELEASE_COPY_EXCLUDED_PREFIXES",
    "RELEASE_FILE",
    "ReleaseError",
    "build_layout_manifest",
    "create_release_workspace",
    "list_releases",
    "new_release_id",
    "read_release",
    "release_dir",
    "safe_release_id",
    "target_documents",
    "update_release_meta",
    "validate_release",
]
