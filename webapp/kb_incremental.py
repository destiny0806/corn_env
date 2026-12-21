#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Per-document reuse for incremental knowledge-base releases.

The worker builds only the newly imported document in a small staging dataset.
This module merges those fresh artifacts with the immutable artifacts of every
reused document from the active dataset.  Old chunks, keypoints, evidence and
triples are copied by value, never regenerated or re-keyed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Set, Tuple

from kg_clean.io_utils import read_json, read_jsonl, write_json, write_jsonl
from kg_clean.output_paths import (
    BLOCKS,
    CHUNKS,
    DOCUMENTS,
    EVIDENCE,
    KEYPOINTS,
    STRUCTURE,
    TITLE_LEVELS,
    TRIPLE_MENTIONS,
    copy_to_compat,
)


class IncrementalMergeError(RuntimeError):
    pass


def _doc_id(row: Dict[str, Any]) -> int:
    try:
        return int(row.get("doc_id"))
    except (TypeError, ValueError) as exc:
        raise IncrementalMergeError(f"产物行缺少有效 doc_id：{row}") from exc


def _sort_tuple(value: Any) -> Any:
    if value is None:
        return (0, "")
    if isinstance(value, (int, float)):
        return (1, float(value))
    text = str(value)
    try:
        return (1, float(text))
    except ValueError:
        return (0, text)


def _jsonl_sort_key(row: Dict[str, Any], fields: Sequence[str]) -> Tuple[Any, ...]:
    return tuple(_sort_tuple(row.get(field)) for field in fields)


def _read_documents(dataset: Path) -> List[Dict[str, Any]]:
    rows = read_json(dataset / DOCUMENTS, default=[])
    if not isinstance(rows, list):
        raise IncrementalMergeError(f"{dataset / DOCUMENTS} 不是文档列表")
    return [dict(row) for row in rows if isinstance(row, dict)]


def _read_structure_documents(dataset: Path) -> List[Dict[str, Any]]:
    payload = read_json(dataset / STRUCTURE, default={"documents": []})
    rows = payload.get("documents", []) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise IncrementalMergeError(f"{dataset / STRUCTURE} 缺少 documents 列表")
    return [dict(row) for row in rows if isinstance(row, dict)]


def _partition_rows(
    rows: Iterable[Dict[str, Any]],
    *,
    label: str,
    keep_doc_ids: Set[int],
    new_doc_ids: Set[int],
    allow_drop: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    reused: List[Dict[str, Any]] = []
    fresh: List[Dict[str, Any]] = []
    for raw in rows:
        row = dict(raw)
        doc_id = _doc_id(row)
        if doc_id in new_doc_ids:
            fresh.append(row)
        elif doc_id in keep_doc_ids:
            reused.append(row)
        elif allow_drop:
            continue
        else:
            raise IncrementalMergeError(f"{label} 含目标集之外的 doc_id={doc_id}")
    return reused, fresh


def _artifact_digest(rows: Iterable[Dict[str, Any]]) -> str:
    canonical = sorted(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for row in rows
    )
    return "\n".join(canonical)


def assert_reused_documents_unchanged(
    *,
    base_dataset: Path,
    merged_dataset: Path,
    keep_doc_ids: Iterable[int],
) -> Dict[str, Any]:
    """Fail closed if a reused document changed at any extraction layer."""
    keep = {int(value) for value in keep_doc_ids}
    if not keep:
        return {"ok": True, "documents": 0, "rows": {}, "evidence_uids": 0}

    base_docs = {_doc_id(row): row for row in _read_documents(base_dataset)}
    merged_docs = {_doc_id(row): row for row in _read_documents(merged_dataset)}
    missing = sorted(keep - set(base_docs))
    if missing:
        raise IncrementalMergeError(f"活动库缺少待复用文档：{missing[:20]}")
    if set(merged_docs) & keep != keep:
        raise IncrementalMergeError("合并结果丢失了待复用文档")
    for doc_id in sorted(keep):
        if base_docs[doc_id] != merged_docs[doc_id]:
            raise IncrementalMergeError(f"复用文档元数据发生变化：doc_id={doc_id}")

    specs: List[Tuple[str, Sequence[str], str | None]] = [
        (BLOCKS, ("doc_id", "page_idx", "order", "sub_order", "block_id"), None),
        (TITLE_LEVELS, ("doc_id", "block_id"), None),
        (CHUNKS, ("doc_id", "chunk_id"), "chunk_uid"),
        (KEYPOINTS, ("doc_id", "chunk_id", "keypoint_id"), "keypoint_uid"),
        (EVIDENCE, ("doc_id", "chunk_id", "keypoint_id", "evidence_id"), "evidence_uid"),
        (TRIPLE_MENTIONS, ("doc_id", "chunk_id", "keypoint_id", "evidence_id", "triple_id"), "triple_uid"),
    ]
    row_counts: Dict[str, int] = {}
    uid_counts: Dict[str, int] = {}
    for filename, _, uid_field in specs:
        base_artifact = base_dataset / filename
        merged_artifact = merged_dataset / filename
        base_rows = [row for row in read_jsonl(base_artifact) if _doc_id(row) in keep]
        merged_rows = [row for row in read_jsonl(merged_artifact) if _doc_id(row) in keep]
        if _artifact_digest(base_rows) != _artifact_digest(merged_rows):
            raise IncrementalMergeError(f"复用文档的 {filename} 内容发生变化")
        row_counts[filename] = len(merged_rows)
        if uid_field:
            base_uids = {str(row.get(uid_field) or "") for row in base_rows if row.get(uid_field)}
            merged_uids = {str(row.get(uid_field) or "") for row in merged_rows if row.get(uid_field)}
            if base_uids != merged_uids:
                raise IncrementalMergeError(f"复用文档的 {uid_field} 集合发生变化")
            uid_counts[filename] = len(merged_uids)

    base_structures = {
        _doc_id(row): row
        for row in _read_structure_documents(base_dataset)
        if _doc_id(row) in keep
    }
    merged_structures = {
        _doc_id(row): row
        for row in _read_structure_documents(merged_dataset)
        if _doc_id(row) in keep
    }
    if base_structures != merged_structures:
        raise IncrementalMergeError("复用文档的章节结构发生变化")

    return {
        "ok": True,
        "documents": len(keep),
        "rows": row_counts,
        "uid_counts": uid_counts,
        "evidence_uids": uid_counts.get(EVIDENCE, 0),
    }


def merge_incremental_artifacts(
    *,
    base_dataset: Path | str,
    staged_dataset: Path | str,
    release_dataset: Path | str,
    keep_doc_ids: Iterable[int],
    new_doc_ids: Iterable[int],
) -> Dict[str, Any]:
    """Merge a new-only extraction workspace into the release dataset.

    ``keep_doc_ids`` are reused from the active base.  ``new_doc_ids`` must be
    exactly the documents produced in ``staged_dataset``.  The release already
    contains a copy of the active dataset; files are atomically overwritten with
    the filtered merge result.
    """
    base = Path(base_dataset).expanduser().resolve()
    staged = Path(staged_dataset).expanduser().resolve()
    release = Path(release_dataset).expanduser().resolve()
    keep = {int(value) for value in keep_doc_ids}
    fresh = {int(value) for value in new_doc_ids}
    if keep & fresh:
        raise IncrementalMergeError("复用文档与新增文档集合不能重叠")

    base_documents = _read_documents(base)
    staged_documents = _read_documents(staged)
    base_by_id = {_doc_id(row): row for row in base_documents}
    staged_by_id = {_doc_id(row): row for row in staged_documents}
    missing_reused = sorted(keep - set(base_by_id))
    missing_staged = sorted(fresh - set(staged_by_id))
    unexpected_staged = sorted(set(staged_by_id) - fresh)
    if missing_reused:
        raise IncrementalMergeError(f"活动库缺少待复用文档：{missing_reused[:20]}")
    if missing_staged:
        raise IncrementalMergeError(f"新文献抽取结果缺少文档：{missing_staged[:20]}")
    if unexpected_staged:
        raise IncrementalMergeError(f"新文献抽取结果含意外文档：{unexpected_staged[:20]}")

    merged_documents = [base_by_id[doc_id] for doc_id in sorted(keep)]
    merged_documents.extend(staged_by_id[doc_id] for doc_id in sorted(fresh))
    merged_documents.sort(key=_doc_id)

    # The release workspace was seeded from the active dataset.  Remove rows
    # from documents no longer in the target set (for example, a replaced
    # revision) and append only the freshly extracted new document.
    write_json(release / DOCUMENTS, merged_documents)

    jsonl_specs: List[Tuple[str, Sequence[str]]] = [
        (BLOCKS, ("doc_id", "page_idx", "order", "sub_order", "block_id")),
        (TITLE_LEVELS, ("doc_id", "block_id")),
        (CHUNKS, ("doc_id", "chunk_id")),
        (KEYPOINTS, ("doc_id", "chunk_id", "keypoint_id")),
        (EVIDENCE, ("doc_id", "chunk_id", "keypoint_id", "evidence_id")),
        (TRIPLE_MENTIONS, ("doc_id", "chunk_id", "keypoint_id", "evidence_id", "triple_id")),
    ]
    for filename, sort_fields in jsonl_specs:
        base_rows = read_jsonl(base / filename)
        staged_rows = read_jsonl(staged / filename)
        reused, base_unexpected = _partition_rows(
            base_rows,
            label=f"base/{filename}",
            keep_doc_ids=keep,
            new_doc_ids=fresh,
            allow_drop=True,
        )
        if base_unexpected:
            raise IncrementalMergeError(f"base/{filename} 不应包含新增文档")
        staged_reused, staged_new = _partition_rows(
            staged_rows,
            label=f"staged/{filename}",
            keep_doc_ids=keep,
            new_doc_ids=fresh,
        )
        if staged_reused:
            raise IncrementalMergeError(f"staged/{filename} 不应包含复用文档")
        merged_rows = reused + staged_new
        merged_rows.sort(key=lambda row: _jsonl_sort_key(row, sort_fields))
        write_jsonl(release / filename, merged_rows)

    base_structures = _read_structure_documents(base)
    staged_structures = _read_structure_documents(staged)
    reused_structures, base_bad_structures = _partition_rows(
        base_structures,
        label="base/03_structure.json",
        keep_doc_ids=keep,
        new_doc_ids=fresh,
        allow_drop=True,
    )
    staged_reused_structures, staged_new_structures = _partition_rows(
        staged_structures,
        label="staged/03_structure.json",
        keep_doc_ids=keep,
        new_doc_ids=fresh,
    )
    if base_bad_structures or staged_reused_structures:
        raise IncrementalMergeError("03_structure.json 含目标集之外的文档")
    merged_structures = reused_structures + staged_new_structures
    merged_structures.sort(key=_doc_id)
    write_json(release / STRUCTURE, {"documents": merged_structures})

    copy_to_compat(release / EVIDENCE, release, "all_evidence.jsonl")
    copy_to_compat(release / TRIPLE_MENTIONS, release, "all_triple_mentions.jsonl")

    verification = assert_reused_documents_unchanged(
        base_dataset=base,
        merged_dataset=release,
        keep_doc_ids=keep,
    )
    return {
        "ok": True,
        "mode": "per_document_reuse",
        "reused_doc_ids": sorted(keep),
        "extracted_doc_ids": sorted(fresh),
        "reused_document_count": len(keep),
        "extracted_document_count": len(fresh),
        "verification": verification,
    }


def write_new_document_manifest(
    manifest_rows: Iterable[Dict[str, Any]],
    *,
    job_doc_id: int,
    output_path: Path | str,
) -> List[Dict[str, Any]]:
    """Select exactly the staged job from the release manifest."""
    job_id = int(job_doc_id)
    selected = [dict(row) for row in manifest_rows if int(row.get("doc_id") or -1) == job_id]
    if len(selected) != 1:
        raise IncrementalMergeError(f"manifest 中 doc_id={job_id} 的记录数应为 1，实际为 {len(selected)}")
    path = Path(output_path).expanduser().resolve()
    write_jsonl(path, selected)
    return selected


__all__ = [
    "IncrementalMergeError",
    "assert_reused_documents_unchanged",
    "merge_incremental_artifacts",
    "write_new_document_manifest",
]
