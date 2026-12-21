#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""
16 生成 evidence 级 PDF 页码映射（只读预览）。

输入：
    OUTPUT_ROOT/01_blocks.jsonl
    OUTPUT_ROOT/04_chunks.jsonl
    OUTPUT_ROOT/06_evidence.jsonl

输出：
    OUTPUT_ROOT/_audit/evidence_page_map.jsonl
    OUTPUT_ROOT/_audit/evidence_page_map_summary.json

页码来自 MinerU 的物理 PDF 页，1-based。单页 chunk 直接给出唯一页码；
跨页 chunk 给出页码范围，并显式标记为 range，避免伪造逐句精确页码。
"""

from kg_clean import config as cfg
from kg_clean.io_utils import ensure_dir, read_jsonl, write_json, write_jsonl
from kg_clean.output_paths import BLOCKS, CHUNKS, EVIDENCE
from kg_clean.page_utils import page_fields


def block_page_index(blocks: List[Dict[str, Any]]) -> Dict[Tuple[int, int], int]:
    pages: Dict[Tuple[int, int], int] = {}
    for block in blocks:
        doc_id = int(block.get("doc_id") or 0)
        block_id = int(block.get("block_id") or 0)
        page = int(block.get("page_idx") or 0)
        if doc_id > 0 and block_id > 0 and page > 0:
            pages[(doc_id, block_id)] = page
    return pages


def page_span(
    doc_id: int,
    source_block_ids: List[Any],
    block_pages: Dict[Tuple[int, int], int],
) -> Tuple[List[int], List[int]]:
    pages: List[int] = []
    missing: List[int] = []
    for raw_block_id in source_block_ids:
        try:
            block_id = int(raw_block_id)
        except (TypeError, ValueError):
            missing.append(-1)
            continue
        page = block_pages.get((doc_id, block_id))
        if page is None:
            missing.append(block_id)
        else:
            pages.append(page)
    return sorted(set(pages)), missing


def build_page_map(
    blocks: List[Dict[str, Any]],
    chunks: List[Dict[str, Any]],
    evidence: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    block_pages = block_page_index(blocks)
    chunk_rows: List[Dict[str, Any]] = []
    chunk_by_uid: Dict[str, Dict[str, Any]] = {}
    missing_chunk_refs: List[Dict[str, Any]] = []

    for chunk in chunks:
        doc_id = int(chunk.get("doc_id") or 0)
        chunk_uid = str(chunk.get("chunk_uid") or "").strip()
        source_block_ids = list(chunk.get("source_block_ids") or [])
        pages, missing = page_span(doc_id, source_block_ids, block_pages)
        if missing:
            missing_chunk_refs.append({
                "chunk_uid": chunk_uid,
                "doc_id": doc_id,
                "missing_block_ids": missing,
            })

        row = {
            "chunk_uid": chunk_uid,
            "doc_id": doc_id,
            "chunk_id": int(chunk.get("chunk_id") or 0),
            "source_block_ids": source_block_ids,
            **page_fields(pages),
        }
        chunk_rows.append(row)
        chunk_by_uid[chunk_uid] = row

    evidence_rows: List[Dict[str, Any]] = []
    missing_evidence_chunks: List[Dict[str, Any]] = []
    for item in evidence:
        evidence_uid = str(item.get("evidence_uid") or "").strip()
        chunk_uid = str(item.get("chunk_uid") or "").strip()
        chunk_row = chunk_by_uid.get(chunk_uid)
        if chunk_row is None:
            missing_evidence_chunks.append({
                "evidence_uid": evidence_uid,
                "chunk_uid": chunk_uid,
            })
            evidence_rows.append({
                "evidence_uid": evidence_uid,
                "doc_id": int(item.get("doc_id") or 0),
                "chunk_uid": chunk_uid,
                **page_fields([]),
            })
            continue

        evidence_rows.append({
            "evidence_uid": evidence_uid,
            "doc_id": chunk_row["doc_id"],
            "chunk_uid": chunk_uid,
            **page_fields(chunk_row["pdf_pages"]),
        })

    evidence_status = Counter(row["page_status"] for row in evidence_rows)
    chunk_status = Counter(row["page_status"] for row in chunk_rows)
    summary = {
        "page_basis": "pdf_physical_page_1_based",
        "blocks": len(blocks),
        "chunks": len(chunk_rows),
        "chunks_exact": chunk_status.get("exact", 0),
        "chunks_range": chunk_status.get("range", 0),
        "chunks_unresolved": chunk_status.get("unresolved", 0),
        "evidence": len(evidence_rows),
        "evidence_exact": evidence_status.get("exact", 0),
        "evidence_range": evidence_status.get("range", 0),
        "evidence_unresolved": evidence_status.get("unresolved", 0),
        "missing_block_refs": missing_chunk_refs,
        "missing_evidence_chunks": missing_evidence_chunks,
    }
    return chunk_rows, evidence_rows, summary


def print_samples(rows: List[Dict[str, Any]], status: str, limit: int) -> None:
    selected = [row for row in rows if row.get("page_status") == status][:limit]
    if not selected:
        return
    print(f"[SAMPLE] {status}")
    for row in selected:
        page_text = (
            str(row.get("pdf_page_start"))
            if row.get("pdf_page_exact")
            else f"{row.get('pdf_page_start')}-{row.get('pdf_page_end')}"
        )
        print(
            f"  evidence_uid={row.get('evidence_uid')} "
            f"chunk_uid={row.get('chunk_uid')} pdf_page={page_text}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=str(cfg.OUTPUT_ROOT))
    parser.add_argument("--map-out", type=str, default="")
    parser.add_argument("--chunk-map-out", type=str, default="")
    parser.add_argument("--summary-out", type=str, default="")
    parser.add_argument("--sample-size", type=int, default=5)
    args = parser.parse_args()

    output_root = Path(args.output).expanduser().resolve()
    audit_dir = output_root / "_audit"
    map_path = Path(args.map_out).expanduser().resolve() if args.map_out else audit_dir / "evidence_page_map.jsonl"
    chunk_map_path = (
        Path(args.chunk_map_out).expanduser().resolve()
        if args.chunk_map_out
        else audit_dir / "chunk_page_map.jsonl"
    )
    summary_path = Path(args.summary_out).expanduser().resolve() if args.summary_out else audit_dir / "evidence_page_map_summary.json"

    blocks = read_jsonl(output_root / BLOCKS)
    chunks = read_jsonl(output_root / CHUNKS)
    evidence = read_jsonl(output_root / EVIDENCE)

    chunk_rows, evidence_rows, summary = build_page_map(blocks, chunks, evidence)
    ensure_dir(map_path.parent)
    ensure_dir(chunk_map_path.parent)
    ensure_dir(summary_path.parent)
    write_jsonl(chunk_map_path, chunk_rows)
    write_jsonl(map_path, evidence_rows)
    write_json(summary_path, summary)

    print(
        f"[OK] chunks={summary['chunks']} exact={summary['chunks_exact']} "
        f"range={summary['chunks_range']} unresolved={summary['chunks_unresolved']}"
    )
    print(
        f"[OK] evidence={summary['evidence']} exact={summary['evidence_exact']} "
        f"range={summary['evidence_range']} unresolved={summary['evidence_unresolved']}"
    )
    print(f"[OUT] {map_path}")
    print(f"[OUT] {chunk_map_path}")
    print(f"[OUT] {summary_path}")
    print_samples(evidence_rows, "exact", args.sample_size)
    print_samples(evidence_rows, "range", args.sample_size)

    if summary["chunks_unresolved"] or summary["evidence_unresolved"] or summary["missing_block_refs"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
