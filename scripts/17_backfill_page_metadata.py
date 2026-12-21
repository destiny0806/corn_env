#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""
17 将 PDF 页码字段增量回填到现有数据集，不重建 chunk、不调用 LLM。

输入：
    OUTPUT_ROOT/_audit/chunk_page_map.jsonl
    OUTPUT_ROOT/_audit/evidence_page_map.jsonl

默认只做 dry-run；使用 --apply 才会写回 JSONL。
使用 --apply --neo4j 可以同时更新现有 Neo4j 节点的页码属性。
"""

from kg_clean import config as cfg
from kg_clean.io_utils import read_jsonl, write_jsonl
from kg_clean.output_paths import CHUNKS, EVIDENCE, KEYPOINTS
from kg_clean.page_utils import PAGE_FIELD_NAMES


def page_values(row: Dict[str, Any]) -> Dict[str, Any]:
    return {name: row.get(name) for name in PAGE_FIELD_NAMES}


def index_rows(rows: Iterable[Dict[str, Any]], key: str) -> Dict[str, Dict[str, Any]]:
    return {
        str(row.get(key) or "").strip(): row
        for row in rows
        if str(row.get(key) or "").strip()
    }


def enrich_rows(
    rows: List[Dict[str, Any]],
    key: str,
    page_rows: Dict[str, Dict[str, Any]],
) -> tuple[List[Dict[str, Any]], List[str]]:
    enriched: List[Dict[str, Any]] = []
    missing: List[str] = []
    for row in rows:
        uid = str(row.get(key) or "").strip()
        page_row = page_rows.get(uid)
        if page_row is None:
            missing.append(uid)
            enriched.append(dict(row))
            continue
        enriched.append({**row, **page_values(page_row)})
    return enriched, missing


def write_jsonl_atomic(path: Path, rows: List[Dict[str, Any]]) -> None:
    temp_path = path.with_name(path.name + ".page_backfill.tmp")
    write_jsonl(temp_path, rows)
    os.replace(temp_path, path)


def backup_files(paths: Iterable[Path], audit_dir: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = audit_dir / "backups" / f"page_metadata_{stamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if path.exists():
            shutil.copy2(path, backup_dir / path.name)
    return backup_dir


def update_neo4j(nodes: Dict[str, List[Dict[str, Any]]], batch_size: int) -> Dict[str, int]:
    from neo4j import GraphDatabase

    queries = {
        "Chunk": "UNWIND $rows AS row MATCH (n:Chunk {uid: row.uid}) SET n.pdf_page_start = row.pdf_page_start, n.pdf_page_end = row.pdf_page_end, n.pdf_pages = row.pdf_pages, n.pdf_page_exact = row.pdf_page_exact, n.page_status = row.page_status",
        "Keypoint": "UNWIND $rows AS row MATCH (n:Keypoint {uid: row.uid}) SET n.pdf_page_start = row.pdf_page_start, n.pdf_page_end = row.pdf_page_end, n.pdf_pages = row.pdf_pages, n.pdf_page_exact = row.pdf_page_exact, n.page_status = row.page_status",
        "Evidence": "UNWIND $rows AS row MATCH (n:Evidence {uid: row.uid}) SET n.pdf_page_start = row.pdf_page_start, n.pdf_page_end = row.pdf_page_end, n.pdf_pages = row.pdf_pages, n.pdf_page_exact = row.pdf_page_exact, n.page_status = row.page_status",
    }
    counts: Dict[str, int] = {}
    driver = GraphDatabase.driver(cfg.NEO4J_URI, auth=(cfg.NEO4J_USER, cfg.NEO4J_PASSWORD))
    try:
        with driver.session(database=cfg.NEO4J_DATABASE) as session:
            session.run("RETURN 1").single()
            for label, rows in nodes.items():
                counts[label] = 0
                for start in range(0, len(rows), batch_size):
                    batch = rows[start:start + batch_size]
                    session.run(queries[label], {"rows": batch}).consume()
                    counts[label] += len(batch)
    finally:
        driver.close()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=str(cfg.OUTPUT_ROOT))
    parser.add_argument("--audit-dir", type=str, default="")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--neo4j", action="store_true")
    parser.add_argument("--batch-size", type=int, default=500)
    args = parser.parse_args()

    if args.neo4j and not args.apply:
        raise SystemExit("--neo4j 必须与 --apply 一起使用")

    output_root = Path(args.output).expanduser().resolve()
    audit_dir = Path(args.audit_dir).expanduser().resolve() if args.audit_dir else output_root / "_audit"
    chunk_map = index_rows(read_jsonl(audit_dir / "chunk_page_map.jsonl"), "chunk_uid")
    evidence_map = index_rows(read_jsonl(audit_dir / "evidence_page_map.jsonl"), "evidence_uid")

    paths = {
        "chunks": output_root / CHUNKS,
        "keypoints": output_root / KEYPOINTS,
        "evidence": output_root / EVIDENCE,
        "compat_evidence": output_root / "_compat" / "all_evidence.jsonl",
    }

    chunks, missing_chunks = enrich_rows(read_jsonl(paths["chunks"]), "chunk_uid", chunk_map)
    keypoints, missing_keypoints = enrich_rows(read_jsonl(paths["keypoints"]), "chunk_uid", chunk_map)
    evidence, missing_evidence = enrich_rows(read_jsonl(paths["evidence"]), "evidence_uid", evidence_map)
    compat_rows = read_jsonl(paths["compat_evidence"]) if paths["compat_evidence"].exists() else []
    compat_evidence, missing_compat = enrich_rows(compat_rows, "evidence_uid", evidence_map)

    print(
        f"[CHECK] chunks={len(chunks)} missing={len(missing_chunks)} "
        f"keypoints={len(keypoints)} missing={len(missing_keypoints)} "
        f"evidence={len(evidence)} missing={len(missing_evidence)} "
        f"compat_evidence={len(compat_evidence)} missing={len(missing_compat)}"
    )
    if missing_chunks or missing_keypoints or missing_evidence or missing_compat:
        print("[ERROR] 存在缺少页码映射的记录，未写入任何文件")
        raise SystemExit(2)

    if not args.apply:
        print("[DRY-RUN] 未写入。确认后使用 --apply；需要同步 Neo4j 时再加 --neo4j")
        return

    backup_dir = backup_files(paths.values(), audit_dir)
    print(f"[BACKUP] {backup_dir}")
    write_jsonl_atomic(paths["chunks"], chunks)
    write_jsonl_atomic(paths["keypoints"], keypoints)
    write_jsonl_atomic(paths["evidence"], evidence)
    if paths["compat_evidence"].exists():
        write_jsonl_atomic(paths["compat_evidence"], compat_evidence)
    print("[WRITE] 04_chunks / 05_keypoints / 06_evidence / _compat/all_evidence")

    if args.neo4j:
        node_rows = {
            "Chunk": [{"uid": row["chunk_uid"], **page_values(row)} for row in chunks],
            "Keypoint": [{"uid": row["keypoint_uid"], **page_values(row)} for row in keypoints],
            "Evidence": [{"uid": row["evidence_uid"], **page_values(row)} for row in evidence],
        }
        counts = update_neo4j(node_rows, max(1, int(args.batch_size)))
        print(f"[NEO4J] {counts}")


if __name__ == "__main__":
    main()
