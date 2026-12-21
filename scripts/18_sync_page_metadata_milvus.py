#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""
18 将页码字段同步到现有 Milvus metadata_json，不重新计算 embedding。

默认只做 dry-run；使用 --apply 才执行 upsert。
"""

from pymilvus import Collection, connections

from kg_clean import config as cfg


FIELDS = [
    "id",
    "source",
    "chunk_id",
    "text",
    "vector_id",
    "doc_id",
    "item_type",
    "metadata_json",
    "vector",
]


def load_metadata(path: Path) -> Dict[str, Dict[str, Any]]:
    mapping: Dict[str, Dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            vector_id = str(item.get("id") or "").strip()
            metadata = item.get("metadata") or {}
            if vector_id and isinstance(metadata, dict):
                mapping[vector_id] = metadata
    return mapping


def read_rows(collection: Collection, batch_size: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    iterator = collection.query_iterator(
        expr="id >= 0",
        output_fields=FIELDS,
        batch_size=batch_size,
    )
    try:
        while True:
            batch = iterator.next()
            if not batch:
                break
            rows.extend(batch)
    finally:
        iterator.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uri", type=str, default=cfg.MILVUS_URI)
    parser.add_argument("--collection", type=str, default=cfg.MILVUS_COLLECTION_NAME)
    parser.add_argument("--input", type=str, default=str(cfg.OUTPUT_ROOT / "12_vector_items.jsonl"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    metadata = load_metadata(Path(args.input).expanduser().resolve())
    connections.connect(alias="page_sync", uri=args.uri)
    try:
        collection = Collection(args.collection, using="page_sync")
        collection.load()
        rows = read_rows(collection, max(1, int(args.batch_size)))
        missing = [row.get("vector_id") for row in rows if row.get("vector_id") not in metadata]
        missing_page = [
            row.get("vector_id")
            for row in rows
            if row.get("vector_id") in metadata
            and metadata[row["vector_id"]].get("pdf_page_start") is None
        ]
        print(
            f"[CHECK] rows={len(rows)} metadata={len(metadata)} "
            f"missing={len(missing)} missing_page={len(missing_page)}"
        )
        if missing or missing_page:
            print("[ERROR] 存在无法匹配或缺少页码的向量记录")
            raise SystemExit(2)

        for row in rows:
            row["metadata_json"] = json.dumps(
                metadata[row["vector_id"]],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )

        if not args.apply:
            print("[DRY-RUN] 未写入。确认后使用 --apply")
            return

        batch_size = max(1, int(args.batch_size))
        for start in range(0, len(rows), batch_size):
            collection.upsert(rows[start:start + batch_size])
            print(f"[UPSERT] {min(start + batch_size, len(rows))}/{len(rows)}")
        collection.flush()
        print("[OK] Milvus metadata_json 页码同步完成")
    finally:
        connections.disconnect("page_sync")


if __name__ == "__main__":
    main()
