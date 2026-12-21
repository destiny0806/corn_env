#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
14_import_vector_items_to_milvus.py

作用：
    读取第 12 步生成的 12_vector_items.jsonl，
    使用本地 BGE 模型生成向量，
    写入 Milvus Lite / Milvus collection。

默认适配你的 test_milvus.py：
    MILVUS_URI = "./paper_vectors.db"
    COLLECTION_NAME = "chunks_v2"

默认字段：
    id          INT64 主键
    source      VARCHAR，来源类型：chunk / keypoint / evidence
    chunk_id    VARCHAR，优先使用 chunk_uid / keypoint_uid / evidence_uid
    text        VARCHAR，向量文本
    vector      FLOAT_VECTOR
    vector_id   VARCHAR，原始 vector_id，例如 chunk::1_1
    doc_id      INT64
    item_type   VARCHAR
    metadata_json VARCHAR

运行示例：
    cd /path/to/shihe_code
    export PYTHONPATH=$PWD:$PYTHONPATH

    python scripts/14_import_vector_items_to_milvus.py --recreate

指定路径：
    （embedding 默认走 bge-m3 服务；--model 仅在 KG_EMBED_BACKEND=local 时生效）
    python scripts/14_import_vector_items_to_milvus.py \
      --input ./data/knowledge_base/12_vector_items.jsonl \
      --uri ./paper_vectors.db \
      --collection chunks_v2 \
      --model ./models/bge-large-zh \
      --recreate

只导入前 100 条测试：
    python scripts/14_import_vector_items_to_milvus.py --recreate --limit 100
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

from kg_clean import config as cfg
from kg_clean.embedding import BGEEncoder
from kg_clean.checkpoint import CHECKPOINT_DIR, UidCheckpoint
from kg_clean.io_utils import compact_text, read_jsonl


# ============================================================
# 默认配置
# ============================================================

DEFAULT_OUTPUT_ROOT = cfg.OUTPUT_ROOT
DEFAULT_INPUT_JSONL = Path(os.getenv("KG_VECTOR_ITEMS", str(DEFAULT_OUTPUT_ROOT / "12_vector_items.jsonl")))

DEFAULT_MILVUS_URI = cfg.MILVUS_URI
DEFAULT_COLLECTION = cfg.MILVUS_COLLECTION_NAME

DEFAULT_BGE_MODEL = Path(cfg.BGE_MODEL_PATH)

DEFAULT_BATCH_SIZE = int(os.getenv("KG_MILVUS_BATCH_SIZE", "32"))
DEFAULT_MAX_LENGTH = cfg.EMBED_MAX_LENGTH

# Milvus VarChar 有长度限制，这里做保守截断，避免插入时报错。
DEFAULT_MAX_TEXT_CHARS = int(os.getenv("KG_MILVUS_MAX_TEXT_CHARS", "8000"))
DEFAULT_MAX_META_CHARS = int(os.getenv("KG_MILVUS_MAX_META_CHARS", "8000"))


# ============================================================
# Text helpers
# ============================================================

def truncate_text(text: str, max_chars: int) -> str:
    text = compact_text(text)
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


def to_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(value)
    except Exception:
        return default


# ============================================================
# vector_items.jsonl -> Milvus rows
# ============================================================

def extract_uid(item: Dict[str, Any]) -> str:
    metadata = item.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}

    for key in [
        "evidence_uid",
        "keypoint_uid",
        "chunk_uid",
        "triple_uid",
        "vector_uid",
        "uid",
    ]:
        value = compact_text(metadata.get(key) or item.get(key))
        if value:
            return value

    vector_id = compact_text(item.get("vector_id"))
    if vector_id:
        return vector_id.replace("::", "_")

    return ""


def normalize_vector_item(item: Dict[str, Any], row_id: int, max_text_chars: int, max_meta_chars: int) -> Dict[str, Any]:
    metadata = item.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}

    item_type = compact_text(item.get("type") or metadata.get("type") or "unknown")

    text = compact_text(
        item.get("text")
        or item.get("content")
        or item.get("summary")
        or metadata.get("text")
        or ""
    )

    uid = extract_uid(item)
    vector_id = compact_text(item.get("vector_id") or item.get("id") or f"{item_type}::{uid or row_id}")

    # 为了兼容你原来的 test_milvus.py：
    # source 放 chunk/keypoint/evidence；
    # chunk_id 放层级 uid，比如 1_2、1_2_3、1_2_3_1。
    source = item_type
    chunk_id = uid or vector_id

    doc_id = to_int(metadata.get("doc_id") or item.get("doc_id"), 0)

    metadata_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True)

    return {
        "id": row_id,
        "source": truncate_text(source, 64),
        "chunk_id": truncate_text(chunk_id, 128),
        "text": truncate_text(text, max_text_chars),
        "vector_id": truncate_text(vector_id, 256),
        "doc_id": doc_id,
        "item_type": truncate_text(item_type, 64),
        "metadata_json": truncate_text(metadata_json, max_meta_chars),
        "_embed_text": text,
    }


def prepare_rows(items: List[Dict[str, Any]], max_text_chars: int, max_meta_chars: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for i, item in enumerate(items, start=1):
        row = normalize_vector_item(item, i, max_text_chars, max_meta_chars)
        if not row["_embed_text"]:
            continue
        rows.append(row)

    return rows


# ============================================================
# Milvus
# ============================================================

def connect_milvus(uri: str) -> None:
    print(f"[INFO] 连接 Milvus：{uri}")
    connections.connect("default", uri=uri)


def drop_collection_if_exists(collection_name: str) -> None:
    if utility.has_collection(collection_name):
        print(f"[WARN] 删除已有 collection：{collection_name}")
        utility.drop_collection(collection_name)


def create_collection(collection_name: str, dim: int) -> Collection:
    if utility.has_collection(collection_name):
        print(f"[INFO] 使用已有 collection：{collection_name}")
        return Collection(collection_name)

    print(f"[INFO] 创建 collection：{collection_name}, dim={dim}")

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
        FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=8192),
        FieldSchema(name="vector_id", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="doc_id", dtype=DataType.INT64),
        FieldSchema(name="item_type", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="metadata_json", dtype=DataType.VARCHAR, max_length=8192),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
    ]

    schema = CollectionSchema(
        fields=fields,
        description="KG vector items: chunks, keypoints, evidence",
        enable_dynamic_field=False,
    )

    collection = Collection(name=collection_name, schema=schema)

    index_params = {
        "metric_type": "COSINE",
        "index_type": "FLAT",
        "params": {},
    }
    collection.create_index(field_name="vector", index_params=index_params)

    return collection


def insert_rows(
    collection: Collection,
    rows: List[Dict[str, Any]],
    vectors: np.ndarray,
    batch_size: int,
    ckpt: "UidCheckpoint | None" = None,
) -> None:
    if len(rows) != len(vectors):
        raise ValueError(f"rows 与 vectors 数量不一致：{len(rows)} vs {len(vectors)}")

    for start in range(0, len(rows), batch_size):
        part_rows = rows[start:start + batch_size]
        part_vectors = vectors[start:start + batch_size]

        # 断点：整批都已完成时直接跳过（Milvus insert 非幂等，重复插入会产生重复行）。
        if ckpt is not None and all(ckpt.has(r["vector_id"]) for r in part_rows):
            continue

        data = [
            [r["id"] for r in part_rows],
            [r["source"] for r in part_rows],
            [r["chunk_id"] for r in part_rows],
            [r["text"] for r in part_rows],
            [r["vector_id"] for r in part_rows],
            [r["doc_id"] for r in part_rows],
            [r["item_type"] for r in part_rows],
            [r["metadata_json"] for r in part_rows],
            [v.tolist() for v in part_vectors],
        ]

        collection.insert(data)
        if ckpt is not None:
            ckpt.add_many(r["vector_id"] for r in part_rows)

        done = min(start + batch_size, len(rows))
        print(f"[INFO] 插入进度：{done}/{len(rows)}")

    collection.flush()
    collection.load()


def print_collection_status(collection: Collection, uri: str) -> None:
    print("\n===== Milvus Import Finished =====")
    print("URI:", uri)
    print("Collection:", collection.name)
    print("Row count:", collection.num_entities)

    print("\nFields:")
    for f in collection.schema.fields:
        print("-", f.name, f.dtype)

    print("\nSample:")
    results = collection.query(
        expr="id >= 0",
        output_fields=["id", "source", "chunk_id", "text"],
        limit=3,
    )
    for r in results:
        text = r.get("text", "")
        if isinstance(text, str) and len(text) > 120:
            r["text"] = text[:120] + "..."
        print(r)


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT_JSONL), help="vector_items.jsonl 路径")
    parser.add_argument("--uri", type=str, default=DEFAULT_MILVUS_URI, help="Milvus URI，Milvus Lite 可用 ./paper_vectors.db")
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION, help="Collection 名称")
    parser.add_argument("--model", type=str, default=str(DEFAULT_BGE_MODEL), help="BGE 模型目录")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--max-text-chars", type=int, default=DEFAULT_MAX_TEXT_CHARS)
    parser.add_argument("--max-meta-chars", type=int, default=DEFAULT_MAX_META_CHARS)
    parser.add_argument("--device", type=str, default="auto", help="auto / cuda / cpu")
    parser.add_argument("--limit", type=int, default=None, help="只导入前 N 条，便于测试")
    parser.add_argument("--recreate", action="store_true", help="先删除 collection 再重新创建（会同时重置断点）")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_OUTPUT_ROOT / CHECKPOINT_DIR / "14_milvus_import.jsonl"),
        help="断点文件路径（按 vector_id 记录已插入条目）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="忽略断点，强制重新导入全部条目（Milvus insert 非幂等，请配合 --recreate 使用）",
    )
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()
    ckpt_path = Path(args.checkpoint).expanduser().resolve()

    print(f"[INFO] 输入文件：{input_path}")
    print(f"[INFO] Milvus URI：{args.uri}")
    print(f"[INFO] Collection：{args.collection}")
    print(f"[INFO] BGE 模型：{model_path}")

    items = read_jsonl(input_path, limit=args.limit, required=True)
    print(f"[INFO] 读取 vector items：{len(items)}")

    rows = prepare_rows(items, args.max_text_chars, args.max_meta_chars)
    print(f"[INFO] 有效待入库 rows：{len(rows)}")

    if not rows:
        raise RuntimeError("没有可入库的数据。请检查 vector_items.jsonl 是否有 text 字段。")

    # 断点：按 vector_id 记录已成功插入的条目。
    # Milvus insert 非幂等，重复插入会产生重复行，因此必须靠断点跳过已完成条目。
    ckpt = UidCheckpoint(ckpt_path)

    connect_milvus(args.uri)

    if args.recreate:
        drop_collection_if_exists(args.collection)
        ckpt.clear()
        print("[CKPT] --recreate：collection 已重建，14 断点已重置")

    if args.force:
        ckpt.clear()
        print("[CKPT] --force：14 断点已清空，将重新导入全部条目")

    if ckpt.done_count():
        print(f"[CKPT] 14 断点载入：已完成 {ckpt.done_count()} 条（{ckpt_path}）")

    pending_rows = [r for r in rows if not ckpt.has(r["vector_id"])]
    skipped = len(rows) - len(pending_rows)
    if skipped:
        print(f"[RESUME] 断点跳过已完成 {skipped} 条，剩余待处理 {len(pending_rows)} 条")

    if not pending_rows:
        if not utility.has_collection(args.collection):
            print("[WARN] 断点显示全部已完成，但 collection 不存在；如需重新导入请加 --recreate。")
            return
        print("[INFO] 所有条目均已入库，跳过 embedding 与插入。")
        print_collection_status(Collection(args.collection), args.uri)
        return

    encoder = BGEEncoder(
        model_path=model_path,
        max_length=args.max_length,
        pooling=cfg.EMBED_POOLING,
        device=args.device,
        verbose=True,
    )

    texts = [r["_embed_text"] for r in pending_rows]
    vectors = encoder.encode_texts(
        texts,
        batch_size=args.batch_size,
        prefix="",
        show_progress=True,
    )

    dim = int(vectors.shape[1])
    print(f"[INFO] 向量维度：{dim}")

    collection = create_collection(args.collection, dim=dim)
    insert_rows(collection, pending_rows, vectors, batch_size=args.batch_size, ckpt=ckpt)

    print_collection_status(collection, args.uri)


if __name__ == "__main__":
    main()
