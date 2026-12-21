#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""
01 注册文档并抽取 MinerU blocks。

输入：
    MINERU_ROOT_DIR 下递归寻找 layout.json

输出：
    OUTPUT_ROOT/01_documents.json
    OUTPUT_ROOT/01_blocks.jsonl

说明：
    01_blocks.jsonl 不再保存 bbox/raw_text 等调试字段，只保留后续结构构建所需字段。
"""
import sys
import os
# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kg_clean import config as cfg
from kg_clean.checkpoint import compute_fingerprint, is_up_to_date, save_checkpoint
from kg_clean.id_utils import doc_dir_name
from kg_clean.io_utils import compact_text, ensure_dir, read_jsonl, reset_dir, write_json, write_jsonl
from kg_clean.mineru_parser import extract_blocks, find_layout_files, infer_doc_title
from kg_clean.output_paths import BLOCKS, DOCUMENTS
from kg_clean.output_paths import ensure_standard_dirs


def slim_block(block: Dict[str, Any], doc_title: str) -> Dict[str, Any]:
    """Keep only useful block fields in 01_blocks.jsonl. bbox is intentionally dropped."""
    return {
        "doc_id": int(block["doc_id"]),
        "block_id": int(block["block_id"]),
        "page_idx": block.get("page_idx"),
        "order": block.get("order"),
        "sub_order": block.get("sub_order", 0),
        "mineru_type": block.get("mineru_type", "unknown"),
        "is_title": bool(block.get("is_title")),
        "text": compact_text(block.get("text", "")),
        "doc_title": doc_title,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=str(cfg.MINERU_ROOT_DIR), help="MinerU 输出根目录或 layout.json")
    parser.add_argument("--output", type=str, default=str(cfg.OUTPUT_ROOT), help="新流程输出目录")
    parser.add_argument(
        "--doc-id-start",
        type=int,
        default=1,
        help="未提供 --manifest 时按排序结果从该编号开始分配 doc_id。",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="",
        help=(
            "可选 JSONL 映射，每行至少包含 doc_id 和 layout_path。"
            "提供后使用显式编号，不再按目录排序自动重新编号。"
        ),
    )
    parser.add_argument("--reset", action="store_true", help="清空 output 后重新生成")
    parser.add_argument("--force", action="store_true", help="忽略断点，强制重跑")
    args = parser.parse_args()

    input_root = Path(args.input).expanduser().resolve()
    output_root = Path(args.output).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve() if args.manifest else None

    if args.doc_id_start < 1:
        raise ValueError("--doc-id-start 必须 >= 1")

    if args.reset:
        reset_dir(output_root)
    else:
        ensure_dir(output_root)
    ensure_standard_dirs(output_root)

    if manifest_path:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"manifest 不存在：{manifest_path}")
        items = []
        seen_ids = set()
        for row in read_jsonl(manifest_path, required=True):
            if "doc_id" not in row or not (row.get("layout_path") or row.get("source_layout_path")):
                raise ValueError(f"manifest 行缺少 doc_id/layout_path：{row}")
            doc_id = int(row["doc_id"])
            if doc_id < args.doc_id_start:
                raise ValueError(f"manifest doc_id={doc_id} 小于 --doc-id-start={args.doc_id_start}")
            if doc_id in seen_ids:
                raise ValueError(f"manifest 中 doc_id 重复：{doc_id}")
            seen_ids.add(doc_id)
            layout_path = Path(str(row.get("layout_path") or row.get("source_layout_path"))).expanduser()
            if not layout_path.is_absolute():
                layout_path = (manifest_path.parent / layout_path).resolve()
            if not layout_path.is_file():
                raise FileNotFoundError(f"doc_id={doc_id} 的 layout.json 不存在：{layout_path}")
            item = dict(row)
            item["doc_id"] = doc_id
            item["layout_path"] = str(layout_path)
            items.append(item)
        items.sort(key=lambda row: int(row["doc_id"]))
        layout_files = [Path(row["layout_path"]) for row in items]
    else:
        layout_files = find_layout_files(input_root, cfg.LAYOUT_FILENAME)
        if not layout_files:
            raise FileNotFoundError(f"未找到 {cfg.LAYOUT_FILENAME}: {input_root}")
        items = [
            {"doc_id": args.doc_id_start + offset, "layout_path": str(layout_path)}
            for offset, layout_path in enumerate(layout_files)
        ]

    # ---- 断点：MinerU 输入未变化且输出完整时直接跳过 ----
    output_paths = [output_root / DOCUMENTS, output_root / BLOCKS]
    fingerprint_inputs = [*layout_files]
    if manifest_path:
        fingerprint_inputs.append(manifest_path)
    fingerprint = f"{compute_fingerprint(fingerprint_inputs)}-start{args.doc_id_start}"
    if not (args.reset or args.force) and is_up_to_date(
        output_root, "01_register_documents", fingerprint=fingerprint, outputs=output_paths
    ):
        print("[SKIP] 01 输入未变化且输出完整，跳过（--reset/--force 可强制重跑）")
        return

    documents: List[Dict[str, Any]] = []
    all_blocks: List[Dict[str, Any]] = []

    for item in items:
        doc_id = int(item["doc_id"])
        layout_path = Path(item["layout_path"])
        blocks = extract_blocks(layout_path, doc_id)
        source_name = str(item.get("source_name") or item.get("pdf_name") or layout_path.parent.name)
        source_pdf = str(item.get("source_pdf") or "")
        doc_title = infer_doc_title(blocks, source_name)

        doc_meta = {
            "doc_id": doc_id,
            "doc_dir": doc_dir_name(doc_id),
            "doc_title": doc_title,
            "source_name": source_name,
            "source_dir": str(Path(source_pdf).parent) if source_pdf else str(layout_path.parent),
            "source_layout_path": str(item.get("source_layout_path") or layout_path),
            "num_blocks": len(blocks),
        }
        if source_pdf:
            doc_meta["source_pdf"] = source_pdf
        if item.get("source_sha256") or item.get("sha256"):
            doc_meta["source_sha256"] = str(item.get("source_sha256") or item.get("sha256"))
        documents.append(doc_meta)

        for block in blocks:
            block_item = slim_block(block, doc_title)
            if block_item["text"]:
                all_blocks.append(block_item)

        print(f"[OK] doc_id={doc_id} title={doc_title} blocks={len(blocks)}")

    write_json(output_root / DOCUMENTS, documents)
    write_jsonl(output_root / BLOCKS, all_blocks)

    save_checkpoint(
        output_root,
        "01_register_documents",
        fingerprint=fingerprint,
        outputs=output_paths,
        extra={"documents": len(documents), "blocks": len(all_blocks)},
    )
    print(f"\n完成：文档数={len(documents)} blocks={len(all_blocks)}")
    print(f"输出目录：{output_root}")


if __name__ == "__main__":
    main()
