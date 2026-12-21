#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""
03 根据 01_blocks + 02_title_levels 构建结构。

输出：
    OUTPUT_ROOT/03_structure.json
"""

from kg_clean import config as cfg
from kg_clean.checkpoint import compute_fingerprint, is_up_to_date, save_checkpoint
from kg_clean.io_utils import read_json, read_jsonl, write_json
from kg_clean.output_paths import BLOCKS, DOCUMENTS, STRUCTURE, TITLE_LEVELS
from kg_clean.text_utils import guess_title_level


def build_structure(doc_meta: Dict[str, Any], blocks: List[Dict[str, Any]], title_levels: List[Dict[str, Any]]) -> Dict[str, Any]:
    level_by_block = {
        int(x["block_id"]): x
        for x in title_levels
        if isinstance(x, dict) and x.get("is_title", True)
    }

    root = {
        "section_id": 0,
        "title": doc_meta["doc_title"],
        "level": 0,
        "children": [],
    }

    sections = {0: root}
    stack = [root]
    paragraphs: List[Dict[str, Any]] = []
    section_id_counter = 0
    current_section = root

    sorted_blocks = sorted(blocks, key=lambda x: (x.get("page_idx") or 0, x.get("order") or 0, x.get("sub_order") or 0, x.get("block_id") or 0))

    for block in sorted_blocks:
        block_id = int(block["block_id"])
        is_title = bool(block.get("is_title")) and block_id in level_by_block

        if is_title:
            section_id_counter += 1
            title_info = level_by_block[block_id]
            level = int(title_info.get("title_level") or guess_title_level(block.get("text", "")))
            level = max(1, min(level, 6))

            while stack and int(stack[-1]["level"]) >= level:
                stack.pop()
            parent = stack[-1] if stack else root

            node = {
                "section_id": section_id_counter,
                "title": block["text"],
                "level": level,
                "parent_section_id": parent["section_id"],
                "source_block_id": block_id,
                "children": [],
            }
            parent["children"].append(node)
            sections[section_id_counter] = node
            stack.append(node)
            current_section = node
            continue

        if not block.get("text"):
            continue

        title_path = [s["title"] for s in stack[1:]]
        paragraphs.append({
            "paragraph_id": len(paragraphs) + 1,
            "block_id": block_id,
            "section_id": current_section["section_id"],
            "title": current_section["title"],
            "title_path": title_path,
            "page_idx": block.get("page_idx"),
            "order": block.get("order"),
            "content": block["text"],
        })

    return {
        "doc_id": int(doc_meta["doc_id"]),
        "doc_title": doc_meta["doc_title"],
        "tree": root,
        "paragraphs": paragraphs,
        "num_sections": len(sections) - 1,
        "num_paragraphs": len(paragraphs),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=str(cfg.OUTPUT_ROOT))
    parser.add_argument("--force", action="store_true", help="忽略断点，强制重算")
    args = parser.parse_args()

    output_root = Path(args.output).expanduser().resolve()

    # ---- 断点：输入指纹一致且输出完整时直接跳过 ----
    input_paths = [output_root / DOCUMENTS, output_root / BLOCKS, output_root / TITLE_LEVELS]
    output_paths = [output_root / STRUCTURE]
    fingerprint = compute_fingerprint(input_paths)
    if not args.force and is_up_to_date(
        output_root, "03_build_structure", fingerprint=fingerprint, outputs=output_paths
    ):
        print("[SKIP] 03 输入未变化且输出完整，跳过（--force 可强制重算）")
        return

    documents = read_json(output_root / DOCUMENTS)
    blocks = read_jsonl(output_root / BLOCKS)
    title_levels = read_jsonl(output_root / TITLE_LEVELS)

    blocks_by_doc: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    levels_by_doc: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for block in blocks:
        blocks_by_doc[int(block["doc_id"])].append(block)
    for level in title_levels:
        levels_by_doc[int(level["doc_id"])].append(level)

    structures = []
    for doc in documents:
        doc_id = int(doc["doc_id"])
        structure = build_structure(doc, blocks_by_doc.get(doc_id, []), levels_by_doc.get(doc_id, []))
        structures.append(structure)
        print(f"[OK] doc_id={doc_id} sections={structure['num_sections']} paragraphs={structure['num_paragraphs']}")

    write_json(output_root / STRUCTURE, {"documents": structures})
    save_checkpoint(
        output_root,
        "03_build_structure",
        fingerprint=fingerprint,
        outputs=output_paths,
        extra={"documents": len(structures)},
    )
    print(f"\n完成：documents={len(structures)}")


if __name__ == "__main__":
    main()
