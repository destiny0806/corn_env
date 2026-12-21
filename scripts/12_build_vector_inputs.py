#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""
12 构建向量库输入文件。

输出：
    OUTPUT_ROOT/12_vector_items.jsonl
    OUTPUT_ROOT/_compat/vector_items.jsonl

包含：
- chunk::{doc_id}_{chunk_id}
- keypoint::{doc_id}_{chunk_id}_{keypoint_id}
- evidence::{doc_id}_{chunk_id}_{keypoint_id}_{evidence_id}
"""

from kg_clean import config as cfg
from kg_clean.checkpoint import compute_fingerprint, is_up_to_date, save_checkpoint
from kg_clean.io_utils import read_jsonl, write_jsonl
from kg_clean.output_paths import CHUNKS, EVIDENCE, KEYPOINTS, VECTOR_ITEMS, copy_to_compat
from kg_clean.page_utils import copy_page_fields


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=str(cfg.OUTPUT_ROOT))
    parser.add_argument("--force", action="store_true", help="忽略断点，强制重算")
    args = parser.parse_args()

    output_root = Path(args.output).expanduser().resolve()

    # ---- 断点：输入指纹一致且输出完整时直接跳过 ----
    input_paths = [output_root / CHUNKS, output_root / KEYPOINTS, output_root / EVIDENCE]
    output_paths = [output_root / VECTOR_ITEMS]
    fingerprint = compute_fingerprint(input_paths)
    if not args.force and is_up_to_date(
        output_root, "12_build_vector_inputs", fingerprint=fingerprint, outputs=output_paths
    ):
        print("[SKIP] 12 输入未变化且输出完整，跳过（--force 可强制重算）")
        return

    items: List[Dict[str, Any]] = []

    for c in read_jsonl(output_root / CHUNKS):
        uid = c["chunk_uid"]
        items.append({
            "id": f"chunk::{uid}",
            "type": "chunk",
            "text": c.get("content", ""),
            "metadata": {
                "doc_id": c["doc_id"],
                "chunk_id": c["chunk_id"],
                "chunk_uid": uid,
                "doc_title": c.get("doc_title"),
                "title": c.get("title", ""),
                "title_path": c.get("title_path", []),
                **copy_page_fields(c),
            },
        })

    for kp in read_jsonl(output_root / KEYPOINTS):
        uid = kp["keypoint_uid"]
        items.append({
            "id": f"keypoint::{uid}",
            "type": "keypoint",
            "text": kp.get("summary", ""),
            "metadata": {
                "doc_id": kp["doc_id"],
                "chunk_id": kp["chunk_id"],
                "chunk_uid": kp["chunk_uid"],
                "keypoint_id": kp["keypoint_id"],
                "keypoint_uid": uid,
                "event_type_id": kp.get("event_type_id"),
                "event_type_name": kp.get("event_type_name"),
                **copy_page_fields(kp),
            },
        })

    for ev in read_jsonl(output_root / EVIDENCE):
        uid = ev["evidence_uid"]
        items.append({
            "id": f"evidence::{uid}",
            "type": "evidence",
            "text": ev.get("text", ""),
            "metadata": {
                "doc_id": ev["doc_id"],
                "chunk_id": ev["chunk_id"],
                "chunk_uid": ev["chunk_uid"],
                "keypoint_id": ev["keypoint_id"],
                "keypoint_uid": ev["keypoint_uid"],
                "evidence_id": ev["evidence_id"],
                "evidence_uid": uid,
                "event_type_id": ev.get("event_type_id"),
                "event_type_name": ev.get("event_type_name"),
                **copy_page_fields(ev),
            },
        })

    out_path = output_root / VECTOR_ITEMS
    write_jsonl(out_path, items)
    copy_to_compat(out_path, output_root, "vector_items.jsonl")
    save_checkpoint(
        output_root,
        "12_build_vector_inputs",
        fingerprint=fingerprint,
        outputs=output_paths,
        extra={"vector_items": len(items)},
    )
    print(f"[OK] vector_items={len(items)}")
    print(f"输出：{out_path}")


if __name__ == "__main__":
    main()
