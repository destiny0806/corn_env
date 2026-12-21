#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""
08 准备实体、关系、属性归一化候选。

输入：
    OUTPUT_ROOT/07_triple_mentions.jsonl

输出：
    OUTPUT_ROOT/08_normalization_inputs/08_entities.txt
    OUTPUT_ROOT/08_normalization_inputs/08_relations.txt
    OUTPUT_ROOT/08_normalization_inputs/08_locations.txt
    OUTPUT_ROOT/08_normalization_inputs/08_times.txt
    OUTPUT_ROOT/08_normalization_inputs/08_crops.txt
    OUTPUT_ROOT/08_normalization_inputs/08_diseases.txt
    OUTPUT_ROOT/08_normalization_inputs/08_normalization_input_report.json
"""

from kg_clean import config as cfg
from kg_clean.checkpoint import compute_fingerprint, is_up_to_date, save_checkpoint
from kg_clean.io_utils import compact_text, ensure_dir, read_jsonl, write_json
from kg_clean.normalization_rules import is_time_like, normalize_word
from kg_clean.output_paths import NORMALIZATION_INPUT_DIR, TRIPLE_MENTIONS


CATEGORIES = ["entities", "relations", "locations", "times", "crops", "diseases"]


def add(counter: Counter, value: Any) -> None:
    text = compact_text(value)
    if not text:
        return
    # 规则规范化（全角->半角、范围连接符统一、上标单位统一）后再计数：
    # 规范化后相同的词条在这里就直接合并了，不必占用聚类与 LLM 调用。
    counter[normalize_word(text)] += 1


def write_counter_txt(path: Path, counter: Counter) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = sorted(counter.keys())
    path.write_text("\n".join(values) + ("\n" if values else ""), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=str(cfg.OUTPUT_ROOT))
    parser.add_argument("--force", action="store_true", help="忽略断点，强制重算")
    args = parser.parse_args()

    output_root = Path(args.output).expanduser().resolve()
    input_path = output_root / TRIPLE_MENTIONS
    out_dir = output_root / NORMALIZATION_INPUT_DIR
    ensure_dir(out_dir)

    # ---- 断点：输入指纹一致且输出完整时直接跳过 ----
    # 只把「已存在且非空」的 txt 计入必需输出，避免空类别导致永远无法跳过。
    input_paths = [input_path]
    output_paths = [
        p for p in (out_dir / f"08_{name}.txt" for name in CATEGORIES) if p.exists()
    ] + [out_dir / "08_normalization_input_report.json"]
    fingerprint = compute_fingerprint(input_paths)
    if not args.force and is_up_to_date(
        output_root, "08_prepare_normalization_inputs", fingerprint=fingerprint, outputs=output_paths
    ):
        print("[SKIP] 08 输入未变化且输出完整，跳过（--force 可强制重算）")
        return

    rows = read_jsonl(input_path)
    counters = {name: Counter() for name in CATEGORIES}

    for row in rows:
        add(counters["entities"], row.get("s"))
        add(counters["entities"], row.get("o"))
        add(counters["relations"], row.get("p"))
        q = row.get("qualifiers") or {}
        if not isinstance(q, dict):
            q = {}
        add(counters["locations"], q.get("location"))
        add(counters["times"], q.get("time"))
        add(counters["crops"], q.get("crop"))
        add(counters["diseases"], q.get("disease"))

    # entities 里的时间型词条并入 times：2015年（原本落在 entities）与 2015（times）
    # 只有落在同一类别，才可能被聚到同一簇并交给 LLM 判定合并。
    time_like_moved = 0
    for word, count in list(counters["entities"].items()):
        if is_time_like(word):
            counters["times"][word] += count
            del counters["entities"][word]
            time_like_moved += 1
    if time_like_moved:
        print(f"[INFO] entities 中 {time_like_moved} 个时间型词条已并入 times")

    report = {
        "source_file": str(input_path),
        "normalization_rules": "kg_clean.normalization_rules.normalize_word",
        "entities_time_like_moved_to_times": time_like_moved,
        "categories": {},
    }
    for name, counter in counters.items():
        filename = f"08_{name}.txt"
        write_counter_txt(out_dir / filename, counter)
        report["categories"][name] = {
            "filename": filename,
            "unique": len(counter),
            "total": sum(counter.values()),
        }
        print(f"[OK] {name}: unique={len(counter)} total={sum(counter.values())}")

    write_json(out_dir / "08_normalization_input_report.json", report)
    save_checkpoint(
        output_root,
        "08_prepare_normalization_inputs",
        fingerprint=fingerprint,
        outputs=output_paths,
        extra={"categories": {k: v["unique"] for k, v in report["categories"].items()}},
    )


if __name__ == "__main__":
    main()
