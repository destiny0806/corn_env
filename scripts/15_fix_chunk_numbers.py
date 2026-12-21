#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""15 定点修复 04_chunks 正文里 MinerU 丢小数点的数字（方案 B）。

问题
----
``04_chunks.jsonl`` 的 ``content`` 直接来自 MinerU 原始抽取，存在
``82 7%``（应为 82.7%）、``1 387 25万亩``（应为 1387.25 万亩）、
``3×1 0^{-4}``（应为 3×10^-4）这类"小数点丢失 / 数字被空格拆开"的坏形态。
``06_evidence`` 及其下游（07 三元组、11 facts、12 向量）此前已修复，
只有 chunk 正文没修，导致 Milvus ``source=chunk`` 向量与检索上下文仍带坏数字。

做法
----
替换表由「修复后的证据句」对齐推导，并逐条用源 PDF 原文复核，产物见
``03_dataset/_manual/chunk_number_fixes_20261003.json``。
本脚本只做定点替换：不重新切分、不改字号、不触碰任何框架机制。

- 每条替换都校验 ``content[start:end] == bad``，不一致即刻终止且不写入；
- 从右向左应用，避免偏移错位；
- 幂等：已经是 ``good`` 的条目计为「已应用」，重复运行安全；
- 断点：``_checkpoints/15_fix_chunk_numbers.json`` 记录替换表与目标文件指纹，
  输入未变化时默认跳过（``--force`` 可强制重跑）。

用法
----
    python scripts/15_fix_chunk_numbers.py --dry-run
    python scripts/15_fix_chunk_numbers.py
    python scripts/15_fix_chunk_numbers.py --force
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kg_clean import config as cfg
from kg_clean.io_utils import read_jsonl, write_jsonl
from kg_clean.output_paths import CHUNKS

DIGIT_GAP = re.compile(r"\d\s\d")


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="定点修复 04_chunks 正文坏数字")
    parser.add_argument("--output", type=str, default=str(cfg.OUTPUT_ROOT))
    parser.add_argument("--plan", type=str, default=None, help="替换表 JSON 路径")
    parser.add_argument("--dry-run", action="store_true", help="只统计与校验，不写入")
    parser.add_argument("--force", action="store_true", help="忽略断点，强制重跑")
    args = parser.parse_args()

    output_root = Path(args.output).expanduser().resolve()
    chunks_path = output_root / CHUNKS
    plan_path = (
        Path(args.plan).expanduser().resolve()
        if args.plan
        else output_root / "_manual" / "chunk_number_fixes_20261003.json"
    )
    ckpt_path = output_root / "_checkpoints" / "15_fix_chunk_numbers.json"

    if not chunks_path.is_file():
        raise SystemExit(f"[FATAL] 找不到 {chunks_path}")
    if not plan_path.is_file():
        raise SystemExit(f"[FATAL] 找不到替换表 {plan_path}")

    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    plan: Dict[str, List[Dict[str, Any]]] = payload["plan"]
    plan_sha = hashlib.sha1(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    before_sha = sha1_file(chunks_path)

    checkpoint: Dict[str, Any] = {}
    if ckpt_path.is_file():
        try:
            checkpoint = json.loads(ckpt_path.read_text(encoding="utf-8"))
        except Exception:
            checkpoint = {}
    if (
        not args.force
        and not args.dry_run
        and checkpoint.get("plan_sha1") == plan_sha
        and checkpoint.get("after_sha1") == before_sha
    ):
        print("[SKIP] 15 已应用且输入未变化，跳过（--force 可强制重跑）")
        return

    rows = read_jsonl(chunks_path)
    by_uid = {r["chunk_uid"]: r for r in rows}

    missing = [uid for uid in plan if uid not in by_uid]
    if missing:
        raise SystemExit(f"[FATAL] 替换表引用了不存在的 chunk_uid：{missing[:5]}")

    total = sum(len(v) for v in plan.values())
    applied = already = 0
    mismatched: List[str] = []
    samples: List[str] = []
    before_gaps = {uid: len(DIGIT_GAP.findall(by_uid[uid].get("content", ""))) for uid in plan}

    for uid in sorted(plan):
        row = by_uid[uid]
        content = row.get("content", "")
        origin = content
        for edit in sorted(plan[uid], key=lambda e: -e["start"]):
            start, end = int(edit["start"]), int(edit["end"])
            bad, good = edit["bad"], edit["good"]
            current = content[start:end]
            if current == bad:
                content = content[:start] + good + content[end:]
                applied += 1
            elif current == good:
                already += 1
            else:
                mismatched.append(f"{uid}[{start}:{end}] 期望 {bad!r}，实际 {current!r}")
        row["content"] = content
        if content != origin and len(samples) < 3:
            pos = min(int(e["start"]) for e in plan[uid])
            samples.append(
                f"  {uid} 前: {origin[max(0, pos - 20):pos + 30]!r}\n"
                f"  {uid} 后: {content[max(0, pos - 20):pos + 30]!r}"
            )

    if mismatched:
        print("[FATAL] 以下条目与当前正文不匹配，未做任何写入：")
        for line in mismatched[:40]:
            print("   ", line)
        raise SystemExit(1)

    remain_before = sum(before_gaps.values())
    remain_after = sum(
        len(DIGIT_GAP.findall(by_uid[uid].get("content", ""))) for uid in plan
    )

    print(f"[plan] {plan_path}")
    print(f"[plan] chunks={len(plan)} edits={total} 本次应用={applied} 之前已应用={already}")
    print(f"[check] 55 个 chunk 内「数字 空格 数字」残留：修复前 {remain_before} → 修复后 {remain_after}")
    for line in samples:
        print("[sample]\n" + line)

    if args.dry_run:
        print("[dry-run] 未写入任何文件")
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = chunks_path.with_name(f"{chunks_path.name}.bak_before_chunknumfix_{stamp}")
    shutil.copy2(chunks_path, backup)
    write_jsonl(chunks_path, rows)
    after_sha = sha1_file(chunks_path)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text(
        json.dumps(
            {
                "step": "15_fix_chunk_numbers",
                "plan": str(plan_path),
                "plan_sha1": plan_sha,
                "before_sha1": before_sha,
                "after_sha1": after_sha,
                "chunks": len(plan),
                "edits": total,
                "applied": applied,
                "already": already,
                "backup": str(backup),
                "applied_at": stamp,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"[OK] 已写回 {chunks_path}")
    print(f"[OK] 备份 {backup}")
    print("[NEXT] python scripts/12_build_vector_inputs.py --force")
    print("[NEXT] python scripts/13_import_neo4j_clear_then_import.py")
    print("[NEXT] python scripts/14_import_vector_items_to_milvus.py --recreate")


if __name__ == "__main__":
    main()
