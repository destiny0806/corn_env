#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""构建「图连通证据补全」索引：chunk -> 实体 id 列表 + 实体 idf。

输入是 07 阶段产出的 ``11_facts.jsonl``（每条 fact 带 ``s`` / ``o`` 与
``source_chunk_uids``）。输出是一份 JSON，供在线融合出口的
``online/agentic_retrieval/graph_coverage.py`` 加载。

用法::

    python scripts/agentic_retrieval/12_build_graph_coverage_index.py \
        --facts ./data/knowledge_base/11_facts.jsonl \
        --out   ./data/graph_index.json

不调用任何大模型，纯确定性构建。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from online.agentic_retrieval.graph_coverage import build_index, normalize_entity  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建图连通证据补全索引")
    parser.add_argument("--facts", required=True, help="11_facts.jsonl 路径")
    parser.add_argument("--out", required=True, help="输出 JSON 路径")
    parser.add_argument("--min-entity-len", type=int, default=2, help="实体最小长度（归一化后）")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    facts_path = Path(args.facts).expanduser().resolve()
    if not facts_path.exists():
        print(f"[ERROR] facts 文件不存在: {facts_path}", file=sys.stderr)
        return 2

    print(f"[1/2] 读取 facts: {facts_path}")
    payload = build_index(facts_path, min_entity_len=max(1, int(args.min_entity_len)))

    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    meta = payload["meta"]
    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f"[2/2] 已写出: {out_path}  ({size_mb:.1f} MB)")
    print(f"      chunks={meta['num_chunks']}  entities={meta['num_entities']}")
    sample = next(iter(payload["chunks"]), None)
    if sample:
        ids = payload["chunks"][sample]
        names = [payload["entities"][i] for i in ids[:5]]
        print(f"      样例 chunk {sample}: {names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
