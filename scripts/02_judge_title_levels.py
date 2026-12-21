#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""
02 判断标题层级。

输出：
    OUTPUT_ROOT/02_title_levels.jsonl
    
先读取 01_documents.json
再读取 01_blocks.jsonl
按 doc_id 把 blocks 分组
对每篇文档，找出 is_title=True 的标题块
把这一篇文章的所有标题块一次性发给大模型
让大模型返回这些标题的层级
"""

from kg_clean import config as cfg
from kg_clean.checkpoint import CHECKPOINT_DIR, ResultCache
from kg_clean.io_utils import read_json, read_jsonl, write_jsonl
from kg_clean.llm_client import chat_json
from kg_clean.output_paths import BLOCKS, DOCUMENTS, TITLE_LEVELS
from kg_clean.text_utils import guess_title_level


SYSTEM_PROMPT = "你是文档结构识别助手。只输出严格 JSON，不要解释。"


def build_prompt(titles: List[Dict[str, Any]]) -> str:
    rows = "\n".join(
        f'{i + 1}. block_id={x["block_id"]}, text={json.dumps(x["text"], ensure_ascii=False)}'
        for i, x in enumerate(titles)
    )
    return f"""
请结合文章整体内容，判断以下标题块的层级 title_level。
规则：
- 一级标题 title_level=1
- 二级标题 title_level=2
- 三级标题 title_level=3
- 四级及以下 title_level从4开始递增
- 如果看起来不是标题，is_title=false
- 不要创造 block_id

输出 JSON：
{{
  "title_levels": [
    {{"block_id": 1, "is_title": true, "title_level": 1, "confidence": 0.95}}
  ]
}}

标题列表：
{rows}
""".strip()


def rule_levels(titles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "doc_id": int(x["doc_id"]),
            "block_id": int(x["block_id"]),
            "is_title": True,
            "title_level": guess_title_level(x["text"]),
            "confidence": 0.60,
            "method": "rule",
        }
        for x in titles
    ]


def judge_one_doc(doc: Dict[str, Any], blocks_by_doc: Dict[int, List[Dict[str, Any]]], rule_only: bool) -> Dict[str, Any]:
    """处理单篇文档：取标题块 -> 一次 LLM 调用 -> 归一化层级。

    每篇文档互相独立，且 llm_client 使用线程独立的 requests.Session、
    全局路由有锁保护，因此该函数可安全地多线程并发调用。
    """
    doc_id = int(doc["doc_id"])
    titles = [b for b in blocks_by_doc.get(doc_id, []) if b.get("is_title")]

    if not titles:
        levels: List[Dict[str, Any]] = []
        error = None
    elif rule_only or not cfg.KG_API_KEY:
        levels = rule_levels(titles)
        error = None
    else:
        try:
            data = chat_json(SYSTEM_PROMPT, build_prompt(titles), max_tokens=4096)
            raw = data.get("title_levels", [])
            by_id: Dict[int, Dict[str, Any]] = {}
            for item in raw:
                if not isinstance(item, dict):
                    continue
                block_id = int(item.get("block_id"))
                title_text = next((x.get("text", "") for x in titles if int(x["block_id"]) == block_id), "")
                by_id[block_id] = {
                    "doc_id": doc_id,
                    "block_id": block_id,
                    "is_title": bool(item.get("is_title", True)),
                    "title_level": int(item.get("title_level") or guess_title_level(title_text)),
                    "confidence": float(item.get("confidence", 0.8)),
                    "method": "llm",
                }
            levels = [by_id.get(int(title["block_id"]), rule_levels([title])[0]) for title in titles]
            error = None
        except Exception as exc:
            print(f"[WARN] doc_id={doc_id} LLM 失败，使用规则：{exc}", flush=True)
            levels = rule_levels(titles)
            # 记录错误：断点续跑时这篇文档会被视为未完成并重试。
            error = f"{type(exc).__name__}: {exc}"

    return {"doc_id": doc_id, "titles": len(titles), "levels": levels, "error": error}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=str(cfg.OUTPUT_ROOT))
    parser.add_argument("--rule-only", action="store_true", help="只用规则，不调用 LLM")
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.getenv("KG_LLM_WORKERS", "6")),
        help="并发线程数，默认 6（KG_LLM_WORKERS 可覆盖）；1 = 串行。",
    )
    parser.add_argument("--force", action="store_true", help="清空断点后从头重跑（默认断点续跑）")
    args = parser.parse_args()

    output_root = Path(args.output).expanduser().resolve()
    documents = read_json(output_root / DOCUMENTS)
    blocks = read_jsonl(output_root / BLOCKS)

    blocks_by_doc: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for block in blocks:
        blocks_by_doc[int(block["doc_id"])].append(block)

    workers = max(1, int(args.workers))
    print(f"[INFO] 文档数={len(documents)} 并发={workers}", flush=True)

    # 断点：逐文档保存判定结果；LLM 失败（降级为规则）的文档不写入断点，下次重跑。
    cache = ResultCache(output_root / CHECKPOINT_DIR / "02_title_levels_partial.jsonl", key_field="doc_id")
    if args.force and cache.done_count():
        cache.clear()
        print("[FORCE] 已清空 02 断点", flush=True)

    pending = [d for d in documents if not cache.has(d.get("doc_id"))]
    if cache.done_count():
        print(f"[RESUME] 断点载入：已完成 {cache.done_count()} 篇文档，本次待处理 {len(pending)} 篇", flush=True)

    def report(result: Dict[str, Any]) -> None:
        # 结果按输入顺序返回，打印保持与串行一致。
        cache.add(result)
        print(f"[OK] doc_id={result['doc_id']} titles={result['titles']} levels={len(result['levels'])}", flush=True)

    if workers == 1:
        for doc in pending:
            report(judge_one_doc(doc, blocks_by_doc, args.rule_only))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # executor.map 保序返回，保证输出顺序与串行完全一致。
            for result in pool.map(lambda d: judge_one_doc(d, blocks_by_doc, args.rule_only), pending):
                report(result)

    # 按输入文档顺序组装最终结果（断点里的历史结果一并复用）。
    all_levels: List[Dict[str, Any]] = []
    for doc in documents:
        cached = cache.get(doc.get("doc_id"))
        if cached:
            all_levels.extend(cached["levels"])

    write_jsonl(output_root / TITLE_LEVELS, all_levels)
    print(f"\n完成：title_levels={len(all_levels)} 断点已存 {cache.done_count()} 篇")


if __name__ == "__main__":
    main()
