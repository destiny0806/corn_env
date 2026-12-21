#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""
05 抽取粗粒度知识点。

输出：
    OUTPUT_ROOT/05_keypoints.jsonl

说明：
    不再单独保存 chunk_summary/source_chunk_content 等重复字段。
    需要原文时，由 chunk_uid 回连 04_chunks.jsonl。
"""

from kg_clean import config as cfg
from kg_clean.checkpoint import CHECKPOINT_DIR, ResultCache
from kg_clean.id_utils import keypoint_uid
from kg_clean.io_utils import compact_text, read_jsonl, write_jsonl
from kg_clean.llm_client import chat_json
from kg_clean.extraction_profile import active_profile
from kg_clean.output_paths import CHUNKS, KEYPOINTS
from kg_clean.page_utils import copy_page_fields


_PROFILE = active_profile()

SYSTEM_PROMPT = f"你是{_PROFILE.keypoint_system_role}。只输出严格 JSON，不要解释。"


def event_types_text() -> str:
    return "\n".join(f'{x["id"]}. {x["name"]}：{x["description"]}' for x in _PROFILE.event_types)


def chunk_llm_input(chunk: Dict[str, Any]) -> str:
    title_path = chunk.get("title_path") or []
    return f"【标题路径】{' > '.join(title_path)}\n【章节】{chunk.get('title', '')}\n【正文】{chunk.get('content', '')}".strip()


def build_prompt(chunk: Dict[str, Any]) -> str:
    profile = active_profile()
    return f"""
你是{profile.keypoint_body_role}。

请根据给定文本块完成“粗粒度知识点抽取”。

你必须先判断该文本块是否值得抽取：
1. 如果文本块不是正文知识内容，或者与{'、'.join(profile.knowledge_scope)}等无关，则不要抽取知识点。
2. 以下内容通常不需要抽取：{'、'.join(profile.noise_types)}。
3. {'、'.join(profile.extractable_sections)}中如果包含明确的{profile.chunk_domain_phrase}，可以抽取。
4. 不要根据常识补充文本中没有出现的信息。

如果不需要抽取，请严格返回：
{{
  "chunk_summary": "",
  "coarse_keypoints": []
}}

如果需要抽取，请完成：
1. 为整个文本块生成一句话 chunk_summary，用于概括文本块核心内容。
2. 抽取文本块中的粗粒度知识点 coarse_keypoints。
3. 每个知识点必须是文本中明确表达的一项相对完整的知识，不要过细，也不要把多个无关事实混在一起。
4. 每个知识点必须包含：
   - summary：知识点摘要
   - event_type_id：事件类型 ID
   - event_type_name：事件类型名称
5. event_type_id 和 event_type_name 必须从下方事件类型中选择，不得自造。
6. 如果一个文本块包含多个方面的知识，可以抽取多个 coarse_keypoints。
7. 如果无法确定事件类型，使用“{profile.fallback_event_type_name()}”。

事件类型：
{event_types_text()}

输出格式必须是严格 JSON，不要输出解释文字，不要使用 Markdown 代码块：

{{
  "chunk_summary": "一句话概括文本块核心内容",
  "coarse_keypoints": [
    {{
      "summary": "粗粒度知识点摘要",
      "event_type_id": {profile.keypoint_example_event_type['id']},
      "event_type_name": "{profile.keypoint_example_event_type['name']}"
    }}
  ]
}}

文档标题：
{chunk.get("doc_title")}
标题路径：
{json.dumps(chunk.get("title_path"), ensure_ascii=False)}
文本块：
{chunk_llm_input(chunk)}
""".strip()


def mock_result(chunk: Dict[str, Any]) -> Dict[str, Any]:
    text = compact_text(chunk.get("content", ""))
    summary = text[:120] + ("..." if len(text) > 120 else "")
    return {
        "chunk_summary": summary,
        "coarse_keypoints": [
            {
                "summary": summary,
                "event_type_id": _PROFILE.fallback_event_type["id"],
                "event_type_name": _PROFILE.fallback_event_type_name(),
            }
        ] if summary else []
    }


def extract_one_chunk(chunk: Dict[str, Any], *, mock: bool, strict: bool) -> Dict[str, Any]:
    """处理单个 chunk：LLM 抽取 -> 展开 keypoints。

    chunk 之间互相独立，llm_client 使用线程独立 Session，可安全并发。
    """
    try:
        data = mock_result(chunk) if mock else chat_json(SYSTEM_PROMPT, build_prompt(chunk), max_tokens=4096)
    except Exception as exc:  # noqa: BLE001
        if strict:
            raise
        return {"chunk_uid": chunk.get("chunk_uid", ""), "items": [], "error": f"{type(exc).__name__}: {exc}"}

    raw_kps = data.get("coarse_keypoints", [])
    if not isinstance(raw_kps, list):
        raw_kps = []

    items: List[Dict[str, Any]] = []
    for i, kp in enumerate(raw_kps, start=1):
        if not isinstance(kp, dict):
            continue
        uid = keypoint_uid(chunk["doc_id"], chunk["chunk_id"], i)
        item = {
            "doc_id": chunk["doc_id"],
            "chunk_id": chunk["chunk_id"],
            "chunk_uid": chunk["chunk_uid"],
            "keypoint_id": i,
            "keypoint_uid": uid,
            "summary": compact_text(kp.get("summary", "")),
            "event_type_id": int(kp.get("event_type_id") or 7),
            "event_type_name": compact_text(kp.get("event_type_name", "其他")),
            **copy_page_fields(chunk),
        }
        if item["summary"]:
            items.append(item)

    return {"chunk_uid": chunk.get("chunk_uid", ""), "items": items, "error": None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=str(cfg.OUTPUT_ROOT))
    parser.add_argument("--mock", action="store_true", help="验证流程用：不调用 LLM")
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.getenv("KG_LLM_WORKERS", "6")),
        help="并发线程数，默认 6（KG_LLM_WORKERS 可覆盖）；1 = 串行。",
    )
    parser.add_argument("--strict", action="store_true", help="单个 chunk 失败时直接中断（默认记录失败并继续）。")
    parser.add_argument("--force", action="store_true", help="清空断点后从头重跑（默认断点续跑）")
    args = parser.parse_args()

    output_root = Path(args.output).expanduser().resolve()
    chunks = read_jsonl(output_root / CHUNKS)

    workers = max(1, int(args.workers))
    print(f"[INFO] chunks={len(chunks)} 并发={workers} mock={args.mock}", flush=True)

    # 断点：逐 chunk 保存抽取结果；失败的 chunk 不写入断点，下次重跑。
    cache = ResultCache(output_root / CHECKPOINT_DIR / "05_keypoints_partial.jsonl")
    if args.force and cache.done_count():
        cache.clear()
        print("[FORCE] 已清空 05 断点", flush=True)

    pending = [c for c in chunks if not cache.has(c.get("chunk_uid", ""))]
    if cache.done_count():
        print(f"[RESUME] 断点载入：已完成 {cache.done_count()} 个 chunk，本次待处理 {len(pending)} 个", flush=True)

    failures: List[Dict[str, Any]] = []

    def report(result: Dict[str, Any]) -> None:
        cache.add(result)
        if result["error"]:
            failures.append(result)
            print(f"[WARN] chunk_uid={result['chunk_uid']} 失败：{result['error']}", flush=True)
        else:
            print(f"[OK] chunk_uid={result['chunk_uid']} keypoints={len(result['items'])}", flush=True)

    if workers == 1:
        for chunk in pending:
            report(extract_one_chunk(chunk, mock=args.mock, strict=args.strict))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # map 保序返回，输出顺序与串行一致。
            for result in pool.map(lambda c: extract_one_chunk(c, mock=args.mock, strict=args.strict), pending):
                report(result)

    # 按输入 chunks 顺序组装最终结果（断点里的历史结果一并复用）。
    all_keypoints: List[Dict[str, Any]] = []
    for chunk in chunks:
        cached = cache.get(chunk.get("chunk_uid", ""))
        if cached:
            all_keypoints.extend([
                {**item, **copy_page_fields(chunk)}
                for item in cached["items"]
            ])

    write_jsonl(output_root / KEYPOINTS, all_keypoints)
    failed_path = output_root / "05_failed_chunks.jsonl"
    if failures:
        write_jsonl(failed_path, failures)
    elif failed_path.exists():
        failed_path.unlink()
    print(f"\n完成：keypoints={len(all_keypoints)} 失败={len(failures)} 断点已存 {cache.done_count()} 条")


if __name__ == "__main__":
    main()
