#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""
06 为每个粗粒度知识点抽取证据句。

优化点：
1. 按 chunk_uid 批量请求 LLM，而不是每个 keypoint 请求一次。
2. 同一个 chunk 下的多个 keypoint 共用同一批候选句。
3. LLM 返回异常时不会中断整个流程，会降级为空证据或 mock 兜底。
4. 输出仍保持：
    OUTPUT_ROOT/06_evidence.jsonl
    OUTPUT_ROOT/_compat/all_evidence.jsonl
"""

from kg_clean import config as cfg
from kg_clean.checkpoint import CHECKPOINT_DIR, ResultCache
from kg_clean.id_utils import evidence_uid
from kg_clean.io_utils import compact_text, ensure_dir, read_jsonl, write_jsonl, write_text
from kg_clean.llm_client import chat_json
from kg_clean.extraction_profile import active_profile
from kg_clean.output_paths import CHUNKS, EVIDENCE, KEYPOINTS, copy_to_compat
from kg_clean.page_utils import copy_page_fields
from kg_clean.text_utils import split_sentences


_PROFILE = active_profile()

SYSTEM_PROMPT = f"你是{_PROFILE.evidence_system_role}。只输出严格 JSON，不要解释。"


def build_prompt_for_chunk(
    chunk: Dict[str, Any],
    keypoints: List[Dict[str, Any]],
    sentences: List[str],
) -> str:
    kp_text = "\n".join(
        f'{i}. keypoint_uid={kp["keypoint_uid"]}, '
        f'event_type={kp.get("event_type_name", "")}, '
        f'summary={json.dumps(kp.get("summary", ""), ensure_ascii=False)}'
        for i, kp in enumerate(keypoints, start=1)
    )

    sent_text = "\n".join(
        f"{i}. {s}"
        for i, s in enumerate(sentences, start=1)
    )

    profile = active_profile()
    return f"""
你需要从同一个文本块的候选句中，为多个粗粒度知识点选择证据句。

任务：
根据每个 keypoint 的 summary，从候选句中选择能够直接支撑该知识点的原文证据句。

要求：
1. 只能从候选句中选择，不要改写句子。
2. 返回每个 keypoint_uid 对应的 sentence_ids。
3. sentence_ids 必须是候选句编号。
4. 如果某个知识点没有合适证据句，返回空数组。
5. 避免选择“{'”“'.join(profile.evidence_overview_examples)}”这类没有实质知识的目录型、引导型句子。
6. 优先选择包含{'、'.join(profile.evidence_focus)}等信息的句子。
7. 不要输出解释文字，不要使用 Markdown。

输出必须是严格 JSON，格式如下：
{{
  "items": [
    {{
      "keypoint_uid": "1_2_1",
      "sentence_ids": [1, 2]
    }}
  ]
}}

文档标题：
{chunk.get("doc_title", "")}

标题路径：
{json.dumps(chunk.get("title_path", []), ensure_ascii=False)}

粗粒度知识点：
{kp_text}

候选句：
{sent_text}
""".strip()


def mock_select(sentences: List[str]) -> List[int]:
    return list(range(1, min(2, len(sentences)) + 1))


def normalize_selected_ids(value: Any, sentence_count: int, max_per_keypoint: int = 3) -> List[int]:
    if not isinstance(value, list):
        return []

    out: List[int] = []
    seen = set()

    for sid in value:
        try:
            idx = int(sid)
        except Exception:
            continue

        if idx < 1 or idx > sentence_count:
            continue

        if idx not in seen:
            seen.add(idx)
            out.append(idx)

        if len(out) >= max_per_keypoint:
            break

    return out


def call_llm_with_retry(
    chunk: Dict[str, Any],
    keypoints: List[Dict[str, Any]],
    sentences: List[str],
    *,
    max_retries: int = 2,
    sleep_seconds: float = 1.0,
) -> Dict[str, List[int]]:
    """
    返回：
    {
        "1_2_1": [1, 2],
        "1_2_2": [3]
    }
    """
    prompt = build_prompt_for_chunk(chunk, keypoints, sentences)
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            data = chat_json(
                SYSTEM_PROMPT,
                prompt,
                max_tokens=512,
                temperature=0,
            )

            raw_items = data.get("items", [])
            if not isinstance(raw_items, list):
                raw_items = []

            result: Dict[str, List[int]] = {}
            valid_kp_uids = {str(kp["keypoint_uid"]) for kp in keypoints}

            for item in raw_items:
                if not isinstance(item, dict):
                    continue

                kp_uid = str(item.get("keypoint_uid", "")).strip()
                if kp_uid not in valid_kp_uids:
                    continue

                selected = normalize_selected_ids(
                    item.get("sentence_ids", []),
                    sentence_count=len(sentences),
                    max_per_keypoint=3,
                )
                result[kp_uid] = selected

            for kp in keypoints:
                result.setdefault(str(kp["keypoint_uid"]), [])

            return result

        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(sleep_seconds * (attempt + 1))

    raise RuntimeError(f"chunk_uid={chunk.get('chunk_uid')} LLM 证据句抽取失败：{last_exc}") from last_exc


def extract_one_chunk_evidence(
    chunk_uid: str,
    kps: List[Dict[str, Any]],
    chunk: Dict[str, Any],
    *,
    mock: bool,
    max_retries: int,
    fail_empty: bool,
    save_debug: bool,
    output_root: Path,
) -> Dict[str, Any]:
    """处理单个 chunk 的全部 keypoints，返回 evidence 列表。

    chunk 之间互相独立，llm_client 使用线程独立 Session，可安全并发。
    """
    notes: List[str] = []
    if not chunk:
        return {"chunk_uid": chunk_uid, "items": [], "notes": [f"[WARN] chunk_uid={chunk_uid} 找不到 chunk，跳过"], "keypoints": len(kps), "evidence": 0, "error": None}

    sentences = split_sentences(chunk.get("content", ""), lang=_PROFILE.prompt_lang)
    if not sentences:
        return {"chunk_uid": chunk_uid, "items": [], "notes": [f"[WARN] chunk_uid={chunk_uid} 无候选句，跳过"], "keypoints": len(kps), "evidence": 0, "error": None}

    llm_error: str | None = None
    if mock:
        selected_by_kp_uid = {str(kp["keypoint_uid"]): mock_select(sentences) for kp in kps}
    else:
        try:
            selected_by_kp_uid = call_llm_with_retry(chunk, kps, sentences, max_retries=max_retries)
        except Exception as exc:
            # 记录错误：断点续跑时这类 chunk 会被视为未完成并重试。
            llm_error = f"{type(exc).__name__}: {exc}"
            notes.append(f"[WARN] {exc}")
            if save_debug:
                debug_dir = output_root / "_debug" / "06_extract_evidence"
                ensure_dir(debug_dir)
                write_text(debug_dir / f"{chunk_uid}.txt", build_prompt_for_chunk(chunk, kps, sentences))
            if fail_empty:
                selected_by_kp_uid = {str(kp["keypoint_uid"]): [] for kp in kps}
            else:
                raise

    items: List[Dict[str, Any]] = []
    chunk_evidence_count = 0
    for kp in kps:
        kp_uid = str(kp["keypoint_uid"])
        selected = selected_by_kp_uid.get(kp_uid, [])

        evidence_id = 0
        for sid in selected:
            idx = int(sid) - 1
            if idx < 0 or idx >= len(sentences):
                continue

            text = compact_text(sentences[idx])
            if not text:
                continue

            evidence_id += 1
            uid = evidence_uid(kp["doc_id"], kp["chunk_id"], kp["keypoint_id"], evidence_id)
            items.append({
                "doc_id": kp["doc_id"],
                "chunk_id": kp["chunk_id"],
                "chunk_uid": kp["chunk_uid"],
                "keypoint_id": kp["keypoint_id"],
                "keypoint_uid": kp["keypoint_uid"],
                "evidence_id": evidence_id,
                "evidence_uid": uid,
                "sentence_index_in_chunk": idx + 1,
                "text": text,
                "keypoint_summary": kp["summary"],
                "event_type_id": kp.get("event_type_id"),
                "event_type_name": kp.get("event_type_name"),
                **copy_page_fields(chunk),
            })

        chunk_evidence_count += evidence_id
        notes.append(f"[OK] keypoint_uid={kp_uid} evidence={evidence_id}")

    return {"chunk_uid": chunk_uid, "items": items, "notes": notes, "keypoints": len(kps), "evidence": chunk_evidence_count, "error": llm_error}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=str(cfg.OUTPUT_ROOT))
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--fail-empty", action="store_true", help="LLM 失败时该 chunk 返回空证据，不中断流程")
    parser.add_argument("--save-debug", action="store_true", help="保存失败 chunk 的调试信息到 _debug")
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.getenv("KG_LLM_WORKERS", "6")),
        help="并发线程数，默认 6（KG_LLM_WORKERS 可覆盖）；1 = 串行。",
    )
    parser.add_argument("--force", action="store_true", help="清空断点后从头重跑（默认断点续跑）")
    args = parser.parse_args()

    output_root = Path(args.output).expanduser().resolve()
    keypoints = read_jsonl(output_root / KEYPOINTS)
    chunks = read_jsonl(output_root / CHUNKS)

    chunk_by_uid = {
        str(c.get("chunk_uid")): c
        for c in chunks
        if c.get("chunk_uid")
    }

    keypoints_by_chunk_uid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for kp in keypoints:
        chunk_uid = str(kp.get("chunk_uid", "")).strip()
        if chunk_uid:
            keypoints_by_chunk_uid[chunk_uid].append(kp)

    workers = max(1, int(args.workers))
    work_items = list(keypoints_by_chunk_uid.items())
    print(f"[INFO] chunks={len(work_items)} 并发={workers} mock={args.mock}", flush=True)

    def run_one(item: tuple) -> Dict[str, Any]:
        chunk_uid, kps = item
        return extract_one_chunk_evidence(
            chunk_uid,
            kps,
            chunk_by_uid.get(chunk_uid, {}),
            mock=args.mock,
            max_retries=args.max_retries,
            fail_empty=args.fail_empty,
            save_debug=args.save_debug,
            output_root=output_root,
        )

    # 断点：逐 chunk 保存证据抽取结果；LLM 失败的 chunk 不写入断点，下次重跑。
    cache = ResultCache(output_root / CHECKPOINT_DIR / "06_evidence_partial.jsonl")
    if args.force and cache.done_count():
        cache.clear()
        print("[FORCE] 已清空 06 断点", flush=True)

    pending = [item for item in work_items if not cache.has(item[0])]
    if cache.done_count():
        print(f"[RESUME] 断点载入：已完成 {cache.done_count()} 个 chunk，本次待处理 {len(pending)} 个", flush=True)

    def report(result: Dict[str, Any]) -> None:
        cache.add(result)
        for note in result.get("notes", []):
            print(note, flush=True)
        if "evidence" in result:
            print(
                f"[OK] chunk_uid={result['chunk_uid']} keypoints={result['keypoints']} evidence={result['evidence']}",
                flush=True,
            )

    if workers == 1:
        for item in pending:
            report(run_one(item))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # map 保序，输出顺序与串行一致。
            for result in pool.map(run_one, pending):
                report(result)

    # 按输入顺序组装最终结果（断点里的历史结果一并复用）。
    all_evidence: List[Dict[str, Any]] = []
    for chunk_uid, _kps in work_items:
        cached = cache.get(chunk_uid)
        if cached:
            chunk = chunk_by_uid.get(chunk_uid, {})
            all_evidence.extend([
                {**item, **copy_page_fields(chunk)}
                for item in cached["items"]
            ])

    out_path = output_root / EVIDENCE
    write_jsonl(out_path, all_evidence)
    copy_to_compat(out_path, output_root, "all_evidence.jsonl")

    print(f"\n完成：evidence={len(all_evidence)} 断点已存 {cache.done_count()} 条")


if __name__ == "__main__":
    main()
