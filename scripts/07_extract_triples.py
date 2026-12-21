#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import traceback
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""
07 从证据句抽取三元组 mention。

本版优化目标：
    - 让 LLM 只做“从证据文本抽取三元组”的工作；
    - evidence_uid / doc_id / chunk_id / keypoint_id / triple_id 等组装全部由程序完成；
    - 小 chunk 整体请求，大 chunk 自动拆成小批；
    - 同一 chunk 内证据句文本完全相同但 keypoint 不同：LLM 只抽一次，程序复制到各自 evidence_uid；
    - 失败批次写入失败记录；
    - 成功 evidence 写入断点记录，支持 --resume；
    - 失败后可自动降级为单证据重试，也可用 --rerun-failed --degraded 手动降级重跑；
    - 日志不输出证据句原文，只输出 text_chars / prompt_chars / 数量等信息。

输出：
    OUTPUT_ROOT/07_triple_mentions.jsonl
    OUTPUT_ROOT/_compat/all_triple_mentions.jsonl

日志/断点：
    OUTPUT_ROOT/_logs/07_extract_triples.log
    OUTPUT_ROOT/_logs/07_extract_triples_success.jsonl
    OUTPUT_ROOT/_logs/07_extract_triples_failures.jsonl

调试文件：
    如果加 --save-debug，会保存每次 LLM 请求的 prompt 和 response 到：
    OUTPUT_ROOT/_debug/07_triples/
"""

from kg_clean import config as cfg
from kg_clean.id_utils import fact_key, triple_uid
from kg_clean.io_utils import compact_text, read_json, read_jsonl, write_json, write_jsonl
from kg_clean.llm_client import chat_json
from kg_clean.extraction_profile import active_profile, cn_numeral
from kg_clean.output_paths import CHUNKS, DOCUMENTS, EVIDENCE, TRIPLE_MENTIONS, copy_to_compat


_PROFILE = active_profile()

SYSTEM_PROMPT = f"你是{_PROFILE.triple_system_role}。只输出严格 JSON，不要解释。"

QUALIFIER_KEYS = list(_PROFILE.qualifier_fields)

# 07 的输出文件是全局共享的 append-only JSONL；并发写必须串行化，避免行交错。
_IO_LOCK = threading.Lock()


# ============================================================
# 日志工具
# ============================================================

class Logger:
    def __init__(self, log_path: Path, quiet: bool = False, append: bool = False):
        self.log_path = log_path
        self.quiet = quiet
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if not append:
            self.log_path.write_text("", encoding="utf-8")

    def log(self, msg: str) -> None:
        text = msg.rstrip()
        if not self.quiet:
            print(text, flush=True)
        with _IO_LOCK:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(text + "\n")

    def section(self, title: str) -> None:
        self.log("\n" + "=" * 80)
        self.log(title)
        self.log("=" * 80)


# ============================================================
# 基础工具
# ============================================================

def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def safe_uid(value: Any) -> str:
    text = compact_text(value)
    return text.replace("/", "_").replace("\\", "_").replace(":", "_") or "unknown"


def short_hash(value: Any, length: int = 12) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:length]


def text_hash(text: str) -> str:
    return hashlib.sha1(compact_text(text).encode("utf-8")).hexdigest()[:16]


def append_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    rows = list(rows)
    if not rows:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    # 一次 write 写完整个 payload，配合 _IO_LOCK 保证多线程下不会交错。
    payload = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows
    )
    with _IO_LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(payload)
    return len(rows)


def remove_jsonl_artifact(path: Path) -> None:
    if path.is_file():
        path.unlink()
    shard_dir = path.with_suffix("") if path.suffix == ".jsonl" else path.with_name(path.name + "_parts")
    if shard_dir.is_dir():
        shutil.rmtree(shard_dir)


def load_jsonl_safe(path: Path) -> List[Dict[str, Any]]:
    if not path.exists() and not path.with_suffix("").exists():
        return []
    try:
        return read_jsonl(path)
    except Exception:
        # 断点文件一般是普通 JSONL，如果 read_jsonl 因分片判断等失败，这里兜底逐行读。
        rows: List[Dict[str, Any]] = []
        if path.is_file():
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            rows.append(obj)
                    except Exception:
                        continue
        return rows


def normalize_qualifiers(value: Any) -> Dict[str, str]:
    if not isinstance(value, dict):
        value = {}
    return {key: compact_text(value.get(key, "")) for key in QUALIFIER_KEYS}


def normalize_triple_dict(tri: Dict[str, Any]) -> Tuple[str, str, str, Dict[str, str]]:
    s = compact_text(tri.get("s", ""))
    p = compact_text(tri.get("p", ""))
    o = compact_text(tri.get("o", ""))
    q = normalize_qualifiers(tri.get("qualifiers"))
    return s, p, o, q


# ============================================================
# Prompt：LLM 只抽取，不组装 evidence_uid
# ============================================================

def unit_prompt_payload(units: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """只给 LLM extraction_id 和 evidence_text，不给 evidence_uid/doc_id/keypoint_id。"""
    payload = []
    for unit in units:
        payload.append({
            "extraction_id": unit["extraction_id"],
            "evidence_text": unit["evidence_text"],
        })
    return payload


def build_prompt(
    *,
    chunk_uid: str,
    units: List[Dict[str, Any]],
    doc_title: str = "",
    title_path: List[str] | None = None,
) -> str:
    valid_ids = [u["extraction_id"] for u in units]
    payload = unit_prompt_payload(units)
    profile = active_profile()
    qualifiers_json = "\n".join(
        f'            "{f}": "",' for f in profile.qualifier_fields
    ).rstrip(",")

    return f"""
任务：
从给定的证据句中抽取{profile.triple_task_phrase}。

重要原则：
1. 你只负责抽取三元组，不要组装 evidence_uid、doc_id、chunk_id、keypoint_id 或 triple_id。
2. 只能根据 evidence_text 抽取事实；文档标题和标题路径只可用于消歧，不可单独作为事实来源。
3. 每个三元组必须归属到一个 extraction_id。
4. 不允许跨 extraction_id 合并事实。
5. 不要从“{'/'.join(profile.triple_overview_examples)}”等概述型句子中抽三元组。
6. s、p、o 都必须非空。
7. qualifiers 只允许 {'、'.join(profile.qualifier_fields)} {cn_numeral(len(profile.qualifier_fields))}个字段；不确定就填空字符串。
8. 如果某个 extraction_id 没有可抽取三元组，也必须返回该 extraction_id，triples 为空数组。
9. extraction_id 必须从合法列表中选择，不得自造。

合法 extraction_id：
{json.dumps(valid_ids, ensure_ascii=False)}

输出 JSON，必须严格符合下面格式，不要输出 Markdown，不要解释：

{{
  "items": [
    {{
      "extraction_id": "x_xxx",
      "triples": [
        {{
          "s": "主体",
          "p": "关系",
          "o": "客体",
          "qualifiers": {{
{qualifiers_json}
          }}
        }}
      ]
    }}
  ]
}}

文档标题：
{doc_title}

标题路径：
{json.dumps(title_path or [], ensure_ascii=False)}

chunk_uid：
{chunk_uid}

证据句列表：
{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()


# ============================================================
# LLM 返回解析
# ============================================================

def parse_llm_items(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    标准格式：
        {"items": [{"extraction_id": "...", "triples": [...]}]}

    兼容格式：
        {"triples": [{"extraction_id": "...", "s": "...", "p": "...", "o": "..."}]}
    """
    items = data.get("items")
    if isinstance(items, list):
        return [x for x in items if isinstance(x, dict)]

    triples = data.get("triples")
    if isinstance(triples, list):
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for tri in triples:
            if not isinstance(tri, dict):
                continue
            xid = compact_text(tri.get("extraction_id", ""))
            if xid:
                grouped[xid].append(tri)
        return [{"extraction_id": xid, "triples": rows} for xid, rows in grouped.items()]

    return []


def raw_triple_count_from_items(items: List[Dict[str, Any]]) -> int:
    total = 0
    for item in items:
        triples = item.get("triples", [])
        if isinstance(triples, list):
            total += len(triples)
    return total


# ============================================================
# 证据去重与拆批
# ============================================================

def build_extraction_units(evs: List[Dict[str, Any]], processed_evidence_uids: Set[str]) -> List[Dict[str, Any]]:
    """
    同一个 chunk 内，如果多条 evidence 的 text 完全一致，则只构造一个 extraction unit。
    LLM 抽取一次，程序再把同一组三元组复制到这些 source evidence 上。
    """
    grouped: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    for ev in evs:
        ev_uid = compact_text(ev.get("evidence_uid", ""))
        if not ev_uid or ev_uid in processed_evidence_uids:
            continue

        text = compact_text(ev.get("text", ""))
        if not text:
            # 空证据不请求 LLM，后续在主流程里作为 success=0 记录。
            key = f"__empty__::{ev_uid}"
        else:
            key = text_hash(text)

        if key not in grouped:
            grouped[key] = {
                "extraction_id": f"x_{key[:12]}",
                "text_hash": key,
                "evidence_text": text,
                "source_rows": [],
            }
        grouped[key]["source_rows"].append(ev)

    return list(grouped.values())


def prompt_chars_for_units(chunk_uid: str, units: List[Dict[str, Any]], doc_title: str, title_path: List[str]) -> int:
    return len(build_prompt(chunk_uid=chunk_uid, units=units, doc_title=doc_title, title_path=title_path))


def split_units_into_batches(
    *,
    chunk_uid: str,
    units: List[Dict[str, Any]],
    doc_title: str,
    title_path: List[str],
    max_batch_evidences: int,
    max_prompt_chars: int,
) -> List[List[Dict[str, Any]]]:
    if max_batch_evidences <= 0:
        max_batch_evidences = 1
    if max_prompt_chars <= 0:
        max_prompt_chars = 3000

    batches: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []

    for unit in units:
        trial = current + [unit]
        too_many = len(trial) > max_batch_evidences
        too_long = current and prompt_chars_for_units(chunk_uid, trial, doc_title, title_path) > max_prompt_chars

        if current and (too_many or too_long):
            batches.append(current)
            current = [unit]
        else:
            current = trial

        # 单条 evidence 本身过长时，只能单独请求。
        if len(current) == 1:
            one_len = prompt_chars_for_units(chunk_uid, current, doc_title, title_path)
            if one_len > max_prompt_chars:
                batches.append(current)
                current = []

    if current:
        batches.append(current)

    return batches


# ============================================================
# 断点与失败记录
# ============================================================

def load_success_evidence_uids(success_path: Path) -> Set[str]:
    out: Set[str] = set()
    for row in load_jsonl_safe(success_path):
        uid = compact_text(row.get("evidence_uid", ""))
        if uid and row.get("status") == "success":
            out.add(uid)
    return out


def load_failed_evidence_uids(failure_path: Path) -> Set[str]:
    out: Set[str] = set()
    for row in load_jsonl_safe(failure_path):
        for uid in row.get("source_evidence_uids", []) or []:
            uid2 = compact_text(uid)
            if uid2:
                out.add(uid2)
        uid = compact_text(row.get("evidence_uid", ""))
        if uid:
            out.add(uid)
    return out


def success_records_for_unit(unit: Dict[str, Any], triple_count: int, mode: str = "llm") -> List[Dict[str, Any]]:
    rows = []
    for ev in unit.get("source_rows", []):
        rows.append({
            "status": "success",
            "mode": mode,
            "time": now_iso(),
            "chunk_uid": ev.get("chunk_uid"),
            "keypoint_uid": ev.get("keypoint_uid"),
            "evidence_uid": ev.get("evidence_uid"),
            "extraction_id": unit.get("extraction_id"),
            "text_hash": unit.get("text_hash"),
            "triple_count": int(triple_count),
        })
    return rows


def failure_record_for_units(
    *,
    chunk_uid: str,
    batch_id: str,
    units: List[Dict[str, Any]],
    error: str,
    stage: str,
    elapsed: float,
    prompt_chars: int,
    max_tokens: int,
) -> Dict[str, Any]:
    source_uids: List[str] = []
    keypoint_uids: List[str] = []
    for unit in units:
        for ev in unit.get("source_rows", []):
            uid = compact_text(ev.get("evidence_uid", ""))
            if uid:
                source_uids.append(uid)
            kp_uid = compact_text(ev.get("keypoint_uid", ""))
            if kp_uid:
                keypoint_uids.append(kp_uid)

    return {
        "time": now_iso(),
        "stage": stage,
        "chunk_uid": chunk_uid,
        "batch_id": batch_id,
        "extraction_ids": [u.get("extraction_id") for u in units],
        "source_evidence_uids": sorted(set(source_uids)),
        "keypoint_uids": sorted(set(keypoint_uids)),
        "unit_count": len(units),
        "prompt_chars": prompt_chars,
        "max_tokens": max_tokens,
        "elapsed_seconds": round(elapsed, 3),
        "error": error,
    }


# ============================================================
# LLM 调用与程序组装
# ============================================================

def call_llm_for_units(
    *,
    chunk_uid: str,
    batch_id: str,
    units: List[Dict[str, Any]],
    doc_title: str,
    title_path: List[str],
    logger: Logger,
    max_tokens: int,
    save_debug: bool,
    debug_dir: Path,
) -> Tuple[bool, Dict[str, Any], str, float, int]:
    prompt = build_prompt(chunk_uid=chunk_uid, units=units, doc_title=doc_title, title_path=title_path)
    prompt_chars = len(prompt)

    logger.log(
        f"[LLM] chunk_uid={chunk_uid} batch_id={batch_id} "
        f"units={len(units)} source_evidences={sum(len(u.get('source_rows', [])) for u in units)} "
        f"prompt_chars={prompt_chars} max_tokens={max_tokens}"
    )

    start = time.time()
    try:
        data = chat_json(SYSTEM_PROMPT, prompt, max_tokens=max_tokens, temperature=0)
        elapsed = time.time() - start
        if not isinstance(data, dict):
            return False, {}, "LLM 返回不是 JSON object", elapsed, prompt_chars

        items = parse_llm_items(data)
        raw_count = raw_triple_count_from_items(items)
        logger.log(
            f"[LLM-OK] chunk_uid={chunk_uid} batch_id={batch_id} "
            f"elapsed={elapsed:.2f}s items={len(items)} raw_triples={raw_count}"
        )

        if save_debug:
            debug_dir.mkdir(parents=True, exist_ok=True)
            write_json(debug_dir / f"07_prompt_{safe_uid(chunk_uid)}_{safe_uid(batch_id)}.json", {
                "chunk_uid": chunk_uid,
                "batch_id": batch_id,
                "prompt": prompt,
                "response": data,
                "elapsed_seconds": elapsed,
            })

        return True, data, "", elapsed, prompt_chars

    except Exception as exc:
        elapsed = time.time() - start
        err = str(exc)
        logger.log(
            f"[LLM-FAIL] chunk_uid={chunk_uid} batch_id={batch_id} "
            f"elapsed={elapsed:.2f}s error={err}"
        )

        if save_debug:
            debug_dir.mkdir(parents=True, exist_ok=True)
            write_json(debug_dir / f"07_prompt_failed_{safe_uid(chunk_uid)}_{safe_uid(batch_id)}.json", {
                "chunk_uid": chunk_uid,
                "batch_id": batch_id,
                "prompt": prompt,
                "error": err,
                "traceback": traceback.format_exc(),
                "elapsed_seconds": elapsed,
            })

        return False, {}, err, elapsed, prompt_chars


def items_to_mentions_and_success(
    *,
    items: List[Dict[str, Any]],
    units: List[Dict[str, Any]],
    next_triple_idx_by_ev: Dict[str, int],
    logger: Logger,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    将 LLM 的 extraction_id 级抽取结果组装为 evidence_uid 级 triple mention。
    返回：mentions, success_records, missing_units
    """
    unit_by_xid = {compact_text(u.get("extraction_id", "")): u for u in units}
    valid_xids = set(unit_by_xid.keys())
    seen_xids: Set[str] = set()

    mentions: List[Dict[str, Any]] = []
    success_records: List[Dict[str, Any]] = []

    for item in items:
        xid = compact_text(item.get("extraction_id", ""))
        if not xid:
            logger.log("[SKIP] LLM item 缺少 extraction_id")
            continue
        if xid not in valid_xids:
            logger.log(f"[SKIP] LLM 返回非法 extraction_id={xid}")
            continue

        seen_xids.add(xid)
        unit = unit_by_xid[xid]
        triples = item.get("triples", [])
        if not isinstance(triples, list):
            logger.log(f"[SKIP] extraction_id={xid} triples 不是数组")
            triples = []

        # 单个 extraction unit 内去重，避免模型重复返回同一个事实。
        normalized_triples: List[Tuple[str, str, str, Dict[str, str]]] = []
        seen_fact_keys: Set[str] = set()
        for tri in triples:
            if not isinstance(tri, dict):
                logger.log(f"[SKIP] extraction_id={xid} triple 不是 object")
                continue
            s, p, o, q = normalize_triple_dict(tri)
            if not (s and p and o):
                logger.log(f"[SKIP] extraction_id={xid} 三元组字段为空：s={s!r}, p={p!r}, o={o!r}")
                continue
            fk = fact_key(s, p, o, q)
            if fk in seen_fact_keys:
                continue
            seen_fact_keys.add(fk)
            normalized_triples.append((s, p, o, q))

        # 同一条文本可能对应多个 evidence_uid；程序复制三元组并分别生成 triple_uid。
        for ev in unit.get("source_rows", []):
            ev_uid = compact_text(ev.get("evidence_uid", ""))
            if not ev_uid:
                continue

            for s, p, o, q in normalized_triples:
                next_triple_idx_by_ev[ev_uid] += 1
                local_triple_id = next_triple_idx_by_ev[ev_uid]
                uid = triple_uid(
                    ev["doc_id"],
                    ev["chunk_id"],
                    ev["keypoint_id"],
                    ev["evidence_id"],
                    local_triple_id,
                )
                mentions.append({
                    "doc_id": ev["doc_id"],
                    "chunk_id": ev["chunk_id"],
                    "chunk_uid": ev["chunk_uid"],
                    "keypoint_id": ev["keypoint_id"],
                    "keypoint_uid": ev["keypoint_uid"],
                    "evidence_id": ev["evidence_id"],
                    "evidence_uid": ev["evidence_uid"],
                    "triple_id": local_triple_id,
                    "triple_uid": uid,
                    "s": s,
                    "p": p,
                    "o": o,
                    "qualifiers": q,
                    "raw_fact_key": fact_key(s, p, o, q),
                    "extraction_id": xid,
                    "source_text_hash": unit.get("text_hash", ""),
                    "source_duplicate_evidence_count": len(unit.get("source_rows", [])),
                })

        success_records.extend(success_records_for_unit(unit, len(normalized_triples), mode="llm"))

    missing_units = [u for u in units if compact_text(u.get("extraction_id", "")) not in seen_xids]
    return mentions, success_records, missing_units


def process_batch(
    *,
    chunk_uid: str,
    batch_id: str,
    units: List[Dict[str, Any]],
    doc_title: str,
    title_path: List[str],
    logger: Logger,
    max_tokens: int,
    save_debug: bool,
    debug_dir: Path,
    success_path: Path,
    failure_path: Path,
    out_path: Path,
    next_triple_idx_by_ev: Dict[str, int],
    strict: bool,
    fallback_on_fail: bool,
    fallback_max_tokens: int,
) -> Tuple[int, int, int]:
    """返回：valid_mentions, success_evidence_records, failure_records"""
    ok, data, err, elapsed, prompt_chars = call_llm_for_units(
        chunk_uid=chunk_uid,
        batch_id=batch_id,
        units=units,
        doc_title=doc_title,
        title_path=title_path,
        logger=logger,
        max_tokens=max_tokens,
        save_debug=save_debug,
        debug_dir=debug_dir,
    )

    if not ok:
        # 大批失败时，自动降级为单条 evidence 逐个重试。
        if fallback_on_fail and len(units) > 1:
            logger.log(
                f"[FALLBACK] chunk_uid={chunk_uid} batch_id={batch_id} "
                f"split_to_single_units={len(units)} fallback_max_tokens={fallback_max_tokens}"
            )
            total_m = total_s = total_f = 0
            for i, unit in enumerate(units, start=1):
                m, s, f = process_batch(
                    chunk_uid=chunk_uid,
                    batch_id=f"{batch_id}.single{i}",
                    units=[unit],
                    doc_title=doc_title,
                    title_path=title_path,
                    logger=logger,
                    max_tokens=fallback_max_tokens,
                    save_debug=save_debug,
                    debug_dir=debug_dir,
                    success_path=success_path,
                    failure_path=failure_path,
                    out_path=out_path,
                    next_triple_idx_by_ev=next_triple_idx_by_ev,
                    strict=strict,
                    fallback_on_fail=False,
                    fallback_max_tokens=fallback_max_tokens,
                )
                total_m += m
                total_s += s
                total_f += f
            return total_m, total_s, total_f

        rec = failure_record_for_units(
            chunk_uid=chunk_uid,
            batch_id=batch_id,
            units=units,
            error=err,
            stage="llm_request_failed",
            elapsed=elapsed,
            prompt_chars=prompt_chars,
            max_tokens=max_tokens,
        )
        append_jsonl(failure_path, [rec])
        logger.log(f"[BATCH-FAILED] chunk_uid={chunk_uid} batch_id={batch_id} failure_record={failure_path}")
        if strict:
            raise RuntimeError(err)
        return 0, 0, 1

    items = parse_llm_items(data)
    mentions, success_records, missing_units = items_to_mentions_and_success(
        items=items,
        units=units,
        next_triple_idx_by_ev=next_triple_idx_by_ev,
        logger=logger,
    )

    failure_count = 0
    if missing_units:
        # 如果批量请求漏掉某些 extraction_id，则对漏掉的 unit 自动单条重试。
        if fallback_on_fail and len(units) > 1:
            logger.log(
                f"[FALLBACK-MISSING] chunk_uid={chunk_uid} batch_id={batch_id} "
                f"missing_units={len(missing_units)} retry_single=True"
            )
            extra_mentions = 0
            extra_success = 0
            for i, unit in enumerate(missing_units, start=1):
                m, s, f = process_batch(
                    chunk_uid=chunk_uid,
                    batch_id=f"{batch_id}.missing{i}",
                    units=[unit],
                    doc_title=doc_title,
                    title_path=title_path,
                    logger=logger,
                    max_tokens=fallback_max_tokens,
                    save_debug=save_debug,
                    debug_dir=debug_dir,
                    success_path=success_path,
                    failure_path=failure_path,
                    out_path=out_path,
                    next_triple_idx_by_ev=next_triple_idx_by_ev,
                    strict=strict,
                    fallback_on_fail=False,
                    fallback_max_tokens=fallback_max_tokens,
                )
                # 上面的单条重试会自己落盘；这里同时累计返回数量，保证 summary 准确。
                extra_mentions += m
                extra_success += s
                failure_count += f
        else:
            rec = failure_record_for_units(
                chunk_uid=chunk_uid,
                batch_id=batch_id,
                units=missing_units,
                error="LLM response missing extraction_id items",
                stage="llm_missing_items",
                elapsed=elapsed,
                prompt_chars=prompt_chars,
                max_tokens=max_tokens,
            )
            append_jsonl(failure_path, [rec])
            failure_count += 1

    append_jsonl(out_path, mentions)
    append_jsonl(success_path, success_records)

    # missing_units 的单条 fallback 已经在递归调用里落盘，
    # 这里通过局部变量是否存在来把数量计入本批次 summary。
    extra_mentions_count = locals().get("extra_mentions", 0)
    extra_success_count = locals().get("extra_success", 0)
    logger.log(
        f"[BATCH-DONE] chunk_uid={chunk_uid} batch_id={batch_id} "
        f"mentions={len(mentions) + extra_mentions_count} "
        f"success_evidences={len(success_records) + extra_success_count} "
        f"missing_units={len(missing_units)}"
    )
    return len(mentions) + extra_mentions_count, len(success_records) + extra_success_count, failure_count


# ============================================================
# 最终去重、重排 triple_id
# ============================================================

def existing_next_triple_idx_by_ev(mentions: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = defaultdict(int)
    for row in mentions:
        uid = compact_text(row.get("evidence_uid", ""))
        if not uid:
            continue
        try:
            tid = int(row.get("triple_id") or 0)
        except Exception:
            tid = 0
        counts[uid] = max(counts[uid], tid)
    return counts


def dedup_and_reindex_mentions(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按 evidence_uid + raw_fact_key 去重，并重新生成每条 evidence 内的 triple_id/triple_uid。"""
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen: Set[Tuple[str, str]] = set()

    for row in rows:
        ev_uid = compact_text(row.get("evidence_uid", ""))
        if not ev_uid:
            continue
        q = normalize_qualifiers(row.get("qualifiers"))
        fk = compact_text(row.get("raw_fact_key", "")) or fact_key(row.get("s", ""), row.get("p", ""), row.get("o", ""), q)
        key = (ev_uid, fk)
        if key in seen:
            continue
        seen.add(key)
        row2 = dict(row)
        row2["qualifiers"] = q
        row2["raw_fact_key"] = fk
        grouped[ev_uid].append(row2)

    out: List[Dict[str, Any]] = []
    for ev_uid in sorted(grouped.keys(), key=lambda x: [int(p) if p.isdigit() else p for p in x.split("_")]):
        for idx, row in enumerate(grouped[ev_uid], start=1):
            row["triple_id"] = idx
            row["triple_uid"] = triple_uid(
                row["doc_id"],
                row["chunk_id"],
                row["keypoint_id"],
                row["evidence_id"],
                idx,
            )
            out.append(row)
    return out


# ============================================================
# 主流程
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=str(cfg.OUTPUT_ROOT))
    parser.add_argument("--mock", action="store_true", help="验证流程用：输出空 triples，不调用 LLM")
    parser.add_argument("--quiet", action="store_true", help="不在控制台打印日志，只写入日志文件")
    parser.add_argument("--strict", action="store_true", help="LLM 失败时直接中断；默认不中断，记录失败并继续")
    parser.add_argument("--save-debug", action="store_true", help="保存每次 LLM prompt 和 response")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 个 chunk，用于调试")
    parser.add_argument("--chunk-uid", type=str, default="", help="只处理指定 chunk_uid，用于调试")
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("KG_LLM_WORKERS", "6")),
        help="并发线程数，默认 6（KG_LLM_WORKERS 可覆盖）；1 = 串行",
    )

    parser.add_argument("--resume", action="store_true", help="读取成功断点，跳过已成功 evidence")
    parser.add_argument("--force", action="store_true", help="清空 07 输出、成功断点和失败记录后重跑")
    parser.add_argument("--rerun-failed", action="store_true", help="只重跑失败记录中的 evidence")
    parser.add_argument("--degraded", action="store_true", help="降级模式：强制单证据请求，适合重跑失败项")

    parser.add_argument("--max-tokens", type=int, default=4096, help="LLM 输出 token 上限，建议 1024～2048")
    parser.add_argument("--fallback-max-tokens", type=int, default=1024, help="批量失败后单条重试的 max_tokens")
    parser.add_argument("--max-batch-evidences", type=int, default=6, help="每次 LLM 请求最多包含多少条去重后的证据句")
    parser.add_argument("--max-prompt-chars", type=int, default=3500, help="每次 LLM 请求 prompt 字符数软上限")
    parser.add_argument("--no-fallback-on-fail", action="store_true", help="关闭批量失败后的自动单条降级重试")

    args = parser.parse_args()

    output_root = Path(args.output).expanduser().resolve()
    log_dir = output_root / "_logs"
    log_path = log_dir / "07_extract_triples.log"
    success_path = log_dir / "07_extract_triples_success.jsonl"
    failure_path = log_dir / "07_extract_triples_failures.jsonl"
    debug_dir = output_root / "_debug" / "07_triples"
    out_path = output_root / TRIPLE_MENTIONS

    logger = Logger(log_path, quiet=args.quiet, append=args.resume and not args.force)

    if args.degraded:
        args.max_batch_evidences = 1
        args.max_prompt_chars = min(args.max_prompt_chars, 2200)
        args.max_tokens = min(args.max_tokens, args.fallback_max_tokens)

    fallback_on_fail = not args.no_fallback_on_fail

    logger.section("07_extract_triples.py start")
    logger.log(f"[CONFIG] output_root={output_root}")
    logger.log(f"[CONFIG] mock={args.mock}")
    logger.log(f"[CONFIG] strict={args.strict}")
    logger.log(f"[CONFIG] save_debug={args.save_debug}")
    logger.log(f"[CONFIG] resume={args.resume}")
    logger.log(f"[CONFIG] force={args.force}")
    logger.log(f"[CONFIG] rerun_failed={args.rerun_failed}")
    logger.log(f"[CONFIG] degraded={args.degraded}")
    logger.log(f"[CONFIG] max_tokens={args.max_tokens}")
    logger.log(f"[CONFIG] fallback_max_tokens={args.fallback_max_tokens}")
    logger.log(f"[CONFIG] max_batch_evidences={args.max_batch_evidences}")
    logger.log(f"[CONFIG] max_prompt_chars={args.max_prompt_chars}")
    logger.log(f"[CONFIG] fallback_on_fail={fallback_on_fail}")
    logger.log(f"[CONFIG] workers={max(1, args.workers)}")

    if args.force:
        logger.log("[FORCE] clear previous 07 outputs/checkpoints/failures")
        remove_jsonl_artifact(out_path)
        remove_jsonl_artifact(success_path)
        remove_jsonl_artifact(failure_path)
        compat_out = output_root / "_compat" / "all_triple_mentions.jsonl"
        remove_jsonl_artifact(compat_out)
    elif not args.resume:
        # 保持旧脚本默认“从头跑并覆盖”的语义。
        logger.log("[RESET] resume=False, clear previous 07 outputs/checkpoints/failures")
        remove_jsonl_artifact(out_path)
        remove_jsonl_artifact(success_path)
        remove_jsonl_artifact(failure_path)

    evidence_rows = read_jsonl(output_root / EVIDENCE)
    documents = read_json(output_root / DOCUMENTS, default=[])
    chunks = read_jsonl(output_root / CHUNKS)

    logger.log(f"[LOAD] evidence_rows={len(evidence_rows)}")
    logger.log(f"[LOAD] documents={len(documents)}")
    logger.log(f"[LOAD] chunks={len(chunks)}")

    doc_title_by_id = {
        int(d["doc_id"]): d.get("doc_title", "")
        for d in documents
        if d.get("doc_id") is not None
    }
    chunk_by_uid = {str(c.get("chunk_uid")): c for c in chunks if c.get("chunk_uid")}

    processed_evidence_uids: Set[str] = set()
    if args.resume:
        processed_evidence_uids = load_success_evidence_uids(success_path)
        logger.log(f"[RESUME] loaded success evidence={len(processed_evidence_uids)} from {success_path}")

    failed_filter: Set[str] = set()
    if args.rerun_failed:
        failed_filter = load_failed_evidence_uids(failure_path)
        logger.log(f"[RERUN-FAILED] loaded failed evidence={len(failed_filter)} from {failure_path}")
        if not failed_filter:
            logger.log("[RERUN-FAILED] no failed evidence found; nothing to do")

    existing_mentions = load_jsonl_safe(out_path) if args.resume else []
    next_triple_idx_by_ev = existing_next_triple_idx_by_ev(existing_mentions)
    if args.resume and not processed_evidence_uids and existing_mentions:
        # 兼容旧版本没有 success checkpoint 的情况：
        # 只能根据已有 triple mentions 推断“有三元组的 evidence 已处理过”。
        inferred = {compact_text(r.get("evidence_uid", "")) for r in existing_mentions if compact_text(r.get("evidence_uid", ""))}
        processed_evidence_uids.update(inferred)
        logger.log(f"[RESUME] success checkpoint empty; inferred processed evidence from mentions={len(inferred)}")
    logger.log(f"[RESUME] existing_mentions={len(existing_mentions)} existing_evidence_with_triples={len(next_triple_idx_by_ev)}")

    evidence_by_chunk_uid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    skipped_processed = 0
    skipped_not_failed = 0
    skipped_no_chunk_uid = 0

    for ev in evidence_rows:
        ev_uid = compact_text(ev.get("evidence_uid", ""))
        if args.resume and ev_uid and ev_uid in processed_evidence_uids:
            skipped_processed += 1
            continue
        if args.rerun_failed and ev_uid not in failed_filter:
            skipped_not_failed += 1
            continue

        chunk_uid = compact_text(ev.get("chunk_uid", ""))
        if not chunk_uid:
            skipped_no_chunk_uid += 1
            continue
        evidence_by_chunk_uid[chunk_uid].append(ev)

    chunk_items = list(evidence_by_chunk_uid.items())
    if args.chunk_uid:
        chunk_items = [(uid, rows) for uid, rows in chunk_items if uid == args.chunk_uid]
    if args.limit and args.limit > 0:
        chunk_items = chunk_items[:args.limit]

    logger.log(f"[FILTER] skipped_processed={skipped_processed}")
    logger.log(f"[FILTER] skipped_not_failed={skipped_not_failed}")
    logger.log(f"[FILTER] skipped_no_chunk_uid={skipped_no_chunk_uid}")
    logger.log(f"[GROUP] pending_chunk_count={len(chunk_items)}")

    total_mentions = 0
    total_success_records = 0
    total_failure_records = 0
    total_units = 0
    total_duplicate_saved = 0
    start_all = time.time()

    def process_chunk(item: Tuple[int, str, List[Dict[str, Any]]]) -> Tuple[int, int, int, int, int]:
        """处理单个 chunk，返回 (mentions, success, failures, units, duplicate_saved)。

        chunk 之间完全独立：evidence_uid 唯一、next_triple_idx_by_ev 的键不重叠，
        因此可以安全并发；共享 JSONL 与日志的写入已由 _IO_LOCK 串行化。
        """
        chunk_index, chunk_uid, evs = item
        c_mentions = 0
        c_success = 0
        c_failures = 0

        logger.section(f"[CHUNK {chunk_index}/{len(chunk_items)}] chunk_uid={chunk_uid}")
        logger.log(f"[CHUNK] source_evidence_count={len(evs)}")

        chunk = chunk_by_uid.get(str(chunk_uid), {})
        doc_id = int(evs[0].get("doc_id") or 0)
        doc_title = doc_title_by_id.get(doc_id, "")
        title_path = chunk.get("title_path", [])
        if not isinstance(title_path, list):
            title_path = []

        logger.log(f"[CHUNK] doc_id={doc_id}")
        logger.log(f"[CHUNK] doc_title={doc_title}")
        logger.log(f"[CHUNK] title_path={' > '.join(str(x) for x in title_path)}")

        for ev in evs:
            logger.log(
                f"[EVIDENCE] evidence_uid={ev.get('evidence_uid')} "
                f"keypoint_uid={ev.get('keypoint_uid')} "
                f"event_type={ev.get('event_type_name')} "
                f"text_chars={len(compact_text(ev.get('text', '')))}"
            )

        chunk_start = time.time()
        units = build_extraction_units(evs, processed_evidence_uids=set())
        empty_units = [u for u in units if not compact_text(u.get("evidence_text", ""))]
        non_empty_units = [u for u in units if compact_text(u.get("evidence_text", ""))]

        duplicate_saved = len(evs) - sum(len(u.get("source_rows", [])) > 0 for u in units)

        logger.log(
            f"[DEDUP] source_evidences={len(evs)} unique_text_units={len(units)} "
            f"non_empty_units={len(non_empty_units)} empty_units={len(empty_units)} "
            f"duplicate_llm_calls_saved={max(0, duplicate_saved)}"
        )

        # 空文本 evidence 不请求 LLM，直接记录成功 0 triples。
        if empty_units:
            empty_success: List[Dict[str, Any]] = []
            for unit in empty_units:
                empty_success.extend(success_records_for_unit(unit, 0, mode="empty_text"))
            append_jsonl(success_path, empty_success)
            c_success += len(empty_success)
            logger.log(f"[EMPTY] success_records={len(empty_success)} no_llm=True")

        if args.mock:
            mock_success: List[Dict[str, Any]] = []
            for unit in non_empty_units:
                mock_success.extend(success_records_for_unit(unit, 0, mode="mock"))
            append_jsonl(success_path, mock_success)
            c_success += len(mock_success)
            logger.log(f"[MOCK] skip LLM success_records={len(mock_success)}")
        else:
            batches = split_units_into_batches(
                chunk_uid=chunk_uid,
                units=non_empty_units,
                doc_title=doc_title,
                title_path=title_path,
                max_batch_evidences=args.max_batch_evidences,
                max_prompt_chars=args.max_prompt_chars,
            )
            logger.log(f"[BATCH] chunk_uid={chunk_uid} batch_count={len(batches)}")

            for batch_idx, batch_units in enumerate(batches, start=1):
                batch_id = f"b{batch_idx:03d}"
                m, s, f = process_batch(
                    chunk_uid=chunk_uid,
                    batch_id=batch_id,
                    units=batch_units,
                    doc_title=doc_title,
                    title_path=title_path,
                    logger=logger,
                    max_tokens=args.max_tokens,
                    save_debug=args.save_debug,
                    debug_dir=debug_dir,
                    success_path=success_path,
                    failure_path=failure_path,
                    out_path=out_path,
                    next_triple_idx_by_ev=next_triple_idx_by_ev,
                    strict=args.strict,
                    fallback_on_fail=fallback_on_fail,
                    fallback_max_tokens=args.fallback_max_tokens,
                )
                c_mentions += m
                c_success += s
                c_failures += f

        elapsed = time.time() - chunk_start
        logger.log(
            f"[CHUNK-DONE] chunk_uid={chunk_uid} elapsed={elapsed:.2f}s "
            f"new_mentions={c_mentions} success_records={c_success} failures={c_failures}"
        )
        return c_mentions, c_success, c_failures, len(units), max(0, duplicate_saved)

    workers = max(1, args.workers)
    enumerated_items = [(idx, uid, evs) for idx, (uid, evs) in enumerate(chunk_items, start=1)]
    if workers == 1:
        logger.log(f"[WORKERS] 串行处理 {len(enumerated_items)} 个 chunk")
        for m, s, f, u, d in (process_chunk(item) for item in enumerated_items):
            total_mentions += m
            total_success_records += s
            total_failure_records += f
            total_units += u
            total_duplicate_saved += d
    else:
        logger.log(f"[WORKERS] 并发处理 {len(enumerated_items)} 个 chunk，workers={workers}")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # map 保序返回；chunk 之间无依赖，顺序只影响日志观感。
            for m, s, f, u, d in pool.map(process_chunk, enumerated_items):
                total_mentions += m
                total_success_records += s
                total_failure_records += f
                total_units += u
                total_duplicate_saved += d

    # 最终清理：去重并重排每条 evidence 内 triple_id，保证断点/重跑后的输出干净。
    final_mentions = dedup_and_reindex_mentions(load_jsonl_safe(out_path))
    write_jsonl(out_path, final_mentions)
    copy_to_compat(out_path, output_root, "all_triple_mentions.jsonl")

    elapsed_all = time.time() - start_all
    logger.section("07_extract_triples.py done")
    logger.log(f"[SAVE] {out_path}")
    logger.log(f"[SAVE] {output_root / '_compat' / 'all_triple_mentions.jsonl'}")
    logger.log(f"[CHECKPOINT] success={success_path}")
    logger.log(f"[CHECKPOINT] failures={failure_path}")
    logger.log(f"[SUMMARY] pending_chunks={len(chunk_items)}")
    logger.log(f"[SUMMARY] evidence_total={len(evidence_rows)}")
    logger.log(f"[SUMMARY] units_total={total_units}")
    logger.log(f"[SUMMARY] duplicate_llm_calls_saved={total_duplicate_saved}")
    logger.log(f"[SUMMARY] new_mentions_before_final_dedup={total_mentions}")
    logger.log(f"[SUMMARY] final_valid_triple_mentions={len(final_mentions)}")
    logger.log(f"[SUMMARY] success_records_added={total_success_records}")
    logger.log(f"[SUMMARY] failure_records_added={total_failure_records}")
    logger.log(f"[SUMMARY] elapsed={elapsed_all:.2f}s")
    logger.log(f"[LOG] {log_path}")


if __name__ == "__main__":
    main()
