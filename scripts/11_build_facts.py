#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""
11 应用归一化替换表，生成事实 facts。

输入：
    OUTPUT_ROOT/07_triple_mentions.jsonl
    OUTPUT_ROOT/10_normalization_result/10_*_replace_map.json

输出：
    OUTPUT_ROOT/11_facts.jsonl
    OUTPUT_ROOT/11_triple_mentions_normalized.jsonl
    OUTPUT_ROOT/_compat/all_facts.jsonl
"""

from kg_clean import config as cfg
from kg_clean.checkpoint import compute_fingerprint, is_up_to_date, save_checkpoint
from kg_clean.id_utils import fact_key, normalize_lookup, normalize_relation, ordered_qualifier_fields
from kg_clean.io_utils import compact_text, read_json, read_jsonl, unique_strings, write_jsonl
from kg_clean.output_paths import EVIDENCE, FACTS, NORMALIZATION_RESULT_DIR, TRIPLE_MENTIONS, TRIPLE_MENTIONS_NORMALIZED, copy_to_compat


CATEGORY_MAP_FILES = {
    "entities": "10_entities_replace_map.json",
    "relations": "10_relations_replace_map.json",
    "locations": "10_locations_replace_map.json",
    "times": "10_times_replace_map.json",
    "crops": "10_crops_replace_map.json",
    "diseases": "10_diseases_replace_map.json",
}


def load_replace_maps(normalization_dir: Path) -> Dict[str, Dict[str, str]]:
    maps: Dict[str, Dict[str, str]] = {}
    for name, filename in CATEGORY_MAP_FILES.items():
        path = normalization_dir / filename
        if not path.exists():
            maps[name] = {}
            continue
        data = read_json(path, default={})
        mp = data.get("global_replace_map", data.get("replace_map", data))
        if not isinstance(mp, dict):
            mp = {}
        maps[name] = {compact_text(k): compact_text(v) for k, v in mp.items() if compact_text(k) and compact_text(v)}
    return maps


# 时间槽位确定性后置规则：裸 4 位年份统一写成「YYYY年」。
# 语料里同一槽位混用「2015」与「2021年」两种写法（裸年份 196 个 Fact / 带年 115 个），
# 统一为带「年」的形式，避免 time 值里裸数字与数值型取值混淆。
# 只改独立的 4 位年份（后面不是「年」，也不是小数或更长数字的一部分）：
#   「2015」            -> 「2015年」
#   「2015-2023年」    -> 「2015年-2023年」
#   「2021年7月下旬至9月」 保持不变
_BARE_YEAR_RE = re.compile(r"(?<![\d.])(\d{4})(?!年)(?![\d.])")


def normalize_time_value(value: Any) -> str:
    text = compact_text(value)
    if not text:
        return text
    return _BARE_YEAR_RE.sub(r"\1年", text)


def rep(value: Any, mp: Dict[str, str]) -> str:
    # 查找键必须与 08/09/10 生成替换表时的规范化规则一致（normalize_lookup），
    # 否则含连接符的键（24-28℃、2015-2023年 等）永远匹配不上。
    text = normalize_lookup(value)
    seen = set()
    while text in mp and text not in seen:
        seen.add(text)
        text = normalize_lookup(mp[text])
    return text


def normalize_mention(row: Dict[str, Any], maps: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    q = row.get("qualifiers") or {}
    if not isinstance(q, dict):
        q = {}

    s_norm = rep(row.get("s"), maps["entities"])
    p_norm = rep(normalize_relation(row.get("p")), maps["relations"])
    o_norm = rep(row.get("o"), maps["entities"])
    # 字段顺序与取值都跟随当前 profile；profile 之外的额外字段原样保留。
    qualifiers_norm: Dict[str, str] = {}
    for field in ordered_qualifier_fields(q):
        value = rep(q.get(field, ""), maps.get(f"{field}s", {}))
        if field == "time":
            value = normalize_time_value(value)
        qualifiers_norm[field] = value

    out = dict(row)
    out.update({
        "s_norm": s_norm,
        "p_norm": p_norm,
        "o_norm": o_norm,
        "qualifiers_norm": qualifiers_norm,
        "normalized_fact_key": fact_key(s_norm, p_norm, o_norm, qualifiers_norm),
    })
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=str(cfg.OUTPUT_ROOT))
    parser.add_argument("--force", action="store_true", help="忽略断点，强制重算")
    args = parser.parse_args()

    output_root = Path(args.output).expanduser().resolve()

    # ---- 断点：输入指纹一致且输出完整时直接跳过 ----
    map_paths = [output_root / NORMALIZATION_RESULT_DIR / fn for fn in CATEGORY_MAP_FILES.values()]
    input_paths = [output_root / TRIPLE_MENTIONS, output_root / EVIDENCE, *map_paths]
    output_paths = [output_root / FACTS, output_root / TRIPLE_MENTIONS_NORMALIZED]
    fingerprint = compute_fingerprint(input_paths)
    if not args.force and is_up_to_date(
        output_root, "11_build_facts", fingerprint=fingerprint, outputs=output_paths
    ):
        print("[SKIP] 11 输入未变化且输出完整，跳过（--force 可强制重算）")
        return

    rows = read_jsonl(output_root / TRIPLE_MENTIONS)
    evidence_rows = read_jsonl(output_root / EVIDENCE)
    evidence_text_by_uid = {str(ev.get("evidence_uid")): ev.get("text", "") for ev in evidence_rows if ev.get("evidence_uid")}
    maps = load_replace_maps(output_root / NORMALIZATION_RESULT_DIR)

    normalized = [normalize_mention(r, maps) for r in rows]
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in normalized:
        if row.get("s_norm") and row.get("p_norm") and row.get("o_norm"):
            grouped[row["normalized_fact_key"]].append(row)

    facts: List[Dict[str, Any]] = []
    for fact_id, key in enumerate(sorted(grouped.keys()), start=1):
        group = grouped[key]
        first = group[0]
        q = first.get("qualifiers_norm") or {}
        evidence_texts = unique_strings(evidence_text_by_uid.get(str(x.get("evidence_uid")), "") for x in group)

        facts.append({
            "fact_id": fact_id,
            "fact_key": key,
            "s": first["s_norm"],
            "p": first["p_norm"],
            "o": first["o_norm"],
            "qualifiers": q,
            "source_triple_uids": unique_strings(x.get("triple_uid") for x in group),
            "source_evidence_uids": unique_strings(x.get("evidence_uid") for x in group),
            "source_keypoint_uids": unique_strings(x.get("keypoint_uid") for x in group),
            "source_chunk_uids": unique_strings(x.get("chunk_uid") for x in group),
            "source_doc_ids": sorted({int(x["doc_id"]) for x in group if x.get("doc_id") is not None}),
            "evidence_texts": evidence_texts,
            "source_count": len(group),
        })

    facts_path = output_root / FACTS
    write_jsonl(facts_path, facts)
    write_jsonl(output_root / TRIPLE_MENTIONS_NORMALIZED, normalized)
    copy_to_compat(facts_path, output_root, "all_facts.jsonl")

    save_checkpoint(
        output_root,
        "11_build_facts",
        fingerprint=fingerprint,
        outputs=output_paths,
        extra={"triple_mentions": len(rows), "facts": len(facts)},
    )
    print(f"[OK] triple_mentions={len(rows)} facts={len(facts)}")
    print(f"输出：{facts_path}")


if __name__ == "__main__":
    main()
