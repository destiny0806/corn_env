#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

"""
10 让 LLM 判断 HAC 聚类内哪些词可以归一化合并。

输入：
    OUTPUT_ROOT/09_hac_result/09_*_clusters_for_llm.json
    OUTPUT_ROOT/07_triple_mentions.jsonl
    OUTPUT_ROOT/06_evidence.jsonl

输出：
    OUTPUT_ROOT/10_normalization_result/10_entities_replace_map.json
    OUTPUT_ROOT/10_normalization_result/10_relations_replace_map.json
    OUTPUT_ROOT/10_normalization_result/10_locations_replace_map.json
    OUTPUT_ROOT/10_normalization_result/10_llm_normalize_summary.json

断点文件：
    OUTPUT_ROOT/_debug/10_normalization_decisions/10_{name}_llm_decisions.jsonl

断点续跑逻辑：
    - 每个 cluster 成功后立刻追加 status=success 到 decisions jsonl
    - 每个 cluster 失败后追加 status=failed 到 decisions jsonl
    - 第二次运行时读取 decisions jsonl
    - 最新状态为 success 的 cluster 会跳过
    - 最新状态为 failed 或没有记录的 cluster 会重新执行
    - --overwrite 会删除旧 decisions 和 replace_map，全部重跑
"""

import argparse
import functools
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kg_clean import config as cfg
from kg_clean.normalization_rules import normalize_word
from kg_clean.io_utils import compact_text, ensure_dir, read_json, read_jsonl, write_json
from kg_clean.extraction_profile import active_profile
from kg_clean.output_paths import (
    DEBUG_DIR,
    EVIDENCE,
    HAC_RESULT_DIR,
    NORMALIZATION_RESULT_DIR,
    TRIPLE_MENTIONS,
)
from kg_clean.llm_client import chat_json


_PROFILE = active_profile()

SYSTEM_PROMPT = f"""你是{_PROFILE.normalize_system_role}。
你的任务是判断 HAC 聚类中的候选条目哪些可以合并。
你必须结合候选条目的三元组使用语境判断。

合并的唯一标准是「表达含义完全一致」（二者可以互换）。命中以下任一条，一律不得合并：
- 数值、阈值、浓度、剂量、倍数、单位有任何一处不同；
- 部位清单、对象清单、范围清单不同；
- 程度词或限定词不同（如 较强、明显、极易、显著、总、各部位、主要、次要、早期、晚期）；
- 两个词只是上下位、部分-整体、因果、动作-对象等关联关系。

canonical 必须原样取自候选条目，不得增删任何限定语，也不得改写数字或单位。
只输出严格 JSON，不要解释。"""


CATEGORY_TO_MATCH_MODE = {
    "entities": "entity",
    "relations": "relation",
    "locations": "qualifier:location",
    "times": "qualifier:time",
    "crops": "qualifier:crop",
    "diseases": "qualifier:disease",
}


# ---------------------------------------------------------------------------
# 基础文本处理
# ---------------------------------------------------------------------------

def normalize_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\u3000", " ")
    return re.sub(r"\s+", " ", text).strip()


@functools.lru_cache(maxsize=200_000)
def _normalize_for_match_cached(text: str) -> str:
    # 与 08/11 步共用同一套规范化规则，保证 08 写出的候选词条能在 07 三元组里被找到。
    value = normalize_word(text)
    value = value.replace("°C", "℃").replace("∘C", "℃")
    return re.sub(r"\s+", "", value)


def normalize_for_match(value: Any) -> str:
    """匹配用规范化（带缓存），规则与 08/11 步的 normalize_word 保持一致。

    历史问题：这里原来自己实现了一套规则（``~`` -> ``～``、不认 ``-``），而 08 步
    写出的候选词条已经过 normalize_word（``～``/``~``/``—`` 统一成 ``-``、
    ``m2`` -> ``m²``）。两套规则不一致会导致 ``3～5米/秒``（三元组）与
    ``3-5米/秒``（候选词条）匹配不上，词条在 Prompt 里拿不到任何语境，
    只能凭字面相似度让 LLM 猜。

    normalize_word 是逐字符处理，比原实现慢很多，而这里会被
    ``词条数 x 三元组数`` 次调用，因此必须加缓存。
    """
    text = "" if value is None else str(value)
    return _normalize_for_match_cached(text)


def now_text() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# 人工复核否决清单
# ---------------------------------------------------------------------------

MANUAL_VETO_FILENAME = "10_manual_veto.json"


def load_manual_veto(output_root: Path, debug_dir: Path) -> Dict[str, Dict[str, Any]]:
    """读取人工否决清单。

    文件形如::

        {"veto": {"entities": {"24.07": {"canonical": "7月24日", "reason": "..."}}}}

    返回 ``{类别名: {被否决的源词条: 说明}}``。文件不存在时返回空字典。
    否决只影响最终替换表，decisions 仍保留 LLM 的原始判定，便于审计。

    查找顺序：``OUTPUT_ROOT/10_manual_veto.json``（推荐，随产物目录长期保留），
    其次 ``OUTPUT_ROOT/_debug/10_normalization_decisions/10_manual_veto.json``。
    """
    candidates = [
        Path(output_root) / MANUAL_VETO_FILENAME,
        Path(debug_dir) / MANUAL_VETO_FILENAME,
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] 读取人工否决清单失败，已忽略：{path}（{exc}）", flush=True)
        return {}
    raw = data.get("veto") if isinstance(data, dict) else None
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for name, items in raw.items():
        if isinstance(items, dict):
            out[str(name)] = dict(items)
    return out


# ---------------------------------------------------------------------------
# 三元组上下文构造
# ---------------------------------------------------------------------------

def get_qualifiers(triple: Dict[str, Any]) -> Dict[str, Any]:
    q = triple.get("qualifiers")
    return q if isinstance(q, dict) else {}


def get_field_values(triple: Dict[str, Any], mode: str) -> List[str]:
    if mode == "entity":
        return [normalize_text(triple.get("s")), normalize_text(triple.get("o"))]
    if mode == "relation":
        return [normalize_text(triple.get("p"))]
    if mode.startswith("qualifier:"):
        field = mode.split(":", 1)[1]
        return [normalize_text(get_qualifiers(triple).get(field))]
    return []


def values_match(term: str, field_values: Iterable[str], allow_contains: bool = True) -> bool:
    t = normalize_for_match(term)
    if not t:
        return False

    vals = [normalize_for_match(v) for v in field_values if normalize_for_match(v)]
    if not vals:
        return False

    if any(t == v for v in vals):
        return True

    return allow_contains and any(
        len(t) >= 2 and len(v) >= 2 and (t in v or v in t)
        for v in vals
    )


def hydrate_triples_with_evidence(
    triples: List[Dict[str, Any]],
    evidence_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    evidence_by_uid = {
        str(ev.get("evidence_uid")): ev
        for ev in evidence_rows
        if ev.get("evidence_uid")
    }

    out = []
    for triple in triples:
        row = dict(triple)
        if not row.get("evidence_text"):
            ev = evidence_by_uid.get(str(row.get("evidence_uid")))
            if ev:
                row["evidence_text"] = ev.get("text", "")
        out.append(row)

    return out


# 证据句放入 prompt 时的字符上限。
# 06 步产出的证据句本身最长 200 字符，因此默认 200 = 完整句子，不再截断句尾。
# 历史问题：原来固定 80 字符，会把句尾的关键短语截掉，例如
# 「……计算各部位病叶率和总病叶率」起始于第 127 字符，LLM 看不到两个词的并列关系，
# 从而把「总病叶率 / 各部位病叶率」误并成「病叶率」。
# 可用环境变量 KG_EVIDENCE_CHARS 或命令行 --evidence-chars 覆盖。
EVIDENCE_MAX_CHARS = int(os.getenv("KG_EVIDENCE_CHARS", "200"))


def evidence_text_from_triple(triple: Dict[str, Any], max_chars: Optional[int] = None) -> str:
    if max_chars is None:
        max_chars = EVIDENCE_MAX_CHARS
    text = normalize_text(
        triple.get("evidence_text")
        or triple.get("source_evidence_text")
        or triple.get("text")
    )
    if text:
        return text[:max_chars] + ("..." if len(text) > max_chars else "")
    return ""


def format_qualifiers(q: Dict[str, Any]) -> str:
    parts = []
    for key in ["crop", "disease", "location", "time"]:
        value = normalize_text(q.get(key))
        if value:
            parts.append(f"{key}={value}")
    return "；".join(parts)


def format_triple_line(triple: Dict[str, Any], include_evidence: bool = True) -> str:
    s = normalize_text(triple.get("s"))
    p = normalize_text(triple.get("p"))
    o = normalize_text(triple.get("o"))
    q_text = format_qualifiers(get_qualifiers(triple))

    line = f"{s} --{p}--> {o}"

    if q_text:
        line += f" ｜ {q_text}"

    if triple.get("triple_uid"):
        line += f" ｜ triple_uid={triple.get('triple_uid')}"

    if include_evidence:
        ev_text = evidence_text_from_triple(triple)
        if ev_text:
            line += f" ｜ 证据：{ev_text}"

    return line


def dedup_triples(triples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set()

    for t in triples:
        q = get_qualifiers(t)
        key = (
            normalize_text(t.get("s")),
            normalize_text(t.get("p")),
            normalize_text(t.get("o")),
            normalize_text(q.get("crop")),
            normalize_text(q.get("disease")),
            normalize_text(q.get("location")),
            normalize_text(q.get("time")),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(t)

    return out


def build_norm_value_cache(
    triples: List[Dict[str, Any]],
    mode: str,
) -> List[Tuple[str, ...]]:
    """一次性预计算每条三元组在给定 mode 下的规范化字段值。

    原实现在「词条 × 三元组」的双重循环里反复调用 get_field_values +
    normalize_for_match（后者还带一个不缓存的 normalize_text，内部有正则），
    2wiki 规模（67621 条三元组 × 每簇 2~3 个词条）实测 4.9 s/簇、纯 CPU 约 10 小时。
    这里把与词条无关的部分提到循环外，循环内只做元组比较，语义逐字不变。
    """
    cache: List[Tuple[str, ...]] = []
    for triple in triples:
        values = get_field_values(triple, mode)
        cache.append(tuple(v for v in (normalize_for_match(x) for x in values) if v))
    return cache


def contains_match(t: str, norm_values: Tuple[str, ...]) -> bool:
    """等价于 values_match(term, values, allow_contains=True) 的 contains 分支。

    调用点保证「exact 未命中」才会走这里，因此 values_match 里的 any(t == v)
    一定为 False，只剩长度>=2 的双向包含判断；len(t)>=2 同时挡掉了 t == "" 的
    ``"" in v`` 恒真问题。
    """
    if len(t) < 2:
        return False
    return any(len(v) >= 2 and (t in v or v in t) for v in norm_values)


def find_related_triples(
    item: str,
    triples: List[Dict[str, Any]],
    mode: str,
    max_triples: int = 5,
    pre_norm: Optional[List[Tuple[str, ...]]] = None,
) -> List[Dict[str, Any]]:
    exact_matches: List[Dict[str, Any]] = []
    fuzzy_matches: List[Dict[str, Any]] = []

    item_norm = normalize_for_match(item)
    if pre_norm is None:
        pre_norm = build_norm_value_cache(triples, mode)

    for idx, triple in enumerate(triples):
        norm_values = pre_norm[idx]

        if item_norm and item_norm in norm_values:
            exact_matches.append(triple)
        elif contains_match(item_norm, norm_values):
            fuzzy_matches.append(triple)

    merged = dedup_triples(exact_matches) + dedup_triples(fuzzy_matches)
    return dedup_triples(merged)[:max_triples]


def build_triple_context(
    name: str,
    cluster: Dict[str, Any],
    all_triples: List[Dict[str, Any]],
    max_triples_per_item: int = 5,
    include_evidence: bool = True,
    pre_norm: Optional[List[Tuple[str, ...]]] = None,
) -> Dict[str, List[str]]:
    mode = CATEGORY_TO_MATCH_MODE.get(name, "entity")
    context: Dict[str, List[str]] = {}

    for item in cluster.get("items", []) or []:
        item_text = normalize_text(item)
        if not item_text:
            continue

        triples = find_related_triples(
            item_text,
            all_triples,
            mode=mode,
            max_triples=max_triples_per_item,
            pre_norm=pre_norm,
        )

        context[item_text] = [
            format_triple_line(t, include_evidence=include_evidence)
            for t in triples
        ]

    return context


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

def build_prompt(
    name: str,
    cluster: Dict[str, Any],
    triple_context: Optional[Dict[str, List[str]]] = None,
    max_context_chars: int = 0,
) -> str:
    profile = active_profile()
    items = [normalize_text(x) for x in cluster.get("items", []) if normalize_text(x)]
    values = "\n".join(f"{i + 1}. {x}" for i, x in enumerate(items))

    context_lines: List[str] = []
    triple_context = triple_context or {}

    for item in items:
        lines = triple_context.get(item, [])
        context_lines.append(f"【{item}】")

        if lines:
            for idx, line in enumerate(lines, start=1):
                context_lines.append(f"  {idx}. {line}")
        else:
            context_lines.append("  （未在三元组中查到直接使用语境）")

    context_text = chr(10).join(context_lines)
    if max_context_chars > 0 and len(context_text) > max_context_chars:
        context_text = (
            context_text[:max_context_chars].rstrip()
            + "\n...（三元组上下文过长，已按字符上限截断）"
        )

    return f"""
类别：{name}

候选条目：
{values}

这些候选条目在已抽取三元组中的使用语境如下：
{context_text}

任务：
判断这些候选条目中哪些可以合并。由于 HAC 聚类可能会混入很多相关但不等价的词，审核时必须非常严格。

判断时请重点看（唯一标准是「表达含义完全一致」）：
1. 如果两个词在三元组中承担的语义角色不同，不能合并。
2. 如果两个词只是上下位关系、组成部分关系、原因结果关系、动作对象关系，不能合并。
3. 如果两个词的{'、'.join(profile.normalization_facets)}不同，不能合并。
4. 只有真正同义、别名、简称/全称、符号差异、单位写法差异导致的等价表述，才可以合并。
5. 数值、阈值、浓度、剂量、倍数、单位任一不同，不能合并。
   例如「超过45%以上」与「30%以上」、「12.5%烯唑醇可湿性粉剂1000倍液」与「12.5%烯唑醇可湿性粉剂」。
6. 部位清单、对象清单、范围清单不同，不能合并。
   例如「玉米叶片、叶鞘、茎秆等部位」与「玉米叶片、叶鞘」。
7. 程度词或限定词不同，不能合并。
   例如「极易诱发」与「诱发」、「是抗病较强的品种」与「是抗病品种」、「台风后晚期」与「台风后」。
8. canonical 必须从候选条目中原样选择，不能创造新词，不得增删任何限定语
   （如 总、各部位、主要、早期、晚期），也不得改写数字或单位。
9. replace_map 只放需要替换的项，不要把 canonical 自己放进去。
10. 如果没有任何可合并项，输出空 replace_map。

输出 JSON：
{{
  "replace_map": {{
    "需要替换的词": "标准词"
  }}
}}
""".strip()


# ---------------------------------------------------------------------------
# replace_map 校验
# ---------------------------------------------------------------------------

# 确定性守卫：合并对数字的硬约束（不经过 LLM）。
_NUMERIC_RE = re.compile(r"\d+(?:[.]\d+)?")

# 本次运行中被数值守卫拦下的合并对，供审计：{(源词条, 规范词): {…}}
NUMERIC_GUARD_BLOCKS: Dict[Tuple[str, str], Dict[str, Any]] = {}


# 简单中文数字 -> 阿拉伯数字（只覆盖 一~九 / 十 / 十二 / 二十 / 二十三 这类写法）。
# 目的：让「施药两次」与「施药2次」、「六种杀菌剂」与「6种杀菌剂」这类
# 仅书写形式不同的词条不被守卫误拦。不做 百/千/万 的换算，避免把
# 「百粒重」「千粒重」这类非数字用法改写掉。
_CN_DIGITS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_NUM_RE = re.compile(r"[一二两三四五六七八九](?:十[一二三四五六七八九]?)?|十[一二三四五六七八九]?")


def _cn_numeral_to_int(token: str) -> Optional[int]:
    if not token:
        return None
    if token == "十":
        return 10
    if len(token) == 1:
        return _CN_DIGITS.get(token)
    if token.startswith("十"):
        return 10 + _CN_DIGITS.get(token[1], 0) if len(token) == 2 else None
    if len(token) == 2 and token[1] == "十":
        return _CN_DIGITS.get(token[0], 0) * 10
    if len(token) == 3 and token[1] == "十":
        return _CN_DIGITS.get(token[0], 0) * 10 + _CN_DIGITS.get(token[2], 0)
    return None


def normalize_cn_numerals(text: str) -> str:
    def repl(match: "re.Match[str]") -> str:
        value = _cn_numeral_to_int(match.group(0))
        return str(value) if value is not None else match.group(0)

    return _CN_NUM_RE.sub(repl, text)


def _numeric_tokens_impl(value: Any, convert_cn: bool) -> List[str]:
    text = re.sub(r"\s+", "", compact_text(value))
    if convert_cn:
        text = normalize_cn_numerals(text)
    return _NUMERIC_RE.findall(text)


def numeric_tokens(value: Any) -> List[str]:
    """抽取词条中的数字字面量（含中文数字归一化）。

    先去掉全部空白（兼容 OCR 的「5 700」「0 . 6 3 4」写法），再把简单中文数字
    统一为阿拉伯数字，最后抽取数字。
    """
    return _numeric_tokens_impl(value, True)


def numeric_guard_reject(k: str, v: str) -> bool:
    """源词条与 canonical 的数字集合不一致时，判定为不等价，禁止合并。

    合并原则是「表达含义必须完全一致」。数值/阈值/浓度/剂量/单位不同
    （如 超过45%以上 -> 30%以上、1.7273 -> 17273、1000倍液 被丢弃）一定不等价，
    这里直接拦截，不再交给 LLM 判断，避免同类错误反复出现。

    两级比较，避免误伤：
    1. 原文阿拉伯数字完全一致 -> 直接放行（「5 700」与「5700」、「12.5%」与「12.5 %」）；
    2. 否则再比较「中文数字归一化后」的数字集合，相等才算等价
       （「施药两次」=「施药2次」、「六种杀菌剂」=「6种杀菌剂」）。
       这样「进一步」「一批」里的「一」不会因为归一化而被当成数字差异。
    """
    if sorted(_numeric_tokens_impl(k, False)) == sorted(_numeric_tokens_impl(v, False)):
        return False
    return sorted(numeric_tokens(k)) != sorted(numeric_tokens(v))


def note_numeric_guard_block(k: str, v: str, origin: str) -> None:
    NUMERIC_GUARD_BLOCKS.setdefault((k, v), {"source": k, "canonical": v, "origins": []})
    if origin not in NUMERIC_GUARD_BLOCKS[(k, v)]["origins"]:
        NUMERIC_GUARD_BLOCKS[(k, v)]["origins"].append(origin)


def valid_replace_pair(k: Any, v: Any, cluster_items: List[str]) -> Tuple[str, str]:
    kk = compact_text(k)
    vv = compact_text(v)

    if not kk or not vv or kk == vv:
        return "", ""

    cluster_set = {compact_text(x) for x in cluster_items if compact_text(x)}

    if vv not in cluster_set:
        print(f"    [跳过] 标准词不在当前候选条目中：'{kk}' -> '{vv}'", flush=True)
        return "", ""

    if kk not in cluster_set:
        print(f"    [跳过] 待替换词不在当前候选条目中：'{kk}' -> '{vv}'", flush=True)
        return "", ""

    if numeric_guard_reject(kk, vv):
        note_numeric_guard_block(kk, vv, "llm")
        print(f"    [数值守卫] 数字不一致，拒绝合并：'{kk}' -> '{vv}'", flush=True)
        return "", ""

    return kk, vv


# ---------------------------------------------------------------------------
# 断点续跑工具
# ---------------------------------------------------------------------------

def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def is_success_decision(row: Dict[str, Any]) -> bool:
    status = str(row.get("status", "")).strip().lower()

    if status == "success":
        return True

    if status in {"failed", "error"}:
        return False

    # 兼容旧版本 decisions 文件：旧代码没有 status，但成功行里有 accepted_replace_map 且没有 error
    if "accepted_replace_map" in row and not row.get("error"):
        return True

    return False


def is_failed_decision(row: Dict[str, Any]) -> bool:
    status = str(row.get("status", "")).strip().lower()

    if status in {"failed", "error"}:
        return True

    if row.get("error"):
        return True

    return False


def load_decision_latest_state(decisions_path: Path) -> Dict[str, Dict[str, Any]]:
    """
    读取 decisions jsonl，按 cluster_id 保留最后一条记录。

    注意：
    - 如果某 cluster 先成功、后失败，以最后一条为准；
    - 第二次运行时只跳过最后状态为 success 的 cluster；
    - 最后状态为 failed 的 cluster 会重新执行。
    """
    latest: Dict[str, Dict[str, Any]] = {}

    if not decisions_path.exists():
        return latest

    bad = 0

    with decisions_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
            except Exception:
                bad += 1
                continue

            cluster_id = str(row.get("cluster_id", "")).strip()
            if not cluster_id:
                cluster_id = f"__missing_cluster_id_line_{line_no}"

            latest[cluster_id] = row

    if bad:
        print(f"  [WARN] decisions 文件存在 {bad} 行坏 JSON，已忽略：{decisions_path}", flush=True)

    return latest


def build_global_map_from_success_checkpoints(
    clusters: List[Dict[str, Any]],
    latest_state: Dict[str, Dict[str, Any]],
    veto: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """
    按 cluster 原始顺序恢复已经成功的 accepted_replace_map。

    如果不同 cluster 对同一个词给出不同 canonical，后面的 cluster 会覆盖前面的。
    这和原脚本顺序写 global_map 的行为一致。

    ``veto`` 是人工复核后否决的合并（见 10_manual_veto.json）：
    命中的源词条不会进入最终替换表，但 decisions 里仍保留 LLM 的原始判定。
    """
    veto = veto or {}
    global_map: Dict[str, str] = {}

    for cluster_idx, cluster in enumerate(clusters, start=1):
        cluster_id = str(cluster.get("cluster_id", cluster_idx))
        row = latest_state.get(cluster_id)

        if not row or not is_success_decision(row):
            continue

        accepted = row.get("accepted_replace_map", {})
        if isinstance(accepted, dict):
            for k, v in accepted.items():
                kk = compact_text(k)
                vv = compact_text(v)
                if kk and vv and kk != vv:
                    if kk in veto:
                        continue
                    if numeric_guard_reject(kk, vv):
                        note_numeric_guard_block(kk, vv, "rebuild")
                        continue
                    global_map[kk] = vv

    return global_map


def write_category_replace_map(
    replace_map_path: Path,
    name: str,
    global_map: Dict[str, str],
    source_cluster_file: Path,
    triples_path: Path,
    evidence_path: Path,
    max_triples_per_item: int,
    processed_clusters: int,
    success_clusters: int,
    failed_clusters: int,
    total_clusters: int,
    manual_veto: Optional[Dict[str, Any]] = None,
) -> None:
    out = {
        "name": name,
        "global_replace_map": global_map,
        "num_replacements": len(global_map),
        "source_cluster_file": str(source_cluster_file),
        "source_triples_file": str(triples_path),
        "source_evidence_file": str(evidence_path),
        "with_triple_context": True,
        "max_triples_per_item": max_triples_per_item,
        "checkpoint": {
            "processed_clusters": processed_clusters,
            "success_clusters": success_clusters,
            "failed_clusters": failed_clusters,
            "total_clusters": total_clusters,
            "updated_at": now_text(),
        },
    }
    if manual_veto:
        out["manual_veto"] = {
            "count": len(manual_veto),
            "keys": sorted(str(k) for k in manual_veto),
        }

    write_json(replace_map_path, out)


# ---------------------------------------------------------------------------
# 文件发现
# ---------------------------------------------------------------------------

def discover_cluster_files(hac_dir: Path, names: Optional[List[str]] = None) -> List[Path]:
    files = sorted(hac_dir.glob("09_*_clusters_for_llm.json"))

    if not files:
        files = sorted(hac_dir.glob("*_clusters_for_llm.json"))

    if names:
        wanted = set(names)
        filtered: List[Path] = []

        for p in files:
            name = p.name.replace("09_", "", 1).replace("_clusters_for_llm.json", "")
            if name in wanted:
                filtered.append(p)

        files = filtered

    return files


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def process_one_category(
    *,
    name: str,
    path: Path,
    out_dir: Path,
    debug_dir: Path,
    triples_path: Path,
    evidence_path: Path,
    all_triples: List[Dict[str, Any]],
    mock: bool,
    overwrite: bool,
    resume: bool,
    max_triples_per_item: int,
    include_evidence: bool,
    llm_max_tokens: int,
    max_context_chars: int,
    workers: int = 1,
    veto: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    replace_map_path = out_dir / f"10_{name}_replace_map.json"
    decisions_path = debug_dir / f"10_{name}_llm_decisions.jsonl"
    prefetch_cache_path = debug_dir / f"10_{name}_prefetch_cache.jsonl"

    if overwrite:
        if replace_map_path.exists():
            replace_map_path.unlink()
        if decisions_path.exists():
            decisions_path.unlink()
        if prefetch_cache_path.exists():
            prefetch_cache_path.unlink()

    data = read_json(path)
    clusters = data.get("clusters", [])

    print(f"\n[聚类文件] {name}", flush=True)
    print(f"  - 聚类簇数: {len(clusters)}", flush=True)
    print(f"  - replace_map: {replace_map_path}", flush=True)
    print(f"  - decisions/checkpoint: {decisions_path}", flush=True)

    latest_state = load_decision_latest_state(decisions_path) if resume else {}
    global_map = build_global_map_from_success_checkpoints(clusters, latest_state, veto=veto) if resume else {}

    existing_success = sum(
        1
        for cluster_idx, cluster in enumerate(clusters, start=1)
        if is_success_decision(latest_state.get(str(cluster.get("cluster_id", cluster_idx)), {}))
    )

    existing_failed = sum(
        1
        for cluster_idx, cluster in enumerate(clusters, start=1)
        if is_failed_decision(latest_state.get(str(cluster.get("cluster_id", cluster_idx)), {}))
    )

    if resume and latest_state:
        print(
            f"  [断点] 已读取 checkpoint：success={existing_success}, failed={existing_failed}, "
            f"loaded_replace_map={len(global_map)}",
            flush=True,
        )

    processed_clusters = existing_success
    success_clusters = existing_success
    failed_clusters = 0

    if mock:
        print("  [MOCK] 跳过所有 LLM 调用", flush=True)
        write_category_replace_map(
            replace_map_path=replace_map_path,
            name=name,
            global_map=global_map,
            source_cluster_file=path,
            triples_path=triples_path,
            evidence_path=evidence_path,
            max_triples_per_item=max_triples_per_item,
            processed_clusters=processed_clusters,
            success_clusters=success_clusters,
            failed_clusters=failed_clusters,
            total_clusters=len(clusters),
        )
        return {
            "name": name,
            "clusters": len(clusters),
            "num_replacements": len(global_map),
            "success_clusters": success_clusters,
            "failed_clusters": failed_clusters,
            "replace_map_path": str(replace_map_path),
            "decisions_path": str(decisions_path),
        }

    # ------------------------------------------------------------------
    # LLM 结果并发预取
    # ------------------------------------------------------------------
    # 预取只做「构造上下文 + 调 LLM」这类纯计算，不触碰 global_map / decisions /
    # replace_map 等共享状态；所有落盘与状态更新仍由下面的主循环串行完成，
    # 因此最终产物与串行模式完全一致（只是耗时更短）。
    workers = max(1, int(workers))
    llm_cache: Dict[str, Dict[str, Any]] = {}

    # 每类只算一次：把「与词条无关」的规范化工作提到循环外（见 build_norm_value_cache）。
    _mode = CATEGORY_TO_MATCH_MODE.get(name, "entity")
    _t0 = time.time()
    pre_norm = build_norm_value_cache(all_triples, _mode)
    print(
        f"  [预计算] mode={_mode} 三元组 {len(pre_norm)} 条 规范化值已缓存 "
        f"用时 {time.time() - _t0:.1f}s",
        flush=True,
    )

    # 预取结果磁盘缓存：崩溃/重跑时直接复用 LLM 原始返回，避免重复调用。
    # key = prompt 的 sha1；prompt 变了（如三元组上下文变化）自然 cache miss。
    prefetch_cache: Dict[str, Dict[str, Any]] = {}
    if resume and prefetch_cache_path.exists():
        for line in prefetch_cache_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            key = str(row.get("key") or "")
            if key:
                prefetch_cache[key] = row
        if prefetch_cache:
            print(f"  [断点] 预取缓存载入 {len(prefetch_cache)} 条：{prefetch_cache_path}", flush=True)

    def skip_state(cluster_idx: int, cluster: Dict[str, Any]) -> Tuple[str, Dict[str, Any], bool]:
        cluster_id = str(cluster.get("cluster_id", cluster_idx))
        state = latest_state.get(cluster_id)
        return cluster_id, state, bool(resume and state and is_success_decision(state))

    def prefetch_one(cluster_idx: int, cluster: Dict[str, Any]) -> Dict[str, Any]:
        triple_context = build_triple_context(
            name=name,
            cluster=cluster,
            all_triples=all_triples,
            max_triples_per_item=max_triples_per_item,
            pre_norm=pre_norm,
            include_evidence=include_evidence,
        )
        prompt = build_prompt(
            name,
            cluster,
            triple_context=triple_context,
            max_context_chars=max_context_chars,
        )
        cache_key = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16]
        context_count = sum(len(v) for v in triple_context.values())
        hit = prefetch_cache.get(cache_key)
        if hit is not None:
            return {
                "ok": bool(hit.get("ok")),
                "result": hit.get("result"),
                "error": hit.get("error"),
                "prompt_chars": len(prompt),
                "key": cache_key,
                "from_cache": True,
                "prompt": prompt,
                "context_count": context_count,
                "triple_context": triple_context,
            }
        try:
            result = chat_json(SYSTEM_PROMPT, prompt, max_tokens=llm_max_tokens)
            return {
                "ok": True,
                "result": result,
                "prompt_chars": len(prompt),
                "key": cache_key,
                "prompt": prompt,
                "context_count": context_count,
                "triple_context": triple_context,
            }
        except Exception as exc:  # noqa: BLE001 - 失败信息透传给主循环记录
            return {
                "ok": False,
                "error": str(exc),
                "prompt_chars": len(prompt),
                "key": cache_key,
                "prompt": prompt,
                "context_count": context_count,
                "triple_context": triple_context,
            }

    if workers > 1 and not mock:
        prefetch_items = [
            (cluster_idx, cluster)
            for cluster_idx, cluster in enumerate(clusters, start=1)
            if not skip_state(cluster_idx, cluster)[2]
        ]
        if prefetch_items:
            print(f"  [并发预取] workers={workers} 待处理簇数={len(prefetch_items)}", flush=True)
            prefetch_started = time.time()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {
                    pool.submit(prefetch_one, cluster_idx, cluster): str(cluster.get("cluster_id", cluster_idx))
                    for cluster_idx, cluster in prefetch_items
                }
                done = 0
                for future in as_completed(future_map):
                    res = future.result()
                    llm_cache[future_map[future]] = res
                    # 只有本次真正调用且成功的结果才落盘（失败的留待下次重试）。
                    if res.get("key") and not res.get("from_cache") and res.get("ok"):
                        append_jsonl(prefetch_cache_path, {
                            "key": res["key"],
                            "ok": bool(res.get("ok")),
                            "result": res.get("result"),
                            "error": res.get("error"),
                        })
                    done += 1
                    if done % 25 == 0 or done == len(prefetch_items):
                        print(
                            f"    [预取进度] {done}/{len(prefetch_items)} "
                            f"用时 {time.time() - prefetch_started:.1f}s",
                            flush=True,
                        )

    for cluster_idx, cluster in enumerate(clusters, start=1):
        cluster_id = str(cluster.get("cluster_id", cluster_idx))
        items = [normalize_text(x) for x in cluster.get("items", []) if normalize_text(x)]

        old_state = latest_state.get(cluster_id)

        if resume and old_state and is_success_decision(old_state):
            print(
                f"  [跳过-已成功] cluster_id={cluster_id} "
                f"({cluster_idx}/{len(clusters)}) 条目数={len(items)}",
                flush=True,
            )
            continue

        if resume and old_state and is_failed_decision(old_state):
            print(
                f"  [重试-上次失败] cluster_id={cluster_id} "
                f"({cluster_idx}/{len(clusters)}) 条目数={len(items)}",
                flush=True,
            )
        else:
            print(
                f"  [处理] cluster_id={cluster_id} "
                f"({cluster_idx}/{len(clusters)}) 条目数={len(items)}",
                flush=True,
            )

        # 预取阶段已经构造过同一份 prompt，这里直接复用，避免在主线程里重复
        # 做「词条 × 三元组」的上下文构造（2wiki 规模下每簇约 0.15s，串行会多花几十分钟）。
        cached = llm_cache.get(cluster_id)
        # 快速路径只拿到预取的 prompt，这里把 triple_context 一并取回，
        # 供下面的 decision 记录使用（旧磁盘缓存无此字段时退化为空字典）。
        triple_context: Dict[str, List[str]] = {}
        if cached is not None and cached.get("prompt"):
            prompt = cached["prompt"]
            context_count = int(cached.get("context_count", 0))
            cached_context = cached.get("triple_context")
            if isinstance(cached_context, dict):
                triple_context = cached_context
            context_elapsed = 0.0
        else:
            context_started = time.perf_counter()
            triple_context = build_triple_context(
                name=name,
                cluster=cluster,
                all_triples=all_triples,
                max_triples_per_item=max_triples_per_item,
                pre_norm=pre_norm,
                include_evidence=include_evidence,
            )
            context_elapsed = time.perf_counter() - context_started
            context_count = sum(len(v) for v in triple_context.values())
            prompt = build_prompt(
                name,
                cluster,
                triple_context=triple_context,
                max_context_chars=max_context_chars,
            )

        print(
            f"    三元组上下文: {context_count} 条 "
            f"｜本地构造耗时: {context_elapsed:.2f}s",
            flush=True,
        )
        print(
            f"    Prompt长度: {len(prompt)} 字符 "
            f"｜输出上限: {llm_max_tokens} tokens",
            flush=True,
        )

        try:
            if cached is None:
                result = chat_json(
                    SYSTEM_PROMPT,
                    prompt,
                    max_tokens=llm_max_tokens,
                )
            elif cached.get("ok"):
                result = cached["result"]
            else:
                raise RuntimeError(f"并发预取失败：{cached.get('error', 'unknown')}")

            mp = result.get("replace_map", {})
            accepted_map: Dict[str, str] = {}

            if isinstance(mp, dict):
                for k, v in mp.items():
                    kk, vv = valid_replace_pair(k, v, items)
                    if kk and vv:
                        global_map[kk] = vv
                        accepted_map[kk] = vv
                        print(f"    [归一化] '{kk}' -> '{vv}'", flush=True)

            decision = {
                "status": "success",
                "name": name,
                "cluster_id": cluster_id,
                "cluster_index": cluster_idx,
                "items": items,
                "triple_context": triple_context,
                "raw_result": result,
                "accepted_replace_map": accepted_map,
                "finished_at": now_text(),
            }

            append_jsonl(decisions_path, decision)

            latest_state[cluster_id] = decision
            processed_clusters += 1
            success_clusters += 1

            write_category_replace_map(
                replace_map_path=replace_map_path,
                name=name,
                global_map=global_map,
                source_cluster_file=path,
                triples_path=triples_path,
                evidence_path=evidence_path,
                max_triples_per_item=max_triples_per_item,
                processed_clusters=processed_clusters,
                success_clusters=success_clusters,
                failed_clusters=failed_clusters,
                total_clusters=len(clusters),
            )

        except Exception as exc:
            failed_clusters += 1

            print(f"    [WARN] cluster_id={cluster_id} 失败：{exc}", flush=True)

            decision = {
                "status": "failed",
                "name": name,
                "cluster_id": cluster_id,
                "cluster_index": cluster_idx,
                "items": items,
                "triple_context": triple_context,
                "error": str(exc),
                "failed_at": now_text(),
            }

            append_jsonl(decisions_path, decision)
            latest_state[cluster_id] = decision

            # 失败也写一次当前 replace_map，避免中途断电丢掉本轮之前的成功结果
            write_category_replace_map(
                replace_map_path=replace_map_path,
                name=name,
                global_map=global_map,
                source_cluster_file=path,
                triples_path=triples_path,
                evidence_path=evidence_path,
                max_triples_per_item=max_triples_per_item,
                processed_clusters=processed_clusters,
                success_clusters=success_clusters,
                failed_clusters=failed_clusters,
                total_clusters=len(clusters),
            )

    # 用最新 checkpoint 状态重新统计最终 success/failed
    final_latest_state = load_decision_latest_state(decisions_path)
    final_success = 0
    final_failed = 0

    for cluster_idx, cluster in enumerate(clusters, start=1):
        cluster_id = str(cluster.get("cluster_id", cluster_idx))
        row = final_latest_state.get(cluster_id, {})

        if is_success_decision(row):
            final_success += 1
        elif is_failed_decision(row):
            final_failed += 1

    # 重新从所有成功 checkpoint 恢复最终 map，防止本轮中途状态覆盖不一致
    final_global_map = build_global_map_from_success_checkpoints(clusters, final_latest_state, veto=veto)

    write_category_replace_map(
        replace_map_path=replace_map_path,
        name=name,
        global_map=final_global_map,
        source_cluster_file=path,
        triples_path=triples_path,
        evidence_path=evidence_path,
        max_triples_per_item=max_triples_per_item,
        processed_clusters=final_success,
        success_clusters=final_success,
        failed_clusters=final_failed,
        total_clusters=len(clusters),
        manual_veto=veto,
    )

    print(
        f"  [完成] {name}: 归一化替换数={len(final_global_map)} "
        f"success_clusters={final_success}/{len(clusters)} failed_clusters={final_failed}",
        flush=True,
    )

    return {
        "name": name,
        "clusters": len(clusters),
        "num_replacements": len(final_global_map),
        "success_clusters": final_success,
        "failed_clusters": final_failed,
        "replace_map_path": str(replace_map_path),
        "decisions_path": str(decisions_path),
    }


def main() -> None:
    global EVIDENCE_MAX_CHARS  # noqa: PLW0603 - 供 prompt 构造使用
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=str,
        default=str(cfg.OUTPUT_ROOT),
        help="输出根目录，默认读取 kg_clean.config.OUTPUT_ROOT",
    )
    parser.add_argument(
        "--hac-dir",
        type=str,
        default="",
        help="HAC 结果目录，默认是 OUTPUT_ROOT/09_hac_result",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="",
        help="归一化结果目录，默认是 OUTPUT_ROOT/10_normalization_result",
    )
    parser.add_argument(
        "--triples",
        type=str,
        default="",
        help="三元组 mention 文件，默认是 OUTPUT_ROOT/07_triple_mentions.jsonl",
    )
    parser.add_argument(
        "--evidence",
        type=str,
        default="",
        help="证据文件，默认是 OUTPUT_ROOT/06_evidence.jsonl",
    )
    parser.add_argument(
        "--names",
        nargs="*",
        default=None,
        help="只处理指定类别，例如 --names entities relations",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="验证流程用：输出空替换表，不调用 LLM",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="清空当前类别的 checkpoint 和 replace_map，全部重跑",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="不读取 checkpoint；默认会自动断点续跑",
    )
    parser.add_argument(
        "--max-triples-per-item",
        type=int,
        default=3,
        help="每个候选条目最多放入 prompt 的相关三元组数量，默认 3",
    )
    parser.add_argument(
        "--llm-max-tokens",
        type=int,
        default=512,
        help="LLM 单次输出 token 上限；本任务只输出 replace_map，默认 512",
    )
    parser.add_argument(
        "--max-context-chars",
        type=int,
        default=24000,
        help="单个 cluster 放入 Prompt 的三元组上下文字符上限；0 表示不限制",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.getenv("KG_LLM_WORKERS", "6")),
        help="并发线程数，默认 6（KG_LLM_WORKERS 可覆盖）；1 = 串行。LLM 调用并行，落盘仍按完成顺序串行。",
    )
    parser.add_argument(
        "--no-evidence",
        action="store_true",
        help="prompt 中不附带证据句，只列三元组",
    )
    parser.add_argument(
        "--evidence-chars",
        type=int,
        default=EVIDENCE_MAX_CHARS,
        help=(
            "prompt 中每条证据句保留的字符数，默认 200。"
            "06 步证据句最长 200 字符，默认值等于不截断；调小会重新引入句尾信息丢失。"
        ),
    )

    args = parser.parse_args()

    output_root = Path(args.output).expanduser().resolve()
    hac_dir = Path(args.hac_dir).expanduser().resolve() if args.hac_dir else output_root / HAC_RESULT_DIR
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else output_root / NORMALIZATION_RESULT_DIR
    triples_path = Path(args.triples).expanduser().resolve() if args.triples else output_root / TRIPLE_MENTIONS
    evidence_path = Path(args.evidence).expanduser().resolve() if args.evidence else output_root / EVIDENCE
    debug_dir = output_root / DEBUG_DIR / "10_normalization_decisions"

    ensure_dir(out_dir)
    ensure_dir(debug_dir)

    EVIDENCE_MAX_CHARS = max(1, int(args.evidence_chars))

    resume = not args.no_resume

    print("=" * 60, flush=True)
    print("开始 LLM 归一化聚类：候选词 + 三元组上下文", flush=True)
    print(f"模式: {'MOCK（不调用LLM）' if args.mock else '调用LLM'}", flush=True)
    print(f"断点续跑: {resume}", flush=True)
    print(f"覆盖重跑: {args.overwrite}", flush=True)
    print(f"聚类文件目录: {hac_dir}", flush=True)
    print(f"归一化输出目录: {out_dir}", flush=True)
    print(f"三元组文件: {triples_path}", flush=True)
    print(f"证据文件: {evidence_path}", flush=True)
    print(f"每条目最多三元组: {args.max_triples_per_item}", flush=True)
    print(f"上下文字符上限: {args.max_context_chars}", flush=True)
    print(f"LLM输出上限: {args.llm_max_tokens} tokens", flush=True)
    print("=" * 60, flush=True)

    cluster_files = discover_cluster_files(hac_dir, names=args.names)
    print(f"找到 {len(cluster_files)} 个聚类文件", flush=True)

    all_triples = hydrate_triples_with_evidence(
        read_jsonl(triples_path),
        read_jsonl(evidence_path),
    )

    if all_triples:
        print(f"已加载三元组 mention: {len(all_triples)} 条", flush=True)
    else:
        print(f"[WARN] 未加载到三元组 mention，上下文会为空：{triples_path}", flush=True)

    all_summary: List[Dict[str, Any]] = []

    manual_veto = load_manual_veto(output_root, debug_dir)
    if manual_veto:
        total_veto = sum(len(v) for v in manual_veto.values())
        print(f"[VETO] 已加载人工否决清单 {MANUAL_VETO_FILENAME}：{total_veto} 条 {sorted(manual_veto)}", flush=True)

    for path in cluster_files:
        name = (
            path.name
            .replace("09_", "", 1)
            .replace("_clusters_for_llm.json", "")
            .replace("_clusters.json", "")
        )

        summary = process_one_category(
            name=name,
            path=path,
            out_dir=out_dir,
            debug_dir=debug_dir,
            triples_path=triples_path,
            evidence_path=evidence_path,
            all_triples=all_triples,
            mock=args.mock,
            overwrite=args.overwrite,
            resume=resume,
            max_triples_per_item=args.max_triples_per_item,
            include_evidence=not args.no_evidence,
            llm_max_tokens=args.llm_max_tokens,
            max_context_chars=args.max_context_chars,
            workers=args.workers,
            veto=manual_veto.get(name, {}),
        )

        all_summary.append(summary)

        write_json(
            out_dir / "10_llm_normalize_summary.json",
            {
                "with_triple_context": True,
                "source_triples_file": str(triples_path),
                "source_evidence_file": str(evidence_path),
                "updated_at": now_text(),
                "summary": all_summary,
            },
        )

    write_json(
        out_dir / "10_llm_normalize_summary.json",
        {
            "with_triple_context": True,
            "source_triples_file": str(triples_path),
            "source_evidence_file": str(evidence_path),
            "updated_at": now_text(),
            "summary": all_summary,
        },
    )

    # 确定性数值守卫的拦截清单（审计用）：谁被拦下、因为什么。
    guard_path = debug_dir / "_numeric_guard_blocked.json"
    write_json(
        guard_path,
        {
            "rule": "源词条与 canonical 的数字集合不一致时禁止合并（不经过 LLM）",
            "updated_at": now_text(),
            "count": len(NUMERIC_GUARD_BLOCKS),
            "blocked": list(NUMERIC_GUARD_BLOCKS.values()),
        },
    )
    if NUMERIC_GUARD_BLOCKS:
        print(f"[数值守卫] 本次拦下 {len(NUMERIC_GUARD_BLOCKS)} 条数字不一致的合并：{guard_path}", flush=True)
    else:
        print(f"[数值守卫] 本次没有拦下合并，清单已写入：{guard_path}", flush=True)

    print("\nLLM 归一化聚类完成", flush=True)


if __name__ == "__main__":
    main()
