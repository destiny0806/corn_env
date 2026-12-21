# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List

from .io_utils import compact_text
from .normalization_rules import normalize_word

# 兜底字段顺序：profile 不可用时保持改造前的行为。
_FALLBACK_QUALIFIER_FIELDS = ("location", "time", "crop", "disease")


def qualifier_field_order() -> tuple:
    """返回当前 profile 的 qualifier 字段顺序（失败时退回改造前的四字段）。"""
    try:
        from .extraction_profile import active_profile

        names = tuple(active_profile().qualifier_fields)
    except Exception:
        names = ()
    return names or _FALLBACK_QUALIFIER_FIELDS


def ordered_qualifier_fields(qualifiers: Dict[str, Any] | None) -> tuple:
    """按 profile 顺序排列 qualifier 字段，并保留 profile 之外的额外字段。

    - agri profile 与 agr 数据：顺序与改造前的 location/time/crop/disease 完全一致；
    - public profile 与旧版四字段数据：仍输出 location/time/crop/disease（额外字段追加在后）；
    - public profile 与新数据（仅 location/time）：只输出 location/time。
    """
    q = qualifiers if isinstance(qualifiers, dict) else {}
    base = list(qualifier_field_order())
    extras = [key for key in q.keys() if key not in base]
    return tuple(base + extras)


def join_uid(*parts: Any) -> str:
    """组合数字 ID，例如 1_3_2_4。"""
    return "_".join(str(int(p)) if isinstance(p, int) or str(p).isdigit() else str(p) for p in parts)


def doc_dir_name(doc_id: int) -> str:
    return f"doc_{doc_id:06d}"


def chunk_uid(doc_id: int, chunk_id: int) -> str:
    return join_uid(doc_id, chunk_id)


def keypoint_uid(doc_id: int, chunk_id: int, keypoint_id: int) -> str:
    return join_uid(doc_id, chunk_id, keypoint_id)


def evidence_uid(doc_id: int, chunk_id: int, keypoint_id: int, evidence_id: int) -> str:
    return join_uid(doc_id, chunk_id, keypoint_id, evidence_id)


def triple_uid(doc_id: int, chunk_id: int, keypoint_id: int, evidence_id: int, triple_id: int) -> str:
    return join_uid(doc_id, chunk_id, keypoint_id, evidence_id, triple_id)


def normalize_relation(value: Any) -> str:
    text = compact_text(value)
    aliases = {
        "致使": "导致",
        "造成": "导致",
        "使": "导致",
        "促进": "有利于",
        "通过...传播": "传播",
        "传播方式": "传播",
        "发生时间": "发生于时间",
        "发生地点": "发生于",
    }
    return aliases.get(text, text)


def normalize_value(value: Any) -> str:
    text = compact_text(value)
    text = text.replace("∼", "～").replace("~", "～")
    text = text.replace("°C", "℃").replace("∘C", "℃").replace("^∘ C", "℃").replace("^∘C", "℃")
    return compact_text(text)


def normalize_lookup(value: Any) -> str:
    """查询归一化替换表时使用的统一键。

    为什么不能直接用 :func:`normalize_value`：

    * 08 步用 ``normalization_rules.normalize_word`` 生成候选词条，
      ``～`` / ``~`` / ``—`` 都统一成 ``-``、``m2`` -> ``m²``；
    * 而 :func:`normalize_value` 把 ``~`` 统一成 ``～``，方向相反。

    两者不一致会让替换表里带连接符的键（如 ``24-28℃``、``2015-2023年``）
    在 11 步永远匹配不上，合并被静默丢弃。

    这里先做 :func:`normalize_value` 的 OCR 修补（``°C`` / ``∼`` 等），
    再套 :func:`normalize_word` 的规范规则，保证与 08/09/10 的键完全对齐。
    """
    return normalize_word(normalize_value(value))


def fact_key(s: Any, p: Any, o: Any, qualifiers: Dict[str, Any] | None = None) -> str:
    q = qualifiers if isinstance(qualifiers, dict) else {}
    s2 = normalize_value(s)
    p2 = normalize_relation(p)
    o2 = normalize_value(o)
    parts = [f"{s2}||{p2}||{o2}"]
    for field in ordered_qualifier_fields(q):
        parts.append(f"||{field}={normalize_value(q.get(field, ''))}")
    return "".join(parts)


def short_hash(value: Any, length: int = 12) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:length]
