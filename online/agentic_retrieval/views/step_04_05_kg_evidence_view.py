# -*- coding: utf-8 -*-
"""图证据视图（K 视图）：约束-松弛阶梯召回 + 统一图证据打分器。

设计见 ``docs/07_KG_EVIDENCE_VIEW_DESIGN.md``。要点：

1. 召回层由两条路线取并集（候选互斥于路径视图 P：K 只出 1 跳 Fact 证据）：
   - route C（约束路线）：``fetch_fact_rows(mode="entity")`` 的粗召回行，
     按「松弛阶梯」分档补池；
   - route S（语义路线）：``_fetch_fact_evidence_rows()`` 的 Fact 中心宽召回。
2. 槽位二分：**矛盾型**（hard_conflict_slots 冲突，或 crop/disease 值冲突）
   仍是硬 gate；**缺失型**（证据没写该槽位）改为按松弛档位软惩罚。
3. 排序层用一个统一打分器（9 个特征 + 松弛惩罚），替掉 E/R 两个不可比的分数。
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from kg_clean.embedding import BGEEncoder

from ..domain_profiles import profile_for_plan
from ..log_utils import log, log_section, preview
from ..step_00_schemas import (
    VIEW_KG,
    compact_text,
    make_candidate,
    norm_for_match,
    unique_keep_order,
)
from .slot_matching import high_value_query_terms, score_fact_slots
from . import step_04_entity_constraint_view as _entity_view_module
from . import step_05_relation_view as _relation_view_module
from .step_00_neo4j_common import query_hits
from .step_05_relation_view import (
    _lexical_anchor_score,
    _lexical_relation_score,
    relation_anchor_terms,
    relation_intent_terms,
)

# 注意：``fetch_fact_rows`` / ``_fetch_fact_evidence_rows`` 必须走模块属性访问，
# 否则会在 import 期绑定未打补丁的原函数，绕过 QA_RETRIEVAL_CACHE（慢且不可复现）。

# 松弛档位惩罚（三档）：0=全约束、1=允许 time/location 缺失、2=仅术语/关系命中。
# 200 题标定：偏软档最优（nDCG@10 0.6456 vs 基线 0.6442 vs 偏硬 0.6410）。
KG_RELAX_PENALTIES: Tuple[float, ...] = tuple(
    float(x)
    for x in os.environ.get("KG_RELAX_PENALTIES", "0.0,0.03,0.08").split(",")
    if x.strip()
)

# 统一打分器权重（可用 KG_UNIFIED_KG_WEIGHTS_JSON 覆盖，便于标定）。
# 200 题标定：语义加重档最优（nDCG@10 0.6442，基线 0.6368，槽位加重 0.6246，
# 关共识 0.6341）⇒ slot .20 / evidence .25，共识保留。
_DEFAULT_UNIFIED_KG_WEIGHTS = {
    "slot": 0.20,
    "evidence": 0.25,
    "coverage": 0.15,
    "relation": 0.15,
    "anchor": 0.10,
    "strong": 0.05,
    "term": 0.05,
    "event": 0.05,
    "consensus": 0.05,
}


def _load_weights() -> Dict[str, float]:
    raw = os.environ.get("KG_UNIFIED_KG_WEIGHTS_JSON", "").strip()
    weights = dict(_DEFAULT_UNIFIED_KG_WEIGHTS)
    if raw:
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                for key, value in loaded.items():
                    if key in weights:
                        weights[key] = float(value)
        except Exception:
            pass
    return weights


UNIFIED_KG_WEIGHTS = _load_weights()

# 每档参与细排的候选上限（分批补池，避免松弛档把池子撑爆）
RECALL_POOL_TARGET = int(os.environ.get("KG_KG_RECALL_POOL", "240"))

# 消融开关（默认关闭，默认取值下与既有行为完全一致，不影响已在跑的缓存 key）。
# - KG_KG_ENABLE_HARD_GATE=1：恢复旧的「矛盾型槽位直接剔除」行为（仅用于消融复现）。
# - KG_KG_SCORE_MODE=legacy：召回与松弛阶梯不变，排序改用单一旧打分器（关系视图线性式），
#   用于「统一打分器 vs 异构视图分」的机制拆解消融。
#
# 2026-10-05 1000 题机制消融：关掉硬 gate（矛盾型约束改为软特征参与打分）后
# nDCG@10 +0.0388、Hit@1 +0.0390（p=1.6e-10 / 9.9e-09，75胜/28负），
# 而在此基础上再剪 consensus/coverage 特征反而显著变差（-0.0127，p=1.4e-05）。
# 故默认改为「约束软化 + 保留全部 9 个特征」。
KG_KG_ENABLE_HARD_GATE = os.environ.get("KG_KG_ENABLE_HARD_GATE", "0") == "1"
KG_KG_DISABLE_HARD_GATE = not KG_KG_ENABLE_HARD_GATE
KG_KG_SCORE_MODE = (os.environ.get("KG_KG_SCORE_MODE", "unified").strip().lower() or "unified")

# - KG_KG_MASK_QUALIFIERS=1：屏蔽 Fact 上的限定字段（crop/disease/location/time），
#   即让 K 视图的槽位打分只看 s/p/o 与证据原文。用于验证「条件信息本身」的贡献：
#   文本、Fact、图连接完全不变，只把 qualifiers 抹掉，因此可以把差异单一归因到限定字段。
#   默认 0（关闭）；打开后会进入 runtime_params ⇒ 自动生成新的检索缓存 key，不会污染基线缓存。
KG_KG_MASK_QUALIFIERS = os.environ.get("KG_KG_MASK_QUALIFIERS", "0") == "1"


def _mask_qualifiers(row: Dict[str, Any]) -> Dict[str, Any]:
    """返回 qualifiers 被清空的浅拷贝（不原地修改，避免污染其它视图共享的行对象）。"""
    if not isinstance(row, dict) or not row.get("qualifiers"):
        return row
    masked = dict(row)
    masked["qualifiers"] = {}
    return masked

# - KG_KG_CONFLICT_PENALTY=0.0~1.0：矛盾型槽位不再剔除，改为对总分乘该系数（软约束）。
#   设置该变量即隐含关闭硬 gate；留空表示沿用原「硬 gate 剔除」行为。
_CONFLICT_PENALTY_RAW = os.environ.get("KG_KG_CONFLICT_PENALTY", "").strip()
if _CONFLICT_PENALTY_RAW:
    KG_KG_CONFLICT_PENALTY: Optional[float] = max(0.0, min(1.0, float(_CONFLICT_PENALTY_RAW)))
    KG_KG_DISABLE_HARD_GATE = True
else:
    KG_KG_CONFLICT_PENALTY = None

# 矛盾型槽位的处理模式（软约束的最后一环修复）：
#   off（默认）  —— 不做任何冲突惩罚。2026-10-06 1000 题消融（SCRQA_v2，K 单视图）：
#                  off 0.580 / 0.7656 / 0.6665，linear 0.541 / 0.7442 / 0.6356，
#                  geometric 与 linear 完全相同 ⇒ 任何强度的惩罚都是负收益。
#                  根因：match_slot 把「值不完全匹配且非空」判成冲突
#                  （如 2021年 vs 2021、30% vs 45%），假阳率过高。
#                  另：2026-10-06 之前打分器从未读取 conflict_penalty，
#                  故既有 VK 基线（nDCG 0.6901）实际等价于 off。
#   profile      —— 按 profile.conflict_penalties 累积扣分折价（农业单槽 0.60 ⇒
#                  1 个槽位冲突 ×0.4、2 个 ×0.0）。保留为消融档。
#   hard         —— legacy：矛盾型直接出局（等价于 KG_KG_ENABLE_HARD_GATE=1）。
# 显式设置 KG_KG_CONFLICT_PENALTY 时优先使用该统一系数。
KG_KG_CONFLICT_MODE = (
    os.environ.get("KG_KG_CONFLICT_MODE", "").strip().lower()
    or ("hard" if KG_KG_ENABLE_HARD_GATE else "off")
)
if KG_KG_CONFLICT_MODE not in {"profile", "off", "hard"}:
    KG_KG_CONFLICT_MODE = "off"

# 多槽位冲突时的衰减方式：
#   linear（默认）—— 因子 = max(0, 1 - Σpenalty)，两槽 0.60 即归零（接近硬 gate）。
#   geometric     —— 因子 = (1 - 单槽 penalty)^冲突槽位数，两槽 = 0.16，不归零。
KG_KG_CONFLICT_DECAY = os.environ.get("KG_KG_CONFLICT_DECAY", "linear").strip().lower()
if KG_KG_CONFLICT_DECAY not in {"linear", "geometric"}:
    KG_KG_CONFLICT_DECAY = "linear"

# 旧打分器（关系视图）权重，仅 legacy 消融档使用。
_LEGACY_RELATION_WEIGHTS = {"anchor": 0.20, "relation": 0.25, "slot": 0.25, "evidence": 0.20}
_LEGACY_RELATION_NORMALIZER = sum(_LEGACY_RELATION_WEIGHTS.values()) or 1.0


def _has_slot_conflict(slot_detail: Dict[str, Any]) -> bool:
    return any(
        (match or {}).get("status") == "conflict"
        for match in (slot_detail.get("slot_matches") or {}).values()
    )


def _conflict_slot_count(slot_detail: Dict[str, Any]) -> int:
    return sum(
        1
        for match in (slot_detail.get("slot_matches") or {}).values()
        if (match or {}).get("status") == "conflict"
    )


def _apply_conflict_penalty(raw: float, slot_detail: Dict[str, Any]) -> float:
    """把矛盾型槽位的惩罚接进最终分数。

    2026-10-06 修复：此前 ``score_fact_slots`` 已经算出 ``conflict_penalty``，
    但打分器从未读取它 —— 矛盾型候选在软化模式下完全没有代价。现在按
    ``KG_KG_CONFLICT_MODE`` 决定扣分方式。
    """
    if KG_KG_CONFLICT_MODE == "off":
        return raw
    conflicts = _conflict_slot_count(slot_detail)
    if conflicts <= 0:
        return raw
    if KG_KG_CONFLICT_MODE == "hard":
        return 0.0
    if KG_KG_CONFLICT_PENALTY is not None:
        return raw * KG_KG_CONFLICT_PENALTY
    conflict_penalty = float(slot_detail.get("conflict_penalty") or 0.0)
    if conflict_penalty <= 0.0:
        return raw
    if KG_KG_CONFLICT_DECAY == "geometric":
        per_slot = min(1.0, conflict_penalty / conflicts)
        factor = max(0.0, 1.0 - per_slot) ** conflicts
    else:
        factor = max(0.0, 1.0 - min(1.0, conflict_penalty))
    return raw * factor


def _conflict_mode_for_plan(plan: Optional[Dict[str, Any]]) -> str:
    """公共域没有冲突槽位配置，返回 off 以复用既有缓存 key。"""
    if KG_KG_CONFLICT_MODE == "profile" and plan is not None:
        try:
            if not profile_for_plan(plan).conflict_slots:
                return "off"
        except Exception:
            pass
    return KG_KG_CONFLICT_MODE


def runtime_params(plan: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """当前生效的图证据视图超参（用于磁盘缓存 key，改参数即自动失效）。"""
    return {
        "weights": dict(UNIFIED_KG_WEIGHTS),
        "relax_penalties": list(KG_RELAX_PENALTIES),
        "recall_pool": RECALL_POOL_TARGET,
        "disable_hard_gate": bool(KG_KG_DISABLE_HARD_GATE),
        "score_mode": KG_KG_SCORE_MODE,
        "conflict_penalty": KG_KG_CONFLICT_PENALTY,
        "conflict_mode": _conflict_mode_for_plan(plan),
        "conflict_decay": KG_KG_CONFLICT_DECAY,
        "mask_qualifiers": bool(KG_KG_MASK_QUALIFIERS),
    }


def _relax_level(
    slot_detail: Dict[str, Any],
    plan: Dict[str, Any],
    profile,
) -> Optional[int]:
    """返回松弛档位；``None`` 表示矛盾型槽位命中（直接出局）。"""
    matches = slot_detail.get("slot_matches") or {}
    slots = plan.get("slots") or {}
    requested = [k for k in profile.slot_weights if compact_text(slots.get(k))]

    conflict = [
        k for k in requested
        if (matches.get(k) or {}).get("status") == "conflict"
        and (k in profile.hard_conflict_slots or k in ("crop", "disease"))
    ]
    if conflict and KG_KG_CONFLICT_MODE == "hard":
        return None

    if not requested:
        return 0

    missing = [
        k for k in requested
        if (matches.get(k) or {}).get("status") in (None, "missing")
    ]
    if not missing:
        return 0
    # 档 1：只允许「证据没写时间/地点」这类缺失
    if all(k in ("time", "location") for k in missing):
        return 1
    return 2


class KGEvidenceViewRetriever:
    """约束-松弛召回 + 统一图证据打分。"""

    source_view = VIEW_KG

    def __init__(
        self,
        *,
        candidate_limit: int = 1200,
        encoder: Optional[BGEEncoder] = None,
        verbose: bool = True,
    ):
        self.candidate_limit = int(candidate_limit)
        self.encoder = encoder or BGEEncoder(verbose=False)
        self.verbose = verbose
        log(
            self.verbose, "INIT", "STEP-04/05 KG", "KGEvidenceViewRetriever 初始化",
            candidate_limit=self.candidate_limit,
            relax_penalties=KG_RELAX_PENALTIES,
            weights=UNIFIED_KG_WEIGHTS,
        )

    # ------------------------------------------------------------------
    def _recall_rows(
        self,
        plan: Dict[str, Any],
        profile,
    ) -> Tuple[List[Tuple[Dict[str, Any], int, str, Dict[str, Any]]], Dict[str, int]]:
        """两条召回路线取并集，返回 [(row, relax_level, route, slot_detail)] 与统计。

        ``slot_detail`` 在分档时算一次即随候选一起传递，打分阶段直接复用。
        ``score_fact_slots`` 是纯函数，复用不改变任何数值，只省掉一半调用。
        """
        route_c_raw = _entity_view_module.fetch_fact_rows(
            plan, candidate_limit=self.candidate_limit, mode="entity", verbose=self.verbose
        )
        route_s_raw = _relation_view_module._fetch_fact_evidence_rows(
            plan, candidate_limit=self.candidate_limit, verbose=self.verbose
        )

        buckets: Dict[int, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {0: [], 1: [], 2: []}
        dropped_conflict = 0
        for row in route_c_raw:
            if KG_KG_MASK_QUALIFIERS:
                row = _mask_qualifiers(row)
            slot_detail = score_fact_slots(row, plan)
            level = _relax_level(slot_detail, plan, profile)
            if level is None:
                dropped_conflict += 1
                continue
            buckets[level].append((row, slot_detail))

        pool: List[Tuple[Dict[str, Any], int, str, Dict[str, Any]]] = []
        for level in (0, 1, 2):
            for row, slot_detail in buckets[level]:
                pool.append((row, level, "constraint_route", slot_detail))
            if len(pool) >= RECALL_POOL_TARGET:
                break

        for row in route_s_raw:
            if KG_KG_MASK_QUALIFIERS:
                row = _mask_qualifiers(row)
            slot_detail = score_fact_slots(row, plan)
            level = _relax_level(slot_detail, plan, profile)
            if level is None:
                dropped_conflict += 1
                continue
            pool.append((row, level, "semantic_route", slot_detail))

        stats = {
            "route_c_raw": len(route_c_raw),
            "route_s_raw": len(route_s_raw),
            "pool": len(pool),
            "dropped_conflict": dropped_conflict,
        }
        return pool, stats

    # ------------------------------------------------------------------
    def retrieve(self, plan: Dict[str, Any], *, top_k: int = 10) -> List[Dict[str, Any]]:
        log_section(self.verbose, "STEP-04/05 KG", "图证据视图：约束-松弛 + 统一打分")
        started = time.time()
        profile = profile_for_plan(plan)
        pool, stats = self._recall_rows(plan, profile)
        if not pool:
            log(self.verbose, "WARN", "STEP-04/05 KG", "无候选行", **stats)
            return []

        # 证据级路线共识：同一 evidence 是否被两条路线都召回
        route_c_uids = {compact_text(r.get("evidence_uid")) for r, _, rt, _ in pool if rt == "constraint_route"}
        route_s_uids = {compact_text(r.get("evidence_uid")) for r, _, rt, _ in pool if rt == "semantic_route"}
        consensus_uids = {uid for uid in (route_c_uids & route_s_uids) if uid}

        question = compact_text(plan.get("rewritten_question") or plan.get("original_question"))
        query_vec = np.asarray(
            self.encoder.encode_query(question, lang=profile.prompt_lang), dtype="float32"
        )

        rows = [row for row, _, _, _ in pool]
        predicate_texts = [" ".join([r.get("s", ""), r.get("p", ""), r.get("o", "")]) for r in rows]
        evidence_texts = [r.get("evidence_text", "") for r in rows]
        unique_texts: List[str] = []
        text_index: Dict[str, int] = {}
        lookup: List[int] = []
        for text in [*predicate_texts, *evidence_texts]:
            key = norm_for_match(text)
            if key not in text_index:
                text_index[key] = len(unique_texts)
                unique_texts.append(text)
            lookup.append(text_index[key])
        unique_vectors = self.encoder.encode_texts(unique_texts, batch_size=32, show_progress=False)
        unique_scores = np.clip(np.dot(unique_vectors, query_vec), 0.0, 1.0)
        predicate_semantic = np.asarray([unique_scores[i] for i in lookup[: len(rows)]], dtype="float32")
        evidence_semantic = np.asarray([unique_scores[i] for i in lookup[len(rows):]], dtype="float32")

        relation_terms = relation_intent_terms(plan)
        anchors = relation_anchor_terms(plan)
        terms = high_value_query_terms(plan)
        target_events = set(plan.get("target_event_types") or [])
        slots = plan.get("slots") or {}

        order_index = {id(row): idx for idx, row in enumerate(rows)}
        grouped: Dict[str, Dict[str, Any]] = {}
        for row, level, route, slot_detail in pool:
            uid = compact_text(row.get("evidence_uid"))
            if not uid:
                continue
            idx = order_index[id(row)]
            matches = slot_detail.get("slot_matches") or {}
            requested = [k for k in profile.slot_weights if compact_text(slots.get(k))]
            strong_matches = [
                k for k in requested
                if (matches.get(k) or {}).get("status") in {"exact", "alias"}
            ]
            strong_coverage = len(strong_matches) / max(1, len(requested))

            lexical_relation = _lexical_relation_score(row, relation_terms)
            relation_score = max(lexical_relation, float(predicate_semantic[idx]))
            features = {
                "slot": float(slot_detail["slot_score"]),
                "evidence": float(evidence_semantic[idx]),
                "coverage": float(slot_detail["required_slot_coverage"]),
                "relation": float(relation_score),
                "anchor": float(_lexical_anchor_score(row, anchors)),
                "strong": float(strong_coverage),
                "term": min(1.0, len(query_hits(row, terms)) / 3.0),
                "event": 1.0 if compact_text(row.get("event_type_name")) in target_events else 0.0,
                "consensus": 1.0 if uid in consensus_uids else 0.0,
            }
            if KG_KG_SCORE_MODE == "legacy":
                base = (
                    _LEGACY_RELATION_WEIGHTS["anchor"] * features["anchor"]
                    + _LEGACY_RELATION_WEIGHTS["relation"] * features["relation"]
                    + _LEGACY_RELATION_WEIGHTS["slot"] * features["slot"]
                    + _LEGACY_RELATION_WEIGHTS["evidence"] * features["evidence"]
                ) / _LEGACY_RELATION_NORMALIZER
            else:
                base = sum(UNIFIED_KG_WEIGHTS.get(name, 0.0) * value for name, value in features.items())
            penalty = KG_RELAX_PENALTIES[min(level, len(KG_RELAX_PENALTIES) - 1)]
            # 用未截断分排序：多数特征容易同时饱和（如 slot/anchor/relation 都=1），
            # 若先 clip 到 1.0 会产生大量并列，破坏名次融合。对外仍输出 [0,1]。
            raw = base * (1.0 - penalty)
            raw = _apply_conflict_penalty(raw, slot_detail)
            final = max(0.0, min(1.0, raw))

            current = grouped.get(uid)
            fact = {
                "fact_id": row.get("fact_id"),
                "fact_key": compact_text(row.get("fact_key")),
                "s": row.get("s"),
                "p": row.get("p"),
                "o": row.get("o"),
                "qualifiers": row.get("qualifiers") or {},
                "score": round(final, 6),
            }
            if current is None:
                grouped[uid] = {
                    "row": row,
                    "level": level,
                    "score": final,
                    "raw": raw,
                    "features": features,
                    "routes": {route},
                    "facts": [fact],
                }
                continue
            current["facts"].append(fact)
            current["routes"].add(route)
            if raw > current["raw"]:
                current["row"] = row
                current["score"] = final
                current["raw"] = raw
                current["features"] = features
                current["level"] = level

        ordered = sorted(grouped.values(), key=lambda x: x["raw"], reverse=True)
        candidates: List[Dict[str, Any]] = []
        for group in ordered[:top_k]:
            row = group["row"]
            candidates.append(make_candidate(
                evidence_uid=row.get("evidence_uid"),
                evidence_text=row.get("evidence_text", ""),
                source_view=VIEW_KG,
                view_score=round(group["score"], 6),
                doc_id=row.get("doc_id"),
                chunk_id=row.get("chunk_id"),
                chunk_uid=row.get("chunk_uid", ""),
                keypoint_uid=row.get("keypoint_uid", ""),
                event_type_name=row.get("event_type_name", ""),
                pdf_page_start=row.get("pdf_page_start"),
                pdf_page_end=row.get("pdf_page_end"),
                pdf_pages=row.get("pdf_pages") or [],
                pdf_page_exact=bool(row.get("pdf_page_exact")),
                page_status=row.get("page_status", ""),
                matched_facts=group["facts"][:10],
                matched_routes=sorted(group["routes"]),
                reasons=[f"kg_score={group['score']:.4f}", f"relax={group['level']}"],
                extra={
                    "features": {k: round(v, 6) for k, v in group["features"].items()},
                    "relax_level": int(group["level"]),
                    "routes": sorted(group["routes"]),
                    "matcher": "unified_graph_evidence_scorer",
                },
            ))
        log(
            self.verbose, "OK", "STEP-04/05 KG", "图证据视图检索完成",
            **stats, candidates=len(candidates), returned=len(candidates),
            elapsed=f"{time.time()-started:.3f}s",
        )
        return candidates


__all__ = [
    "KGEvidenceViewRetriever",
    "UNIFIED_KG_WEIGHTS",
    "KG_RELAX_PENALTIES",
    "KG_KG_CONFLICT_MODE",
    "runtime_params",
]
