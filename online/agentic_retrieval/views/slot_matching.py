from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from kg_clean import config as cfg
from kg_clean.embedding import BGEEncoder

from ..candidate_merging import deduplicate_candidates_by_text
from ..domain_profiles import active_profile, profile_for_plan
from ..log_utils import log
from ..step_00_schemas import compact_text, loose_contains, norm_for_match, unique_keep_order


# 当前领域 profile 的配置快照（import 期求值）。
# 运行期请优先使用 profile_for_plan(plan)，以便同一进程混合处理不同领域。
_ACTIVE_PROFILE = active_profile()
ACTIVE_GENERIC_QUERY_TERMS = set(_ACTIVE_PROFILE.generic_query_terms)
ACTIVE_SLOT_WEIGHTS: Dict[str, float] = dict(_ACTIVE_PROFILE.slot_weights)
ACTIVE_CONFLICT_PENALTIES: Dict[str, float] = dict(_ACTIVE_PROFILE.conflict_penalties)

def _load_vector_rerank_weights() -> Dict[str, float]:
    """向量视图细排权重；可用 KG_VECTOR_RERANK_WEIGHTS_JSON 覆盖。"""
    weights = {"dense": 0.7, "slot": 0.3}
    raw = os.environ.get("KG_VECTOR_RERANK_WEIGHTS_JSON", "").strip()
    if raw:
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                for key in weights:
                    if key in loaded:
                        weights[key] = float(loaded[key])
        except Exception:
            pass
    return weights


# 向量视图细排权重（dense 归一化得分 + 槽位得分；冲突扣分单独相减）。
# 2026-10-06：由 0.61/0.39 调整为 0.7/0.3（向量相似度为主、槽位为辅）。
VECTOR_RERANK_WEIGHTS: Dict[str, float] = _load_vector_rerank_weights()

# 兼容别名（旧代码按这些名字引用）。
GENERIC_QUERY_TERMS = ACTIVE_GENERIC_QUERY_TERMS
SLOT_WEIGHTS = ACTIVE_SLOT_WEIGHTS
CONFLICT_PENALTIES = ACTIVE_CONFLICT_PENALTIES


@dataclass
class SlotMatch:
    slot: str
    status: str
    score: float
    query_value: str
    candidate_values: List[str] = field(default_factory=list)
    matched_value: str = ""
    source: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "slot": self.slot,
            "status": self.status,
            "score": round(float(self.score), 6),
            "query_value": self.query_value,
            "candidate_values": self.candidate_values,
            "matched_value": self.matched_value,
            "source": self.source,
        }


def _normalized(value: Any) -> str:
    return norm_for_match(compact_text(value))


def _contains_either(left: Any, right: Any) -> bool:
    """宽松包含判定（委托 step_00_schemas.loose_contains）。"""
    return loose_contains(left, right)


def _years(value: Any) -> List[int]:
    return [int(x) for x in re.findall(r"(?:19|20)\d{2}", compact_text(value))]


def _time_matches(query_value: str, candidate_value: str) -> bool:
    if _contains_either(query_value, candidate_value):
        return True
    query_years = _years(query_value)
    candidate_years = _years(candidate_value)
    if not query_years or not candidate_years:
        return False
    if any(y in candidate_years for y in query_years):
        return True
    if len(candidate_years) >= 2:
        lo, hi = min(candidate_years), max(candidate_years)
        return any(lo <= y <= hi for y in query_years)
    return False


def high_value_query_terms(plan: Dict[str, Any]) -> List[str]:
    profile = profile_for_plan(plan)
    slots = plan.get("slots") or {}
    # 槽位顺序即权重表顺序（农业场景下与改造前一致）。
    ordered = [slots.get(name) for name in profile.slot_weights]
    ordered.extend(plan.get("relation_hints") or [])
    ordered.extend(plan.get("query_terms") or [])
    out: List[str] = []
    for value in ordered:
        text = compact_text(value)
        if not text or len(text) < 2 or len(text) > 30 or text in profile.generic_query_terms:
            continue
        out.append(text)
    return unique_keep_order(out)[:24]


def build_query_variants(plan: Dict[str, Any]) -> List[Tuple[str, str]]:
    profile = profile_for_plan(plan)
    slots = plan.get("slots") or {}
    full = compact_text(plan.get("rewritten_question") or plan.get("original_question"))
    entity = " ".join(compact_text(slots.get(k)) for k in profile.query_variant_slots if compact_text(slots.get(k)))
    metric_parts = [slots.get(k) for k in profile.metric_variant_slots]
    metric_parts.extend(plan.get("relation_hints") or [])
    metric = " ".join(compact_text(x) for x in metric_parts if compact_text(x))
    variants: List[Tuple[str, str]] = []
    seen = set()
    for name, text in (("full", full), ("entity", entity), ("metric", metric)):
        key = _normalized(text)
        if not key or key in seen:
            continue
        seen.add(key)
        variants.append((name, text))
    return variants


def _primary_match(slot: str, query_value: str, candidate_value: str) -> bool:
    if slot == "time":
        return _time_matches(query_value, candidate_value)
    return _contains_either(query_value, candidate_value)


def match_slot(
    slot: str,
    query_value: str,
    primary_values: Sequence[str],
    fallback_text: str,
    *,
    conflict_penalties: Optional[Mapping[str, float]] = None,
) -> SlotMatch:
    penalties = ACTIVE_CONFLICT_PENALTIES if conflict_penalties is None else conflict_penalties
    query_value = compact_text(query_value)
    values = unique_keep_order([compact_text(x) for x in primary_values if compact_text(x)])
    if not query_value:
        return SlotMatch(slot, "not_requested", 0.0, "", values)

    for value in values:
        if _primary_match(slot, query_value, value):
            exact = _normalized(query_value) == _normalized(value)
            return SlotMatch(slot, "exact" if exact else "alias", 1.0 if exact else 0.9, query_value, values, value, f"fact.{slot}")

    if values and slot in penalties:
        return SlotMatch(slot, "conflict", -1.0, query_value, values, "", f"fact.{slot}")

    if _contains_either(query_value, fallback_text):
        return SlotMatch(slot, "text_mention", 0.55, query_value, values, query_value, "fact_spo_or_evidence")

    return SlotMatch(slot, "missing", 0.15, query_value, values)


def score_fact_slots(row: Dict[str, Any], plan: Dict[str, Any]) -> Dict[str, Any]:
    profile = profile_for_plan(plan)
    weights = profile.slot_weights
    penalties = profile.conflict_penalties
    slots = plan.get("slots") or {}
    q = row.get("qualifiers") or {}
    spo = " ".join(compact_text(row.get(k)) for k in ("s", "p", "o") if compact_text(row.get(k)))
    evidence_text = compact_text(row.get("evidence_text"))
    fallback = f"{spo} {evidence_text}".strip()
    matches: Dict[str, SlotMatch] = {}
    qualifier_slots = set(profile.graph_qualifier_fields)
    for slot in weights:
        if slot in qualifier_slots:
            primary = [q.get(slot)]
        else:
            primary = [row.get("s"), row.get("p"), row.get("o")]
        matches[slot] = match_slot(slot, compact_text(slots.get(slot)), primary, fallback,
                                   conflict_penalties=penalties)

    requested = [k for k in weights if compact_text(slots.get(k))]
    denominator = sum(weights[k] for k in requested) or 1.0
    positive = sum(weights[k] * max(0.0, matches[k].score) for k in requested)
    slot_score = positive / denominator
    conflict_penalty = sum(
        penalties.get(k, 0.0)
        for k in requested
        if matches[k].status == "conflict"
    )
    required = [k for k in profile.required_slots if compact_text(slots.get(k)) and k in matches]
    required_coverage = (
        sum(1 for k in required if matches[k].status in {"exact", "alias", "text_mention"}) / len(required)
        if required else 1.0
    )
    return {
        "slot_score": round(slot_score, 6),
        "conflict_penalty": round(conflict_penalty, 6),
        "required_slot_coverage": round(required_coverage, 6),
        "slot_matches": {k: v.as_dict() for k, v in matches.items() if v.status != "not_requested"},
        "has_hard_conflict": any(matches[k].status == "conflict" for k in profile.hard_conflict_slots if k in matches),
    }


class EvidenceSlotEnricher:
    """Batch-load Fact qualifiers for vector candidates using the imported graph schema."""

    def __init__(self, *, verbose: bool = True):
        self.verbose = verbose
        self._cache: Dict[str, List[Dict[str, Any]]] = {}

    def enrich(self, evidence_uids: Iterable[str]) -> Dict[str, List[Dict[str, Any]]]:
        uids = unique_keep_order([compact_text(x) for x in evidence_uids if compact_text(x)])
        missing = [uid for uid in uids if uid not in self._cache]
        if missing:
            from neo4j import GraphDatabase

            driver = GraphDatabase.driver(cfg.NEO4J_URI, auth=(cfg.NEO4J_USER, cfg.NEO4J_PASSWORD))
            loaded: Dict[str, List[Dict[str, Any]]] = {uid: [] for uid in missing}
            try:
                with driver.session(database=cfg.NEO4J_DATABASE) as session:
                    result = session.run(
                        """
                        MATCH (k:Keypoint)-[:HAS_EVIDENCE]->(e:Evidence)
                        WHERE e.uid IN $evidence_uids
                        OPTIONAL MATCH (e)-[:SUPPORTS_FACT]->(f:Fact)
                        RETURN k.uid AS keypoint_uid, e.uid AS evidence_uid,
                               e.text AS evidence_text, e.event_type_name AS event_type_name,
                               f.fact_id AS fact_id, f.s AS s, f.p AS p, f.o AS o,
                               f.crop AS crop, f.disease AS disease,
                               f.location AS location, f.time AS time
                        """,
                        evidence_uids=missing,
                    )
                    for record in result:
                        row = dict(record)
                        uid = compact_text(row.get("evidence_uid"))
                        if not uid or row.get("fact_id") is None:
                            continue
                        loaded.setdefault(uid, []).append({
                            "evidence_uid": uid,
                            "evidence_text": compact_text(row.get("evidence_text")),
                            "keypoint_uid": compact_text(row.get("keypoint_uid")),
                            "event_type_name": compact_text(row.get("event_type_name")),
                            "fact_id": row.get("fact_id"),
                            "s": compact_text(row.get("s")),
                            "p": compact_text(row.get("p")),
                            "o": compact_text(row.get("o")),
                            "qualifiers": {
                                "crop": compact_text(row.get("crop")),
                                "disease": compact_text(row.get("disease")),
                                "location": compact_text(row.get("location")),
                                "time": compact_text(row.get("time")),
                            },
                        })
            finally:
                driver.close()
            self._cache.update(loaded)
            log(self.verbose, "INFO", "SLOT-ENRICH", "Evidence 槽位批量补全完成", requested=len(missing), with_facts=sum(bool(v) for v in loaded.values()))
        return {uid: self._cache.get(uid, []) for uid in uids}


CONDITION_STATUS_VALUES = {
    "exact": 1.00,
    "alias": 0.90,
    "text_mention": 0.55,
    # 与旧 slot rerank 的 0.15 不同：缺失不提供正向奖励，避免无事实候选
    # 仅因“没有冲突”就从条件机制获益。
    "missing": 0.00,
    "conflict": -1.00,
}


def score_fact_condition(row: Dict[str, Any], plan: Dict[str, Any]) -> Dict[str, Any]:
    """计算单条事实与问题显式条件的兼容性。

    该函数复用 ``score_fact_slots`` 的槽位匹配结果，但使用独立口径：
    - ``missing`` 不奖励；
    - ``conflict`` 明确记负；
    - 只统计问题实际请求的槽位；
    - 同时返回加权覆盖率，供条件过滤/提权阈值使用。
    """
    profile = profile_for_plan(plan)
    detail = score_fact_slots(row, plan)
    matches = detail.get("slot_matches") or {}
    requested = [slot for slot in profile.slot_weights if slot in matches]
    if not requested:
        return {
            "condition_score": 0.0,
            "condition_coverage": 0.0,
            "condition_requested_slots": [],
            "condition_hit_slots": [],
            "condition_missing_slots": [],
            "condition_conflict_slots": [],
            "condition_status_counts": {},
            "has_hard_conflict": False,
            "condition_state": "no_conditions",
        }

    denominator = sum(float(profile.slot_weights[slot]) for slot in requested)
    if denominator <= 0.0:
        denominator = float(len(requested))
        weights = {slot: 1.0 for slot in requested}
    else:
        weights = {slot: float(profile.slot_weights[slot]) for slot in requested}

    weighted_score = 0.0
    weighted_coverage = 0.0
    hit_slots: List[str] = []
    missing_slots: List[str] = []
    conflict_slots: List[str] = []
    status_counts: Dict[str, int] = {}
    for slot in requested:
        status = compact_text((matches.get(slot) or {}).get("status")) or "missing"
        status_counts[status] = status_counts.get(status, 0) + 1
        value = CONDITION_STATUS_VALUES.get(status, 0.0)
        weighted_score += weights[slot] * value
        if status in {"exact", "alias", "text_mention"}:
            weighted_coverage += weights[slot]
            hit_slots.append(slot)
        elif status == "conflict":
            conflict_slots.append(slot)
        else:
            missing_slots.append(slot)

    condition_score = weighted_score / denominator
    condition_coverage = weighted_coverage / denominator
    hard_conflict = bool(detail.get("has_hard_conflict"))
    if hard_conflict:
        state = "conflict"
    elif condition_coverage >= 0.999999:
        state = "covered"
    elif hit_slots:
        state = "partial"
    else:
        state = "missing"

    return {
        "condition_score": round(condition_score, 6),
        "condition_coverage": round(condition_coverage, 6),
        "condition_requested_slots": requested,
        "condition_hit_slots": hit_slots,
        "condition_missing_slots": missing_slots,
        "condition_conflict_slots": conflict_slots,
        "condition_status_counts": status_counts,
        "has_hard_conflict": hard_conflict,
        "condition_state": state,
    }


def _candidate_condition_from_facts(
    facts: Sequence[Dict[str, Any]],
    plan: Dict[str, Any],
) -> Dict[str, Any]:
    """从候选证据关联的多条事实中选取最有利的条件证据。"""
    if not facts:
        return {
            "condition_score": 0.0,
            "condition_coverage": 0.0,
            "condition_requested_slots": [],
            "condition_hit_slots": [],
            "condition_missing_slots": [],
            "condition_conflict_slots": [],
            "condition_status_counts": {},
            "has_hard_conflict": False,
            "condition_state": "no_fact",
            "condition_fact_count": 0,
        }

    scored = [score_fact_condition(fact, plan) for fact in facts]
    non_conflicting = [row for row in scored if not row.get("has_hard_conflict")]
    # 只要存在一条不违反硬条件的事实，就不把整条证据判为冲突；否则冲突
    # 事实也不应被一条“无事实”候选掩盖。
    candidates = non_conflicting or scored
    best = max(
        candidates,
        key=lambda row: (
            float(row.get("condition_score", 0.0)),
            float(row.get("condition_coverage", 0.0)),
        ),
    )
    out = dict(best)
    out["has_hard_conflict"] = not bool(non_conflicting)
    out["condition_fact_count"] = len(facts)
    return out


def apply_condition_aware_rerank(
    candidates: List[Dict[str, Any]],
    plan: Dict[str, Any],
    *,
    enricher: EvidenceSlotEnricher,
    mode: str = "off",
    lam: float = 0.02,
    min_coverage: float = 0.0,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """向量候选上的条件感知后处理。

    - ``filter``：删除仅与硬条件冲突的候选；
    - ``soft``：在原始排序分上加入 ``lam * condition_score``；
    - ``rerank``：先过滤硬冲突，再做软提权。

    与旧 ``rerank_vector_candidates`` 不同，本函数不重写基础 dense/RRF 分数，
    也不会给 ``missing`` 状态正向奖励。所有中间字段保留在候选中，便于审计。
    """
    mode = (mode or "off").strip().lower()
    if mode == "filter_soft":
        mode = "rerank"
    if mode not in {"off", "filter", "soft", "rerank"}:
        raise ValueError(f"未知条件感知模式: {mode}")
    if mode == "off" or not candidates:
        return candidates

    profile = profile_for_plan(plan)
    requested_slots = [
        slot
        for slot in profile.slot_weights
        if compact_text((plan.get("slots") or {}).get(slot))
    ]
    if not requested_slots:
        return candidates

    fact_map = enricher.enrich(c.get("evidence_uid") for c in candidates)
    enriched: List[Dict[str, Any]] = []
    hard_conflicts = 0
    for candidate in candidates:
        item = dict(candidate)
        facts = fact_map.get(item.get("evidence_uid"), [])
        detail = _candidate_condition_from_facts(facts, plan)
        item["base_view_score"] = round(float(item.get("view_score", 0.0)), 6)
        item.update(detail)
        if detail.get("has_hard_conflict"):
            hard_conflicts += 1
            item["reasons"] = unique_keep_order((item.get("reasons") or []) + [
                "condition_hard_conflict"
            ])
        enriched.append(item)

    kept = enriched
    filtered = 0
    if mode in {"filter", "rerank"}:
        non_conflicting = [c for c in enriched if not c.get("has_hard_conflict")]
        if non_conflicting:
            kept = non_conflicting
            filtered = len(enriched) - len(non_conflicting)
        else:
            log(
                verbose,
                "WARN",
                "STEP-03 VECTOR",
                "条件过滤会清空候选池，已自动退回未过滤排序",
                candidates=len(enriched),
            )

    promoted = 0
    if mode in {"soft", "rerank"}:
        lambda_value = max(0.0, float(lam))
        min_coverage_value = min(1.0, max(0.0, float(min_coverage)))
        for item in kept:
            score = float(item.get("condition_score", 0.0))
            coverage = float(item.get("condition_coverage", 0.0))
            if score > 0.0 and coverage + 1e-12 >= min_coverage_value:
                bonus = lambda_value * score
                item["condition_bonus"] = round(bonus, 6)
                item["view_score"] = round(
                    float(item.get("base_view_score", item.get("view_score", 0.0))) + bonus,
                    6,
                )
                item["reasons"] = unique_keep_order((item.get("reasons") or []) + [
                    f"condition_bonus={bonus:.4f}",
                    f"condition_score={score:.3f}",
                ])
                promoted += 1
            else:
                item["condition_bonus"] = 0.0

    kept.sort(
        key=lambda row: (
            -float(row.get("view_score", 0.0)),
            -float(row.get("base_view_score", 0.0)),
            compact_text(row.get("evidence_uid")),
        )
    )
    deduped = deduplicate_candidates_by_text(kept, score_field="view_score")
    log(
        verbose,
        "OK",
        "STEP-03 VECTOR",
        "条件感知后处理完成",
        mode=mode,
        lambda_value=float(lam),
        min_coverage=float(min_coverage),
        input_candidates=len(candidates),
        explicit_slots=len(requested_slots),
        hard_conflicts=hard_conflicts,
        filtered=filtered,
        promoted=promoted,
        returned=len(deduped),
    )
    return deduped


def rerank_vector_candidates(
    candidates: List[Dict[str, Any]],
    plan: Dict[str, Any],
    *,
    encoder: BGEEncoder,
    enricher: EvidenceSlotEnricher,
    top_k: int,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """向量候选细排：dense 归一化得分 + 槽位得分 - 冲突扣分。

    ``encoder`` 仅保留以兼容既有调用签名，已不参与打分。
    """
    if not candidates:
        return []
    fact_map = enricher.enrich(c.get("evidence_uid") for c in candidates)
    dense_values = [float(c.get("view_score", 0.0)) for c in candidates]
    dense_min, dense_max = min(dense_values), max(dense_values)
    dense_span = max(dense_max - dense_min, 1e-9)

    out: List[Dict[str, Any]] = []
    for idx, candidate in enumerate(candidates):
        item = dict(candidate)
        facts = fact_map.get(item.get("evidence_uid"), [])
        scored_facts = [(score_fact_slots(f, plan), f) for f in facts]
        best_detail, best_fact = max(scored_facts, key=lambda x: x[0]["slot_score"] - x[0]["conflict_penalty"], default=({
            "slot_score": 0.15, "conflict_penalty": 0.0, "required_slot_coverage": 0.0,
            "slot_matches": {}, "has_hard_conflict": False,
        }, None))
        dense_score = (dense_values[idx] - dense_min) / dense_span if len(candidates) > 1 else 1.0
        final = (
            VECTOR_RERANK_WEIGHTS["dense"] * dense_score
            + VECTOR_RERANK_WEIGHTS["slot"] * float(best_detail["slot_score"])
            - float(best_detail["conflict_penalty"])
        )
        item["view_score"] = round(max(0.0, final), 6)
        item["dense_score"] = round(dense_score, 6)
        item.update(best_detail)
        if best_fact:
            item["matched_facts"] = [{
                "fact_id": best_fact.get("fact_id"),
                "s": best_fact.get("s"), "p": best_fact.get("p"), "o": best_fact.get("o"),
                "qualifiers": best_fact.get("qualifiers") or {},
                "score": item["view_score"],
            }]
        item["reasons"] = unique_keep_order((item.get("reasons") or []) + [
            f"dense={dense_score:.3f}",
            f"slots={best_detail['slot_score']:.3f}",
            f"conflict_penalty={best_detail['conflict_penalty']:.3f}",
        ])
        out.append(item)

    out.sort(key=lambda x: x.get("view_score", 0.0), reverse=True)
    all_deduped = deduplicate_candidates_by_text(out, score_field="view_score")
    deduped = all_deduped[:top_k]
    log(verbose, "OK", "STEP-03 VECTOR", "槽位感知细排完成", input_candidates=len(candidates), unique_texts=len(all_deduped), returned=len(deduped), hard_conflicts=sum(bool(x.get("has_hard_conflict")) for x in out))
    return deduped
