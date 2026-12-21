from __future__ import annotations

import json
import time
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

from kg_clean import config as cfg

from ..candidate_merging import deduplicate_candidates_by_text
from ..domain_profiles import DomainProfile, active_profile, profile_for_plan
from ..log_utils import log, preview
from ..step_00_schemas import (
    compact_text,
    loose_contains,
    make_candidate,
    safe_json_loads,
    unique_keep_order,
)
from .slot_matching import high_value_query_terms, score_fact_slots

def contains_loose(text: Any, term: Any) -> bool:
    """宽松包含判定（委托 step_00_schemas.loose_contains，按语言选择匹配规则）。"""
    return loose_contains(text, term)

def join_row_text(row: Dict[str, Any], *, profile: Optional[DomainProfile] = None) -> str:
    prof = profile or active_profile()
    q = row.get("qualifiers") or {}
    parts = [row.get("s"), row.get("p"), row.get("o")]
    parts.extend(q.get(key) for key in prof.graph_qualifier_fields)
    parts.extend([row.get("evidence_text"), row.get("event_type_name")])
    return " ".join(compact_text(x) for x in parts if compact_text(x))

def relation_hits(row: Dict[str, Any], relation_hints: Iterable[str]) -> List[str]:
    text = " ".join([
        compact_text(row.get("p")),
        compact_text(row.get("s")),
        compact_text(row.get("o")),
        compact_text(row.get("evidence_text")),
    ])
    return [x for x in relation_hints if x and contains_loose(text, x)]

def query_hits(row: Dict[str, Any], query_terms: Iterable[str]) -> List[str]:
    text = join_row_text(row)
    hits = []
    for term in query_terms:
        term = compact_text(term)
        if len(term) < 2:
            continue
        if contains_loose(text, term):
            hits.append(term)
    return unique_keep_order(hits)

def entity_constraint_priority(
    row: Dict[str, Any],
    plan: Dict[str, Any],
) -> Tuple[Tuple[float, ...], Dict[str, Any], List[str]]:
    """Build a lexicographic, constraint-first priority for the entity view.

    Explicit crop/disease/location/time conflicts are rejected by the caller.
    Remaining rows are ordered by coverage and match quality before semantic
    tie-breakers.  The tuple avoids collapsing heterogeneous constraints into
    another manually weighted sum.
    """
    slot_detail = score_fact_slots(row, plan)
    matches = slot_detail.get("slot_matches") or {}
    requested = [
        key for key in ("crop", "disease", "location", "time", "subject", "object")
        if compact_text((plan.get("slots") or {}).get(key))
    ]
    hard_slots = [
        key for key in ("crop", "disease", "location", "time")
        if compact_text((plan.get("slots") or {}).get(key))
    ]
    hard_conflicts = [
        key for key in hard_slots
        if (matches.get(key) or {}).get("status") == "conflict"
    ]
    strong_matches = [
        key for key in requested
        if (matches.get(key) or {}).get("status") in {"exact", "alias"}
    ]
    text_matches = [
        key for key in requested
        if (matches.get(key) or {}).get("status") == "text_mention"
    ]
    target_event_types = set(plan.get("target_event_types") or [])
    event_score = 1.0 if compact_text(row.get("event_type_name")) in target_event_types else 0.0
    qh = query_hits(row, high_value_query_terms(plan))
    requested_count = max(1, len(requested))
    strong_coverage = len(strong_matches) / requested_count
    mention_coverage = (len(strong_matches) + len(text_matches)) / requested_count
    priority = (
        0.0 if hard_conflicts else 1.0,
        float(slot_detail["required_slot_coverage"]),
        round(strong_coverage, 6),
        round(mention_coverage, 6),
        float(slot_detail["slot_score"]),
        event_score,
        float(len(qh)),
        float(row.get("coarse_score") or 0.0),
    )
    breakdown = {
        "ranking_strategy": "constraint_first_lexicographic",
        "priority_vector": list(priority),
        "required_slot_coverage": float(slot_detail["required_slot_coverage"]),
        "strong_slot_coverage": round(strong_coverage, 6),
        "mention_slot_coverage": round(mention_coverage, 6),
        "slot_score": float(slot_detail["slot_score"]),
        "slot_matches": matches,
        "hard_conflict_slots": hard_conflicts,
        "has_hard_conflict": bool(hard_conflicts),
        "event_score": event_score,
        "query_term_hits": qh,
    }
    reasons = [
        "entity_constraint_first",
        f"required_slot_coverage={slot_detail['required_slot_coverage']:.3f}",
        f"strong_slot_coverage={strong_coverage:.3f}",
        f"mention_slot_coverage={mention_coverage:.3f}",
    ]
    if strong_matches:
        reasons.append("strong_slots=" + "/".join(strong_matches))
    if text_matches:
        reasons.append("text_mention_slots=" + "/".join(text_matches))
    if event_score:
        reasons.append(f"event_type:{compact_text(row.get('event_type_name'))}")
    if qh:
        reasons.append("query_terms=" + "/".join(qh[:10]))
    if hard_conflicts:
        reasons.append("hard_conflicts=" + "/".join(hard_conflicts))
    return priority, breakdown, reasons

def fetch_fact_rows(plan: Dict[str, Any], *, candidate_limit: int = 1200, mode: str = "entity", verbose: bool = True) -> List[Dict[str, Any]]:
    try:
        from neo4j import GraphDatabase
    except Exception as exc:
        raise RuntimeError("请先安装 neo4j：pip install neo4j") from exc

    query_terms = high_value_query_terms(plan)
    relation_hints = [compact_text(x) for x in (plan.get("relation_hints") or []) if compact_text(x)]
    target_event_types = [compact_text(x) for x in (plan.get("target_event_types") or []) if compact_text(x)]
    slots = plan.get("slots") or {}
    profile = profile_for_plan(plan)
    # Cypher 里引用的参数受图 schema 约束（公共图与农业图同构），故参数名单固定；
    # 领域差异体现在“这些参数取哪些槽位”和是否存在约束上。
    slot_params = {k: compact_text(slots.get(k)) for k in ("crop", "disease", "location", "time", "subject", "object")}
    has_constraints = bool(query_terms) or any(compact_text(slots.get(k)) for k in profile.slot_weights)

    cypher = """
    MATCH (k:Keypoint)-[:HAS_EVIDENCE]->(e:Evidence)
    MATCH (e)-[:SUPPORTS_FACT]->(f:Fact)
    WITH k, e, f,
         toLower(coalesce(f.s,'') + ' ' + coalesce(f.p,'') + ' ' + coalesce(f.o,'') + ' ' +
                 coalesce(f.crop,'') + ' ' + coalesce(f.disease,'') + ' ' +
                 coalesce(f.location,'') + ' ' + coalesce(f.time,'') + ' ' +
                 coalesce(e.text,'') + ' ' + coalesce(e.event_type_name,'')) AS hay
    WITH k, e, f, hay,
         CASE WHEN $location <> '' AND toLower(coalesce(f.location,'')) CONTAINS toLower($location) THEN 4
              WHEN $location <> '' AND toLower(coalesce(e.text,'')) CONTAINS toLower($location) THEN 2 ELSE 0 END AS location_hit,
         CASE WHEN $time <> '' AND toLower(coalesce(f.time,'')) CONTAINS toLower($time) THEN 3
              WHEN $time <> '' AND toLower(coalesce(e.text,'')) CONTAINS toLower($time) THEN 1 ELSE 0 END AS time_hit,
         CASE WHEN $disease <> '' AND toLower(coalesce(f.disease,'') + ' ' + coalesce(f.s,'') + ' ' + coalesce(f.o,'')) CONTAINS toLower($disease) THEN 3
              WHEN $disease <> '' AND toLower(coalesce(e.text,'')) CONTAINS toLower($disease) THEN 1 ELSE 0 END AS disease_hit,
         CASE WHEN $crop <> '' AND toLower(coalesce(f.crop,'') + ' ' + coalesce(f.s,'') + ' ' + coalesce(f.o,'')) CONTAINS toLower($crop) THEN 2
              WHEN $crop <> '' AND toLower(coalesce(e.text,'')) CONTAINS toLower($crop) THEN 1 ELSE 0 END AS crop_hit,
         CASE WHEN $subject <> '' AND hay CONTAINS toLower($subject) THEN 2 ELSE 0 END AS subject_hit,
         CASE WHEN $object <> '' AND hay CONTAINS toLower($object) THEN 1 ELSE 0 END AS object_hit,
         size([t IN $query_terms WHERE hay CONTAINS toLower(t)]) AS term_hits,
         CASE WHEN any(t IN $target_event_types WHERE toLower(coalesce(e.event_type_name,'')) = toLower(t)) THEN 1 ELSE 0 END AS event_hit
    WITH k, e, f,
         location_hit + time_hit + disease_hit + crop_hit + subject_hit + object_hit + term_hits AS relevance_hits,
         location_hit + time_hit + disease_hit + crop_hit + subject_hit + object_hit + term_hits + event_hit AS coarse_score
    WHERE relevance_hits > 0 OR (NOT $has_constraints AND coarse_score > 0)
    RETURN
      e.uid AS evidence_uid,
      e.text AS evidence_text,
      e.doc_id AS doc_id,
      e.chunk_id AS chunk_id,
      k.uid AS keypoint_uid,
      e.event_type_name AS event_type_name,
      e.pdf_page_start AS pdf_page_start,
      e.pdf_page_end AS pdf_page_end,
      e.pdf_pages AS pdf_pages,
      e.pdf_page_exact AS pdf_page_exact,
      e.page_status AS page_status,
      f.fact_id AS fact_id,
      f.fact_key AS fact_key,
      f.s AS s,
      f.p AS p,
      f.o AS o,
      f.crop AS crop,
      f.disease AS disease,
      f.location AS location,
      f.time AS time,
      coarse_score AS coarse_score
    ORDER BY coarse_score DESC, evidence_uid, fact_id
    LIMIT $limit
    """

    params = {
        "query_terms": query_terms,
        "relation_hints": relation_hints,
        "target_event_types": target_event_types,
        **slot_params,
        "has_constraints": has_constraints,
        "limit": int(candidate_limit),
    }
    log(verbose, "START", "NEO4J", "Neo4j 宽召回", uri=cfg.NEO4J_URI, database=cfg.NEO4J_DATABASE, mode=mode, limit=candidate_limit, query_terms_count=len(query_terms), relation_hints_count=len(relation_hints), target_event_types=target_event_types)
    start = time.time()
    driver = GraphDatabase.driver(cfg.NEO4J_URI, auth=(cfg.NEO4J_USER, cfg.NEO4J_PASSWORD))
    rows: List[Dict[str, Any]] = []
    try:
        with driver.session(database=cfg.NEO4J_DATABASE) as session:
            session.run("RETURN 1").single()
            result = session.run(cypher, params)
            for r in result:
                q = {
                    "crop": compact_text(r.get("crop")),
                    "disease": compact_text(r.get("disease")),
                    "location": compact_text(r.get("location")),
                    "time": compact_text(r.get("time")),
                }
                rows.append({
                    "evidence_uid": compact_text(r.get("evidence_uid")),
                    "evidence_text": compact_text(r.get("evidence_text")),
                    "doc_id": r.get("doc_id"),
                    "chunk_id": r.get("chunk_id"),
                    "chunk_uid": f"{r.get('doc_id')}_{r.get('chunk_id')}" if r.get("doc_id") is not None and r.get("chunk_id") is not None else "",
                    "keypoint_uid": compact_text(r.get("keypoint_uid")),
                    "event_type_name": compact_text(r.get("event_type_name")),
                    "pdf_page_start": r.get("pdf_page_start"),
                    "pdf_page_end": r.get("pdf_page_end"),
                    "pdf_pages": list(r.get("pdf_pages") or []),
                    "pdf_page_exact": bool(r.get("pdf_page_exact")),
                    "page_status": compact_text(r.get("page_status")),
                    "fact_id": r.get("fact_id"),
                    "fact_key": compact_text(r.get("fact_key")),
                    "s": compact_text(r.get("s")),
                    "p": compact_text(r.get("p")),
                    "o": compact_text(r.get("o")),
                    "qualifiers": q,
                    "coarse_score": float(r.get("coarse_score") or 0.0),
                })
    finally:
        driver.close()
    log(verbose, "OK", "NEO4J", "Neo4j 宽召回完成", rows=len(rows), elapsed=f"{time.time()-start:.3f}s")
    return rows

def rows_to_candidates(rows: List[Dict[str, Any]], plan: Dict[str, Any], *, source_view: str, mode: str, top_k: int = 10, verbose: bool = True) -> List[Dict[str, Any]]:
    """Constraint-first entity ranking (only mode="entity" is used)."""
    if mode != "entity":
        raise ValueError(f'rows_to_candidates 只支持 mode="entity"，收到 {mode!r}')
    return _entity_rows_to_candidates(
        rows,
        plan,
        source_view=source_view,
        top_k=top_k,
        verbose=verbose,
    )


def _entity_rows_to_candidates(
    rows: List[Dict[str, Any]],
    plan: Dict[str, Any],
    *,
    source_view: str,
    top_k: int,
    verbose: bool,
) -> List[Dict[str, Any]]:
    """Constraint-first entity ranking, grouped by unique Evidence."""
    grouped: Dict[str, Dict[str, Any]] = {}
    rejected_conflicts = 0

    for row in rows:
        uid = compact_text(row.get("evidence_uid"))
        if not uid:
            continue
        priority, breakdown, reasons = entity_constraint_priority(row, plan)
        if breakdown["has_hard_conflict"]:
            rejected_conflicts += 1
            continue
        fact = {
            "fact_id": row.get("fact_id"),
            "s": row.get("s"),
            "p": row.get("p"),
            "o": row.get("o"),
            "qualifiers": row.get("qualifiers") or {},
            "constraint_priority": list(priority),
            "score_breakdown": breakdown,
            "reasons": reasons,
        }
        current = grouped.get(uid)
        if current is None:
            grouped[uid] = {
                "row": row,
                "priority": priority,
                "breakdown": breakdown,
                "facts": [fact],
                "reasons": list(reasons),
                "relations": {compact_text(row.get("p"))} if compact_text(row.get("p")) else set(),
            }
            continue

        current["facts"].append(fact)
        current["reasons"].extend(reasons)
        if compact_text(row.get("p")):
            current["relations"].add(compact_text(row.get("p")))
        if priority > current["priority"]:
            current["row"] = row
            current["priority"] = priority
            current["breakdown"] = breakdown

    ordered = sorted(grouped.values(), key=lambda x: x["priority"], reverse=True)
    denominator = max(1, len(ordered))
    candidates: List[Dict[str, Any]] = []
    for rank, group in enumerate(ordered, start=1):
        row = group["row"]
        # Numeric score is derived only from the constraint-first rank.  The
        # actual entity ordering is determined by the priority tuple above.
        rank_score = (denominator - rank + 1) / denominator
        facts = sorted(
            group["facts"],
            key=lambda x: tuple(x.get("constraint_priority") or []),
            reverse=True,
        )
        candidates.append(make_candidate(
            evidence_uid=row.get("evidence_uid"),
            evidence_text=row.get("evidence_text", ""),
            source_view=source_view,
            view_score=round(rank_score, 6),
            doc_id=row.get("doc_id"),
            chunk_id=row.get("chunk_id"),
            chunk_uid=row.get("chunk_uid", ""),
            keypoint_uid=row.get("keypoint_uid", ""),
            event_type_name=row.get("event_type_name", ""),
            matched_facts=facts[:10],
            matched_routes=[source_view],
            reasons=unique_keep_order(group["reasons"]),
            extra={
                "ranking_strategy": "constraint_first_lexicographic",
                "constraint_rank": rank,
                "constraint_priority": list(group["priority"]),
                "score_breakdown": group["breakdown"],
                "slot_matches": group["breakdown"].get("slot_matches", {}),
                "required_slot_coverage": group["breakdown"].get("required_slot_coverage", 0.0),
                "strong_slot_coverage": group["breakdown"].get("strong_slot_coverage", 0.0),
                "has_hard_conflict": False,
                "matched_fact_ids": [x.get("fact_id") for x in facts[:20]],
                "matched_relations": sorted(group["relations"]),
            },
        ))

    unique = deduplicate_candidates_by_text(
        candidates,
        score_field="view_score",
    )
    result = unique[:top_k]
    log(
        verbose, "OK", "NEO4J", "实体约束优先排序完成",
        input_rows=len(rows), rejected_conflict_rows=rejected_conflicts,
        grouped_evidence=len(grouped), unique_texts=len(unique), returned=len(result),
    )
    return result
