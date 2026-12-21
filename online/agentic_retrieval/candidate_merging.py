from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from .step_00_schemas import candidate_text_key, compact_text, unique_keep_order


LIST_FIELDS = (
    "matched_facts",
    "matched_fact_ids",
    "matched_relations",
    "matched_routes",
    "matched_vector_routes",
    "matched_vector_route_families",
    "matched_query_variants",
    "relation_paths",
    "reasons",
    "source_views",
    "doc_ids",
    "chunk_uids",
    "section_chunk_uids",
    "event_types",
    "sub_question_ids",
    "sub_questions",
    "source_questions",
    "question_scopes",
)

MAX_DICT_FIELDS = (
    "route_scores",
    "view_scores",
    "view_rrf_scores",
    "view_quality_factors",
    "view_coverage_factors",
)

MIN_DICT_FIELDS = ("view_ranks", "view_priorities")


def candidate_all_evidence_uids(candidate: Dict[str, Any]) -> List[str]:
    """Return every original Evidence UID represented by a candidate."""
    values: List[Any] = [
        candidate.get("evidence_uid"),
        candidate.get("primary_evidence_uid"),
    ]
    values.extend(candidate.get("all_evidence_uids") or [])
    values.extend(candidate.get("merged_evidence_uids") or [])
    return unique_keep_order([compact_text(value) for value in values if compact_text(value)])


def set_candidate_uid_fields(candidate: Dict[str, Any], uids: Iterable[Any]) -> None:
    """Set the canonical/alias UID fields without changing the representative UID."""
    primary = compact_text(candidate.get("evidence_uid") or candidate.get("primary_evidence_uid"))
    all_uids = unique_keep_order(
        [primary]
        + [compact_text(value) for value in uids if compact_text(value)]
    )
    candidate["evidence_uid"] = primary
    candidate["primary_evidence_uid"] = primary
    candidate["all_evidence_uids"] = all_uids
    candidate["merged_evidence_uids"] = [uid for uid in all_uids if uid != primary]


def _merge_numeric_dict(target: Dict[str, Any], source: Dict[str, Any], *, take_min: bool) -> Dict[str, Any]:
    out = dict(target or {})
    for key, value in (source or {}).items():
        if key not in out:
            out[key] = value
            continue
        try:
            out[key] = min(float(out[key]), float(value)) if take_min else max(float(out[key]), float(value))
        except (TypeError, ValueError):
            pass
    return out


def merge_candidate_metadata(primary: Dict[str, Any], alias: Dict[str, Any]) -> Dict[str, Any]:
    """Merge provenance from an equal-text alias into the higher-ranked record."""
    all_uids = candidate_all_evidence_uids(primary) + candidate_all_evidence_uids(alias)
    set_candidate_uid_fields(primary, all_uids)

    for field in LIST_FIELDS:
        primary[field] = unique_keep_order((primary.get(field) or []) + (alias.get(field) or []))

    for field in MAX_DICT_FIELDS:
        primary[field] = _merge_numeric_dict(primary.get(field) or {}, alias.get(field) or {}, take_min=False)
    for field in MIN_DICT_FIELDS:
        primary[field] = _merge_numeric_dict(primary.get(field) or {}, alias.get(field) or {}, take_min=True)
    # A repeated Evidence remains usable when at least one retrieval scope
    # considers it conflict-free.  Coverage keeps the strongest observation.
    if "has_hard_conflict" in primary or "has_hard_conflict" in alias:
        primary["has_hard_conflict"] = bool(primary.get("has_hard_conflict")) and bool(
            alias.get("has_hard_conflict")
        )
    if "required_slot_coverage" in primary or "required_slot_coverage" in alias:
        primary["required_slot_coverage"] = max(
            float(primary.get("required_slot_coverage", 0.0) or 0.0),
            float(alias.get("required_slot_coverage", 0.0) or 0.0),
        )

    keypoints = [
        primary.get("keypoint_uid"),
        *(primary.get("merged_keypoint_uids") or []),
        alias.get("keypoint_uid"),
        *(alias.get("merged_keypoint_uids") or []),
    ]
    primary["merged_keypoint_uids"] = unique_keep_order(
        [compact_text(value) for value in keypoints if compact_text(value)]
    )
    return primary


def deduplicate_candidates_by_text(
    candidates: Iterable[Dict[str, Any]],
    *,
    top_k: Optional[int] = None,
    score_field: str = "view_score",
) -> List[Dict[str, Any]]:
    """Stable full-text de-duplication before Top-K truncation.

    The input is sorted by ``score_field`` first.  The highest-ranked record is
    retained as the representative Evidence UID; every equal-text UID is kept
    in ``all_evidence_uids`` (and aliases in ``merged_evidence_uids``).
    """
    ranked = [dict(candidate) for candidate in candidates if compact_text(candidate.get("evidence_uid"))]
    ranked.sort(key=lambda item: float(item.get(score_field, 0.0) or 0.0), reverse=True)

    by_text: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for candidate in ranked:
        set_candidate_uid_fields(candidate, candidate_all_evidence_uids(candidate))
        text_key = candidate_text_key(candidate)
        # Empty evidence text must not collapse unrelated records.
        key = f"text:{text_key}" if text_key else f"uid:{candidate['evidence_uid']}"
        if key not in by_text:
            by_text[key] = candidate
            order.append(key)
        else:
            merge_candidate_metadata(by_text[key], candidate)

    result = [by_text[key] for key in order]
    return result if top_k is None else result[: max(0, int(top_k))]
