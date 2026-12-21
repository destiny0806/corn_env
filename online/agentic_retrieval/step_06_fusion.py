from __future__ import annotations

import os
from typing import Any, Dict, List

from kg_clean import config as cfg

from . import graph_coverage
from .evaluation import candidate_chunk_uid_set
from .candidate_merging import (
    deduplicate_candidates_by_text,
    merge_candidate_metadata,
    set_candidate_uid_fields,
)
from .log_utils import log, log_section, preview
from .step_00_schemas import (
    candidate_text_key,
    compact_text,
    unique_keep_order,
    uid_sort_key,
)


def _with_scope_metadata(
    candidate: Dict[str, Any],
    *,
    view: str,
) -> Dict[str, Any]:
    """Normalize scalar retrieval provenance into mergeable list fields."""
    item = dict(candidate)
    item["source_view"] = view

    list_pairs = (
        ("question_scope", "question_scopes"),
        ("sub_question_id", "sub_question_ids"),
        ("sub_question", "sub_questions"),
        ("doc_id", "doc_ids"),
        ("chunk_uid", "chunk_uids"),
        ("event_type_name", "event_types"),
    )
    for scalar_field, list_field in list_pairs:
        values = list(item.get(list_field) or [])
        scalar = item.get(scalar_field)
        if scalar is not None and compact_text(scalar):
            values.append(scalar)
        item[list_field] = unique_keep_order(values)
    return item


def _deduplicate_view_rows_before_rrf(
    view: str,
    rows: List[Dict[str, Any]],
    *,
    dedup_same_text: bool,
) -> List[Dict[str, Any]]:
    """Merge repeated Evidence in one view before assigning RRF ranks.

    Main-question, sub-question, and secondary-retrieval hits with the same
    Evidence UID become one row.  The highest view_score remains the
    representative while provenance is retained.
    """
    ranked = [
        _with_scope_metadata(
            row,
            view=view,
        )
        for row in (rows or [])
        if compact_text(row.get("evidence_uid"))
    ]
    ranked.sort(
        key=lambda row: float(row.get("view_score", 0.0) or 0.0),
        reverse=True,
    )

    by_uid: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for row in ranked:
        uid = compact_text(row.get("evidence_uid"))
        set_candidate_uid_fields(row, [uid])
        if uid not in by_uid:
            by_uid[uid] = row
            order.append(uid)
        else:
            merge_candidate_metadata(by_uid[uid], row)

    unique_rows = [by_uid[uid] for uid in order]
    if dedup_same_text:
        unique_rows = deduplicate_candidates_by_text(
            unique_rows,
            score_field="view_score",
        )
    unique_rows.sort(
        key=lambda row: float(row.get("view_score", 0.0) or 0.0),
        reverse=True,
    )
    return unique_rows


def _collapse_fusion_rows_to_chunks(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collapse evidence-level fused rows into one row per chunk_uid.

    Chunk-level evaluation counts every chunk once, so keeping several
    evidences of the same chunk inside the fusion top-k spends ranking slots
    on chunks that are already counted.  The input must already be sorted by
    ``final_score`` descending, so the first row seen for a chunk is its
    strongest evidence and becomes the representative.  Rows without any
    chunk_uid are passed through unchanged.

    Chunk identity is derived with the same helper the chunk-level evaluator
    uses (``candidate_chunk_uid_set``), so the fusion exit sees exactly the
    chunk set that is scored downstream.  Relying on ``chunk_uids``/
    ``chunk_uid`` alone silently dropped path-view rows whose chunk has to be
    recovered from the evidence uid, which starved the graph-coverage reorder.
    """
    by_chunk: Dict[str, Dict[str, Any]] = {}
    out: List[Dict[str, Any]] = []
    for row in rows:
        chunk_uids = sorted(candidate_chunk_uid_set(row))
        if not chunk_uids:
            out.append(row)
            continue
        for chunk_uid in chunk_uids:
            current = by_chunk.get(chunk_uid)
            if current is None:
                item = dict(row)
                item["chunk_uid"] = chunk_uid
                item["chunk_uids"] = [chunk_uid]
                item["chunk_collapsed"] = True
                item["collapsed_evidence_uids"] = unique_keep_order(
                    list(row.get("all_evidence_uids") or []) + [row.get("evidence_uid")]
                )
                by_chunk[chunk_uid] = item
                out.append(item)
            else:
                current["collapsed_evidence_uids"] = unique_keep_order(
                    list(current.get("collapsed_evidence_uids") or [])
                    + list(row.get("all_evidence_uids") or [])
                    + [row.get("evidence_uid")]
                )
    return out


def fuse_candidates(
    candidates_by_view: Dict[str, List[Dict[str, Any]]],
    plan: Dict[str, Any],
    *,
    top_k: int = 10,
    consensus_step: float | None = None,
    consensus_cap: float | None = None,
    subquestion_step: float = 0.04,
    subquestion_cap: float = 0.12,
    rrf_k: int | None = None,
    fusion_mode: str | None = None,
    view_weights: Dict[str, float] | None = None,
    dedup_same_text: bool = True,
    collapse_to_chunk: bool | None = None,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Fuse evidence candidates while preserving the legacy implementation.

    ``simple_rrf`` is the default for new runs.  It uses the de-duplicated
    within-view rank, the configurable global view weight, cross-view
    consensus, and hard-conflict suppression.  ``legacy`` reproduces the
    previous behavior for rollback.
    """
    mode = compact_text(fusion_mode or cfg.FUSION_MODE).lower()
    if mode not in {"legacy", "simple_rrf"}:
        raise ValueError(f"未知 fusion_mode={mode!r}; 可选 legacy/simple_rrf")
    effective_weights = dict(cfg.FUSION_VIEW_WEIGHTS)
    if view_weights:
        effective_weights.update({
            compact_text(key): max(0.0, float(value))
            for key, value in view_weights.items()
            if compact_text(key)
        })
    rrf_k = cfg.FUSION_RRF_K if rrf_k is None else int(rrf_k)
    if collapse_to_chunk is None:
        collapse_to_chunk = os.getenv("KG_FUSION_CHUNK_COLLAPSE", "0") == "1"
    if consensus_step is None:
        consensus_step = cfg.FUSION_CONSENSUS_STEP if mode == "simple_rrf" else 0.08
    if consensus_cap is None:
        consensus_cap = cfg.FUSION_CONSENSUS_CAP if mode == "simple_rrf" else 0.20

    flat: List[Dict[str, Any]] = []
    raw_input_count = sum(len(rows or []) for rows in candidates_by_view.values())
    pre_rank_counts: Dict[str, int] = {}
    if verbose:
        log_section(True, "STEP-06 FUSION", "开始融合多视图候选证据")
        log(True, "INFO", "STEP-06 FUSION", "输入视图统计", **{f"{view}_count": len(rows or []) for view, rows in candidates_by_view.items()})
    for view, rows in candidates_by_view.items():
        ranked_rows = (
            _deduplicate_view_rows_before_rrf(
                view,
                rows or [],
                dedup_same_text=dedup_same_text,
            )
            if mode == "simple_rrf"
            else sorted(
                rows or [],
                key=lambda x: float(x.get("view_score", 0.0)),
                reverse=True,
            )
        )
        pre_rank_counts[view] = len(ranked_rows)
        for rank, row in enumerate(ranked_rows, start=1):
            c = dict(row)
            configured_weight = max(
                0.0,
                float(effective_weights.get(view, 1.0)),
            )
            # legacy 模式历史上不乘全局视图权重（其优先级乘子恒为 1.0），保持原语义。
            weight = configured_weight if mode == "simple_rrf" else 1.0
            c["source_view"] = view
            c["configured_view_weight"] = round(configured_weight, 6)
            c["effective_view_weight"] = round(weight, 6)
            c["view_rank"] = rank
            quality = max(0.0, min(1.0, float(c.get("view_score", 0.0))))
            coverage = max(0.0, min(1.0, float(c.get("required_slot_coverage", 0.5))))
            if mode == "simple_rrf":
                quality_factor = 1.0
                coverage_factor = 0.0 if c.get("has_hard_conflict") else 1.0
            else:
                quality_factor = 0.20 + 0.80 * quality
                coverage_factor = 0.50 + 0.50 * coverage
                if c.get("has_hard_conflict"):
                    coverage_factor = 0.0
            c["quality_factor"] = round(quality_factor, 6)
            c["coverage_factor"] = round(coverage_factor, 6)
            c["weighted_score"] = (
                weight * quality_factor * coverage_factor
                / (max(1, int(rrf_k)) + rank)
            )
            flat.append(c)

    by_uid: Dict[str, Dict[str, Any]] = {}
    dropped_empty_uid = 0
    for c in flat:
        uid = compact_text(c.get("evidence_uid"))
        if not uid:
            dropped_empty_uid += 1
            continue
        b = by_uid.setdefault(uid, {
            "base": c,
            "view_scores": {},
            "view_ranks": {},
            "view_rrf_scores": {},
            "view_quality_factors": {},
            "view_coverage_factors": {},
            "view_configured_weights": {},
            "view_effective_weights": {},
            "views": set(),
            "routes": set(),
            "facts": [],
            "reasons": [],
            "doc_ids": set(),
            "chunk_uids": set(),
            "event_types": set(),
            "sub_question_ids": set(),
            "sub_questions": set(),
            "source_questions": set(),
            "question_scopes": set(),
            "best_weighted": 0.0,
            "best_raw": 0.0,
        })
        view = c.get("source_view")
        b["views"].add(view)
        b["view_scores"][view] = max(float(b["view_scores"].get(view, 0)), float(c.get("view_score", 0)))
        old_rank = b["view_ranks"].get(view)
        if old_rank is None or int(c.get("view_rank", 10**9)) < old_rank:
            b["view_ranks"][view] = int(c.get("view_rank"))
            b["view_rrf_scores"][view] = float(c.get("weighted_score", 0))
            b["view_quality_factors"][view] = float(c.get("quality_factor", 0))
            b["view_coverage_factors"][view] = float(c.get("coverage_factor", 0))
            b["view_configured_weights"][view] = float(
                c.get("configured_view_weight", 0)
            )
            b["view_effective_weights"][view] = float(
                c.get("effective_view_weight", 0)
            )
        b["routes"].update(c.get("matched_routes") or [view])
        b["facts"].extend(c.get("matched_facts") or [])
        b["reasons"].extend(c.get("reasons") or [])
        if c.get("doc_id") is not None:
            b["doc_ids"].add(c.get("doc_id"))
        b["doc_ids"].update(c.get("doc_ids") or [])
        if c.get("chunk_uid"):
            b["chunk_uids"].add(c.get("chunk_uid"))
        b["chunk_uids"].update(c.get("chunk_uids") or [])
        if c.get("event_type_name"):
            b["event_types"].add(c.get("event_type_name"))
        b["event_types"].update(c.get("event_types") or [])
        if c.get("sub_question_id"):
            b["sub_question_ids"].add(c.get("sub_question_id"))
        b["sub_question_ids"].update(c.get("sub_question_ids") or [])
        if c.get("sub_question"):
            b["sub_questions"].add(c.get("sub_question"))
        b["sub_questions"].update(c.get("sub_questions") or [])
        for q in c.get("source_questions") or []:
            if q:
                b["source_questions"].add(q)
        if c.get("question_scope"):
            b["question_scopes"].add(c.get("question_scope"))
        b["question_scopes"].update(c.get("question_scopes") or [])
        b["best_weighted"] = max(float(b["best_weighted"]), float(c.get("weighted_score", 0)))
        b["best_raw"] = max(float(b["best_raw"]), float(c.get("view_score", 0)))

    merged: List[Dict[str, Any]] = []
    for uid, b in by_uid.items():
        views = sorted(b["views"])
        if mode == "simple_rrf":
            consensus_bonus = min(
                consensus_cap,
                consensus_step * max(0, len(views) - 1),
            )
            subquestion_bonus = 0.0
        else:
            # Legacy behavior is retained exactly for rollback/comparison.
            consensus_bonus = 0.0
            subquestion_bonus = min(
                subquestion_cap,
                subquestion_step * len(b["sub_question_ids"]),
            )
        # 不再额外 ×100：RRF 分数与 consensus / subquestion 奖励保持同一量纲，
        # 否则 0.05~0.15 量级的奖励相对 1.6~3.3 的 RRF 会被压到几乎不可见。
        rrf_score = sum(float(x) for x in b["view_rrf_scores"].values())
        final_score = round(rrf_score + consensus_bonus + subquestion_bonus, 6)
        base = dict(b["base"])
        facts = []
        seen_fact = set()
        for f in sorted(b["facts"], key=lambda x: x.get("score", 0), reverse=True):
            fid = f.get("fact_id")
            key = fid if fid is not None else (f.get("s"), f.get("p"), f.get("o"))
            if key in seen_fact:
                continue
            seen_fact.add(key)
            facts.append(f)
        merged.append({
            "evidence_uid": uid,
            "evidence_text": base.get("evidence_text", ""),
            "pdf_page_start": base.get("pdf_page_start"),
            "pdf_page_end": base.get("pdf_page_end"),
            "pdf_pages": list(base.get("pdf_pages") or []),
            "pdf_page_exact": bool(base.get("pdf_page_exact")),
            "page_status": base.get("page_status", ""),
            "final_score": final_score,
            "best_view_score": round(float(b["best_raw"]), 6),
            "rrf_score": round(rrf_score, 6),
            "consensus_bonus": round(consensus_bonus, 6),
            "subquestion_bonus": round(subquestion_bonus, 6),
            "fusion_mode": mode,
            "fusion_view_weights": {
                view: round(float(effective_weights.get(view, 1.0)), 6)
                for view in views
            },
            "effective_view_weights": {
                view: round(float(b["view_effective_weights"].get(view, 0.0)), 6)
                for view in views
            },
            "source_views": views,
            "view_scores": b["view_scores"],
            "view_ranks": b["view_ranks"],
            "view_quality_factors": b["view_quality_factors"],
            "view_coverage_factors": b["view_coverage_factors"],
            "matched_routes": sorted(b["routes"]),
            # doc_id may arrive as int from Milvus rows and as str from other
            # views.  Sort by string form to avoid TypeError while preserving
            # the original values in the output.
            "doc_ids": sorted(list(b["doc_ids"]), key=lambda x: str(x)),
            "chunk_uids": sorted([x for x in b["chunk_uids"] if x], key=uid_sort_key),
            "event_types": sorted(list(b["event_types"])),
            "matched_facts": facts[:12],
            "matched_fact_ids": [f.get("fact_id") for f in facts[:30] if f.get("fact_id") is not None],
            "reasons": unique_keep_order(b["reasons"])[:30],
            "slot_status": "kept_even_if_partial_slot_match",
            "question_scopes": sorted(b["question_scopes"]),
            "source_questions": sorted(b["source_questions"]),
            "sub_question_ids": sorted(b["sub_question_ids"]),
            "sub_questions": sorted(b["sub_questions"]),
        })

    if dedup_same_text:
        merged = deduplicate_candidates_by_text(merged, score_field="final_score")
    else:
        for c in merged:
            set_candidate_uid_fields(c, [c.get("evidence_uid")])

    merged.sort(key=lambda x: x.get("final_score", 0), reverse=True)
    if collapse_to_chunk:
        evidence_rows = len(merged)
        merged = _collapse_fusion_rows_to_chunks(merged)
        if verbose:
            log(
                True, "INFO", "STEP-06 FUSION", "按 chunk 折叠（chunk 级评测口径）",
                evidence_rows=evidence_rows, chunk_rows=len(merged),
            )
    out = merged[:top_k]
    if graph_coverage.coverage_enabled():
        # 融合出口的图连通证据补全：先折叠到 chunk 粒度（评测单元），再按
        # final_score + λ·连通分 重排；头部 protect 条保序以保护 Hit@1。
        index_path = graph_coverage.coverage_index_path()
        index = graph_coverage.load_index(index_path) if index_path else None
        if index is None:
            if verbose:
                log(
                    True, "WARN", "STEP-06 FUSION",
                    "图连通补全已开启但 KG_GRAPH_INDEX 缺失，本次跳过",
                )
        else:
            before_rows = len(merged)
            sub_questions = plan.get("sub_questions") if isinstance(plan, dict) else None
            sub_question_count = len(sub_questions or [])
            min_subq = graph_coverage.coverage_min_subquestions()
            if sub_question_count < min_subq:
                # 单跳/单证据问题不做补全：没有第二条证据可补，重排只会把
                # 已排好的 gold 挤出 top-k。
                if verbose:
                    log(
                        True, "INFO", "STEP-06 FUSION",
                        "图连通证据补全按门控跳过",
                        sub_questions=sub_question_count, min_sub_questions=min_subq,
                    )
            else:
                # 只折叠下游实际会使用的候选窗口（merged[:top_k]），与离线标定时的
                # 候选池口径一致；若折叠全部候选会引入大量低分长尾，稀释重排效果。
                collapsed = _collapse_fusion_rows_to_chunks(merged[: max(0, int(top_k))])
                out = graph_coverage.reorder_for_graph_coverage(
                    collapsed,
                    top_k=top_k,
                    index=index,
                    lam=graph_coverage.coverage_lambda(),
                    protect=graph_coverage.coverage_protect(),
                )
                if verbose:
                    log(
                        True, "OK", "STEP-06 FUSION", "图连通证据补全完成",
                        fusion_rows=before_rows, chunk_rows=len(collapsed),
                        returned=len(out),
                        lam=graph_coverage.coverage_lambda(),
                        protect=graph_coverage.coverage_protect(),
                        index=index.path,
                    )
    if verbose:
        sub_hits = sum(
            1
            for c in flat
            if c.get("sub_question_id") or c.get("sub_question_ids")
        )
        log(True, "OK", "STEP-06 FUSION", "融合完成", fusion_mode=mode, view_weights=effective_weights, pre_rank_unique_counts=pre_rank_counts, rrf_k=rrf_k, raw_input_candidates=raw_input_count, ranked_candidates=len(flat), dropped_empty_uid=dropped_empty_uid, unique_evidence=len(by_uid), after_text_dedup=len(merged), final_returned=len(out), sub_question_candidates=sub_hits, top_k=top_k, dedup_same_text=dedup_same_text)
        for i, c in enumerate(out[:8], start=1):
            print("-" * 80)
            print(f"[{i}] evidence_uid={c['evidence_uid']} final_score={c['final_score']} views={c['source_views']}")
            print(f"    view_scores={c['view_scores']} sub_questions={c.get('sub_question_ids')}")
            print(f"    event_types={c.get('event_types')} doc_ids={c.get('doc_ids')} chunk_uids={c.get('chunk_uids')}")
            print(f"    text={c.get('evidence_text','')[:180]}")
    return out
