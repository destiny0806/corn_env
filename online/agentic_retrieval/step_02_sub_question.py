from __future__ import annotations

import copy
import json
from typing import Any, Dict, List

from .domain_profiles import active_profile
from .log_utils import log, preview
from .step_00_schemas import (
    DEFAULT_SLOTS,
    compact_text,
    hydrate_plan,
    unique_keep_order,
)

def build_sub_question_plans(parent_plan: Dict[str, Any], *, max_sub_questions: int = 3, verbose: bool = True) -> List[Dict[str, Any]]:
    """Build independent retrieval plans for sub_questions.

    The LLM planner may return structured sub_questions. This function inherits
    parent slots / view priorities and lets each sub-question override them.
    """
    raw_subs = parent_plan.get("sub_questions") or []
    profile = active_profile()
    plans: List[Dict[str, Any]] = []
    parent_question = compact_text(parent_plan.get("original_question") or parent_plan.get("rewritten_question"))
    parent_rewritten = compact_text(parent_plan.get("rewritten_question") or parent_question)
    log(
        verbose,
        "START",
        "STEP-02 SUBQ",
        "开始构造子问题检索计划",
        raw_sub_questions=len(raw_subs),
        max_sub_questions=max_sub_questions,
        parent_preview=preview(parent_rewritten, 160),
    )

    for idx, sq in enumerate(raw_subs[:max_sub_questions], start=1):
        if isinstance(sq, str):
            sq = {
                "sub_question_id": f"sq{idx}",
                "sub_question": sq,
                "rewritten_question": sq,
            }
        if not isinstance(sq, dict):
            log(verbose, "WARN", "STEP-02 SUBQ", "跳过非法子问题结构", index=idx, value_type=type(sq).__name__)
            continue

        sub_question = compact_text(sq.get("sub_question") or sq.get("question") or sq.get("rewritten_question"))
        if not sub_question:
            log(verbose, "WARN", "STEP-02 SUBQ", "跳过空子问题", index=idx)
            continue
        # avoid repeated full-question retrieval as a sub-question
        if sub_question == parent_question or sub_question == parent_rewritten:
            log(verbose, "INFO", "STEP-02 SUBQ", "跳过与主问题重复的子问题", index=idx, sub_question=preview(sub_question, 120))
            continue

        # Sub-questions inherit only the profile's identity/context slots.
        # Inheriting the parent's subject/object made an occurrence-time
        # sub-question carry unrelated wind-speed constraints from the main
        # question; public profiles inherit nothing.
        slots = dict(DEFAULT_SLOTS)
        parent_slots = parent_plan.get("slots") or {}
        for key in profile.inherit_slots:
            if compact_text(parent_slots.get(key)):
                slots[key] = compact_text(parent_slots.get(key))
        for k, v in (sq.get("slots") or {}).items():
            if k in DEFAULT_SLOTS and compact_text(v):
                slots[k] = compact_text(v)

        target_event_types = sq.get("target_event_types") or parent_plan.get("target_event_types") or []
        relation_hints = unique_keep_order(
            (sq.get("relation_hints") or [])
            or (parent_plan.get("relation_hints") or [])
        )
        sub_query_terms = sq.get("query_terms") or []
        query_terms = unique_keep_order(
            sub_query_terms
            + [sub_question, compact_text(sq.get("rewritten_question") or sub_question)]
            + [v for v in slots.values() if v]
            + ([] if sub_query_terms else (parent_plan.get("query_terms") or [])[:8])
        )

        raw_plan = {
            "original_question": parent_question,
            "rewritten_question": compact_text(sq.get("rewritten_question") or sub_question),
            "need_clarification": False,
            "clarifying_question": "",
            "intent": compact_text(sq.get("intent") or parent_plan.get("intent") or "general_question"),
            "answer_type": compact_text(sq.get("answer_type") or parent_plan.get("answer_type") or "evidence_based_answer"),
            "slots": slots,
            "target_event_types": target_event_types,
            "relation_hints": relation_hints,
            "query_terms": query_terms,
            "sub_questions": [],
        }
        plan = hydrate_plan(raw_plan, question=sub_question)
        plan["is_sub_question"] = True
        plan["sub_question_id"] = compact_text(sq.get("sub_question_id") or sq.get("id") or f"sq{idx}")
        plan["sub_question"] = sub_question
        plan["parent_question"] = parent_question
        plans.append(plan)
        log(
            verbose,
            "OK",
            "STEP-02 SUBQ",
            "子问题计划已生成",
            sub_question_id=plan.get("sub_question_id"),
            intent=plan.get("intent"),
            target_event_types=plan.get("target_event_types"),
            query_terms_count=len(plan.get("query_terms") or []),
            question=preview(plan.get("rewritten_question"), 160),
        )

    log(verbose, "DONE", "STEP-02 SUBQ", "子问题检索计划构造完成", generated=len(plans), skipped=max(0, min(len(raw_subs), max_sub_questions) - len(plans)))
    return plans

def tag_sub_question_candidates(candidates: List[Dict[str, Any]], sub_plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Tag candidates so fusion/generation can know which sub-question recalled them."""
    out: List[Dict[str, Any]] = []
    sq_id = compact_text(sub_plan.get("sub_question_id"))
    sq_text = compact_text(sub_plan.get("sub_question") or sub_plan.get("rewritten_question"))
    for row in candidates or []:
        item = dict(row)
        item["question_scope"] = "sub_question"
        item["sub_question_id"] = sq_id
        item["sub_question"] = sq_text
        item["source_questions"] = unique_keep_order((item.get("source_questions") or []) + [sq_text])
        item["reasons"] = unique_keep_order((item.get("reasons") or []) + [f"sub_question:{sq_id}"])
        out.append(item)
    return out

def tag_main_question_candidates(candidates: List[Dict[str, Any]], plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    q = compact_text(plan.get("rewritten_question") or plan.get("original_question"))
    out: List[Dict[str, Any]] = []
    for row in candidates or []:
        item = dict(row)
        item["question_scope"] = "main_question"
        item["source_questions"] = unique_keep_order((item.get("source_questions") or []) + [q])
        out.append(item)
    return out

def compact_sub_plans_for_output(sub_plans: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in sub_plans:
        rows.append({
            "sub_question_id": p.get("sub_question_id"),
            "sub_question": p.get("sub_question"),
            "rewritten_question": p.get("rewritten_question"),
            "intent": p.get("intent"),
            "answer_type": p.get("answer_type"),
            "slots": p.get("slots"),
            "target_event_types": p.get("target_event_types"),
            "relation_hints": p.get("relation_hints"),
            "query_terms": p.get("query_terms"),
        })
    return rows
