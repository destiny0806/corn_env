from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Mapping

from kg_clean.lang import LANG_ZH, RETRIEVAL_LANGUAGE_DIRECTIVE, needs_language_directive
from kg_clean.llm_client import chat_json

from .domain_profiles import active_profile
from .log_utils import log, log_section
from .step_00_schemas import compact_text, unique_keep_order


# 与 planner 一致：领域角色名由 profile 提供，公共领域不再自称"作物病虫害"。
SYSTEM_PROMPT_TEMPLATE = """你是{scenario}知识图谱问答系统的证据验证智能体。
你只能输出一个严格 JSON 对象，不能输出 Markdown 代码块、解释、前缀或后缀。
所有布尔字段必须使用 true/false，所有 UID 字段必须是字符串数组。"""

# 农业场景的兼容别名，取值与模板渲染结果逐字相同。
SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(scenario="作物病虫害")


def system_prompt() -> str:
    """按当前领域 profile 渲染审核器系统提示词。"""
    return SYSTEM_PROMPT_TEMPLATE.format(scenario=active_profile().system_scenario)

DEFAULT_LLM_SCHEMA_ATTEMPTS = 3


def _as_list(value: Any) -> List[Any]:
    """将常见的单值、元组、集合或 JSON 数组字符串统一转换为列表。"""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set)):
        return list(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text)
            except (TypeError, ValueError, json.JSONDecodeError):
                return [value]
            return parsed if isinstance(parsed, list) else [parsed]
        return [value]
    return [value]


def _as_bool(value: Any, default: bool = False) -> bool:
    """避免 bool("false") == True 造成审核状态反转。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "是", "需要", "通过"}:
            return True
        if normalized in {"false", "0", "no", "n", "否", "不需要", "未通过"}:
            return False
    return default


def _text_list(value: Any) -> List[str]:
    return unique_keep_order(
        compact_text(item)
        for item in _as_list(value)
        if compact_text(item)
    )


def _compact_result_for_llm(item: Dict[str, Any], idx: int) -> Dict[str, Any]:
    facts = []
    for fact in _as_list(item.get("matched_facts"))[:5]:
        if not isinstance(fact, Mapping):
            continue
        facts.append({
            "fact_id": fact.get("fact_id"),
            "s": fact.get("s"),
            "p": fact.get("p"),
            "o": fact.get("o"),
            "qualifiers": fact.get("qualifiers"),
            "score": fact.get("score"),
        })

    evidence_uid = compact_text(item.get("evidence_uid"))
    return {
        "rank": idx,
        "evidence_uid": evidence_uid,
        "primary_evidence_uid": compact_text(
            item.get("primary_evidence_uid") or evidence_uid
        ),
        "merged_evidence_uids": _text_list(item.get("merged_evidence_uids")),
        "all_evidence_uids": _text_list(
            item.get("all_evidence_uids") or [evidence_uid]
        ),
        "evidence_text": item.get("evidence_text"),
        "final_score": item.get("final_score"),
        "source_views": _text_list(item.get("source_views")),
        "event_types": _text_list(item.get("event_types")),
        "doc_ids": _as_list(item.get("doc_ids")),
        "chunk_uids": _text_list(item.get("chunk_uids")),
        "matched_facts": facts,
        "sub_question_ids": _text_list(item.get("sub_question_ids")),
        "sub_questions": _text_list(item.get("sub_questions")),
        "source_questions": _text_list(item.get("source_questions")),
        "reasons": _text_list(item.get("reasons"))[:10],
    }


def build_audit_prompt(plan: Dict[str, Any], fused_results: List[Dict[str, Any]]) -> str:
    rows = [
        _compact_result_for_llm(item, index)
        for index, item in enumerate(fused_results[:15], start=1)
    ]
    directive_line = ""
    if needs_language_directive(plan.get("rewritten_question") or plan.get("original_question")):
        directive_line = f"8. {RETRIEVAL_LANGUAGE_DIRECTIVE[LANG_ZH]}\n"
    return f"""
请审核检索融合后的证据是否足以回答用户问题。

审核目标：
1. 不要因为槽位不完全一致就直接丢弃证据；如果证据能回答问题或提供必要上下文，可标为 soft_keep。
2. 如果证据明显无关、条件冲突或不能支持所问结论，标为 drop。
3. 发现矛盾冲突时，记录 conflict_groups。
4. 如果证据不足，need_secondary_retrieval=true，并给出简短、可检索的 secondary_query_terms。
5. keep、soft_keep、drop 中只能填写候选证据提供的 evidence_uid、primary_evidence_uid、merged_evidence_uids 或 all_evidence_uids。
6. 同一证据不能同时出现在多个分类中；若确实冲突，drop 优先于 keep，keep 优先于 soft_keep。
7. 不要输出长篇解释。
{directive_line}
任务计划：
{json.dumps(plan, ensure_ascii=False, indent=2)}

融合证据：
{json.dumps(rows, ensure_ascii=False, indent=2)}

只允许输出下面这个 JSON 对象：
{{
  "passed": true,
  "need_secondary_retrieval": false,
  "secondary_reason": "",
  "secondary_query_terms": [],
  "keep_evidence_uids": [],
  "soft_keep_evidence_uids": [],
  "drop_evidence_uids": [],
  "conflict_groups": [
    {{
      "topic": "冲突主题",
      "evidence_uids": [],
      "description": "简短说明"
    }}
  ],
  "issues": []
}}

硬性要求：
- 顶层必须是 JSON object。
- passed 和 need_secondary_retrieval 必须是 JSON 布尔值。
- 所有 *_uids 和 secondary_query_terms、issues 必须是 JSON 数组。
- 不得输出 JSON 之外的任何内容。
""".strip()


def _candidate_alias_map(
    fused_results: List[Dict[str, Any]],
) -> Dict[str, str]:
    """把主 UID、合并 UID 和别名 UID 映射到当前候选的 evidence_uid。"""
    alias_to_primary: Dict[str, str] = {}
    for item in fused_results:
        primary = compact_text(item.get("evidence_uid"))
        if not primary:
            continue
        aliases = [
            primary,
            item.get("primary_evidence_uid"),
            *_as_list(item.get("merged_evidence_uids")),
            *_as_list(item.get("all_evidence_uids")),
        ]
        for alias in aliases:
            normalized = compact_text(alias)
            if normalized:
                alias_to_primary[normalized] = primary
    return alias_to_primary


def _normalize_uid_list(
    value: Any,
    alias_to_primary: Dict[str, str],
) -> List[str]:
    normalized: List[str] = []
    for item in _as_list(value):
        uid = compact_text(item)
        if not uid:
            continue
        primary = alias_to_primary.get(uid)
        if primary:
            normalized.append(primary)
    return unique_keep_order(normalized)


def _normalize_conflict_groups(
    value: Any,
    alias_to_primary: Dict[str, str],
) -> List[Dict[str, Any]]:
    groups: List[Dict[str, Any]] = []
    for item in _as_list(value):
        if not isinstance(item, Mapping):
            continue
        evidence_uids = _normalize_uid_list(
            item.get("evidence_uids"),
            alias_to_primary,
        )
        topic = compact_text(item.get("topic"))
        description = compact_text(item.get("description"))
        if topic or description or evidence_uids:
            groups.append({
                "topic": topic,
                "evidence_uids": evidence_uids,
                "description": description,
            })
    return groups


def _rule_audit(
    plan: Dict[str, Any],
    fused_results: List[Dict[str, Any]],
    *,
    min_results: int = 3,
) -> Dict[str, Any]:
    target_event_types = set(_text_list(plan.get("target_event_types")))
    issues: List[str] = []
    keep_uids: List[str] = []
    soft_keep_uids: List[str] = []

    for item in fused_results:
        uid = compact_text(item.get("evidence_uid"))
        if not uid:
            continue
        event_types = set(_text_list(item.get("event_types")))
        has_target_event = bool(
            target_event_types and event_types & target_event_types
        )
        if target_event_types and not has_target_event:
            soft_keep_uids.append(uid)
        else:
            keep_uids.append(uid)

    audited_count = len(keep_uids) + len(soft_keep_uids)
    need_secondary = False
    secondary_reason = ""

    if audited_count < min_results:
        need_secondary = True
        secondary_reason = "too_few_evidence"
    elif target_event_types:
        top_target_count = sum(
            1
            for item in fused_results[:5]
            if set(_text_list(item.get("event_types"))) & target_event_types
        )
        if top_target_count == 0:
            need_secondary = True
            secondary_reason = "top_results_missing_target_event_type"

    if need_secondary:
        issues.append(secondary_reason)

    return {
        "passed": audited_count > 0,
        "need_secondary_retrieval": need_secondary,
        "secondary_reason": secondary_reason,
        "secondary_query_terms": [],
        "keep_evidence_uids": unique_keep_order(keep_uids),
        "soft_keep_evidence_uids": unique_keep_order(soft_keep_uids),
        "drop_evidence_uids": [],
        "conflict_groups": [],
        "issues": issues,
    }


def _normalize_audit_response(
    raw_audit: Any,
    plan: Dict[str, Any],
    fused_results: List[Dict[str, Any]],
    *,
    min_results: int,
) -> Dict[str, Any]:
    """校验并标准化 LLM/规则审核结果。

    这里既负责 Schema 约束，也负责把模型返回的别名 UID 转回候选主 UID。
    """
    if not isinstance(raw_audit, Mapping):
        raise ValueError("audit 结果必须是 JSON 对象")

    alias_to_primary = _candidate_alias_map(fused_results)

    keep = _normalize_uid_list(
        raw_audit.get("keep_evidence_uids"),
        alias_to_primary,
    )
    soft = _normalize_uid_list(
        raw_audit.get("soft_keep_evidence_uids"),
        alias_to_primary,
    )
    drop = _normalize_uid_list(
        raw_audit.get("drop_evidence_uids"),
        alias_to_primary,
    )

    # 分类必须互斥：drop 优先，keep 次之，soft_keep 最后。
    drop_set = set(drop)
    keep = [uid for uid in keep if uid not in drop_set]
    keep_set = set(keep)
    soft = [
        uid
        for uid in soft
        if uid not in drop_set and uid not in keep_set
    ]

    if not keep and not soft and not drop:
        raise ValueError(
            "审核结果没有分类任何候选证据："
            "keep_evidence_uids/soft_keep_evidence_uids/"
            "drop_evidence_uids 均为空"
        )

    passed_default = bool(keep or soft)
    passed = _as_bool(raw_audit.get("passed"), passed_default)
    need_secondary = _as_bool(
        raw_audit.get("need_secondary_retrieval"),
        False,
    )
    secondary_reason = compact_text(raw_audit.get("secondary_reason"))

    if not keep and not soft:
        passed = False
        need_secondary = True
        secondary_reason = secondary_reason or "all_evidence_dropped"

    audited_count = len(keep) + len(soft)
    if audited_count < min_results:
        need_secondary = True
        secondary_reason = secondary_reason or "too_few_evidence"

    secondary_query_terms = _text_list(
        raw_audit.get("secondary_query_terms")
    )
    if need_secondary and not secondary_query_terms:
        secondary_query_terms = _text_list(plan.get("query_terms"))

    issues = _text_list(raw_audit.get("issues"))
    if need_secondary and secondary_reason:
        issues = unique_keep_order([*issues, secondary_reason])

    return {
        "passed": passed,
        "need_secondary_retrieval": need_secondary,
        "secondary_reason": secondary_reason,
        "secondary_query_terms": secondary_query_terms,
        "keep_evidence_uids": keep,
        "soft_keep_evidence_uids": soft,
        "drop_evidence_uids": drop,
        "conflict_groups": _normalize_conflict_groups(
            raw_audit.get("conflict_groups"),
            alias_to_primary,
        ),
        "issues": issues,
    }


def _call_audit_llm(
    plan: Dict[str, Any],
    fused_results: List[Dict[str, Any]],
    *,
    min_results: int,
    max_schema_attempts: int,
    verbose: bool,
) -> Dict[str, Any]:
    """把 JSON 解析和业务 Schema 校验放在同一个重试循环中。"""
    attempts = max(1, int(max_schema_attempts))
    base_prompt = build_audit_prompt(plan, fused_results)
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        prompt = base_prompt
        if last_error is not None:
            prompt += (
                "\n\n上一次输出没有通过结构校验："
                f"{type(last_error).__name__}: {last_error}\n"
                "请重新生成完整 JSON。不要解释，不要使用 Markdown。"
            )

        try:
            raw = chat_json(
                system_prompt(),
                prompt,
                max_tokens=2048,
                temperature=0.0,
            )
            return _normalize_audit_response(
                raw,
                plan,
                fused_results,
                min_results=min_results,
            )
        except Exception as exc:
            last_error = exc
            log(
                verbose,
                "WARN",
                "STEP-07 AUDIT",
                "LLM audit 结构校验失败",
                attempt=f"{attempt}/{attempts}",
                error=repr(exc),
            )

    assert last_error is not None
    raise ValueError(
        f"LLM audit 连续 {attempts} 次未返回合法审核结构：{last_error}"
    ) from last_error


def _apply_audit_labels(
    fused_results: List[Dict[str, Any]],
    audit: Dict[str, Any],
) -> List[Dict[str, Any]]:
    keep = set(_text_list(audit.get("keep_evidence_uids")))
    soft = set(_text_list(audit.get("soft_keep_evidence_uids")))
    drop = set(_text_list(audit.get("drop_evidence_uids")))

    audited: List[Dict[str, Any]] = []
    for item in fused_results:
        uid = compact_text(item.get("evidence_uid"))
        row = dict(item)

        if uid in drop:
            row["audit_label"] = "drop"
            row["audit_issues"] = ["llm_drop"]
            # 保持原有行为：drop 不进入答案阶段。
            continue

        if uid in keep:
            row["audit_label"] = "keep"
            row["audit_issues"] = []
        elif uid in soft:
            row["audit_label"] = "soft_keep"
            row["audit_issues"] = [
                "slot_or_event_partial_match_but_relevant"
            ]
        else:
            # LLM 可能漏掉个别 UID；保守保留，避免误删可用证据。
            row["audit_label"] = "soft_keep"
            row["audit_issues"] = [
                "not_explicitly_judged_but_preserved"
            ]
        audited.append(row)

    return audited


def audit_results(
    plan: Dict[str, Any],
    fused_results: List[Dict[str, Any]],
    *,
    min_results: int = 3,
    use_llm: bool = True,
    fallback_rule: bool = True,
    verbose: bool = True,
    llm_schema_attempts: int = DEFAULT_LLM_SCHEMA_ATTEMPTS,
) -> Dict[str, Any]:
    """审核融合证据。

    `llm_schema_attempts` 是模块级结构重试次数。底层 chat_json 仍负责
    HTTP/JSON 解析重试；本层额外负责业务 Schema 校验失败后的重新生成。
    """
    start = time.time()
    fused_results = list(fused_results or [])

    log_section(verbose, "STEP-07 AUDIT", "开始审核融合证据")
    log(
        verbose,
        "INFO",
        "STEP-07 AUDIT",
        "审核输入",
        fused_results=len(fused_results),
        min_results=min_results,
        use_llm=use_llm,
        fallback_rule=fallback_rule,
        llm_schema_attempts=llm_schema_attempts,
    )

    if not fused_results:
        audit = {
            "passed": False,
            "need_secondary_retrieval": True,
            "secondary_reason": "empty_results",
            "secondary_query_terms": _text_list(plan.get("query_terms")),
            "keep_evidence_uids": [],
            "soft_keep_evidence_uids": [],
            "drop_evidence_uids": [],
            "conflict_groups": [],
            "issues": ["empty_results"],
            "audited_results": [],
        }
        log(
            verbose,
            "WARN",
            "STEP-07 AUDIT",
            "无融合证据，需要二次检索",
            secondary_reason="empty_results",
        )
        return audit

    try:
        if use_llm:
            audit = _call_audit_llm(
                plan,
                fused_results,
                min_results=min_results,
                max_schema_attempts=llm_schema_attempts,
                verbose=verbose,
            )
            log(
                verbose,
                "OK",
                "STEP-07 AUDIT",
                "LLM audit 完成",
                elapsed=f"{time.time() - start:.3f}s",
            )
        else:
            audit = _normalize_audit_response(
                _rule_audit(
                    plan,
                    fused_results,
                    min_results=min_results,
                ),
                plan,
                fused_results,
                min_results=min_results,
            )
    except Exception as exc:
        if not fallback_rule:
            raise
        log(
            verbose,
            "WARN",
            "STEP-07 AUDIT",
            "LLM audit 失败，使用规则兜底",
            error=repr(exc),
        )
        audit = _normalize_audit_response(
            _rule_audit(
                plan,
                fused_results,
                min_results=min_results,
            ),
            plan,
            fused_results,
            min_results=min_results,
        )
        audit["issues"] = unique_keep_order([
            *audit.get("issues", []),
            f"llm_audit_failed:{type(exc).__name__}",
        ])

    audited_results = _apply_audit_labels(fused_results, audit)
    audit["audited_results"] = audited_results
    audit["passed"] = bool(audited_results) and bool(audit.get("passed", True))

    if verbose:
        log(
            True,
            "DONE",
            "STEP-07 AUDIT",
            "证据审核完成",
            passed=audit["passed"],
            need_secondary_retrieval=audit["need_secondary_retrieval"],
            reason=audit["secondary_reason"],
            keep=len(audit["keep_evidence_uids"]),
            soft_keep=len(audit["soft_keep_evidence_uids"]),
            drop=len(audit["drop_evidence_uids"]),
            audited_results=len(audited_results),
            elapsed=f"{time.time() - start:.3f}s",
        )
        if audit.get("conflict_groups"):
            print(f"  conflict_groups={len(audit['conflict_groups'])}")
        if audit["soft_keep_evidence_uids"]:
            print(
                "  注意：槽位不完全符合但仍可能回答问题的证据"
                "已保留为 soft_keep"
            )

    return audit


def build_secondary_question(
    plan: Dict[str, Any],
    audit: Dict[str, Any],
) -> str:
    question = compact_text(
        plan.get("rewritten_question") or plan.get("original_question")
    )
    extra_terms = " ".join(_text_list(audit.get("secondary_query_terms")))
    hints = " ".join(_text_list(plan.get("relation_hints")))
    events = " ".join(_text_list(plan.get("target_event_types")))

    slot_values: List[str] = []
    slots = plan.get("slots") or {}
    if isinstance(slots, Mapping):
        for value in slots.values():
            slot_values.extend(_text_list(value))
    slot_text = " ".join(unique_keep_order(slot_values))

    return compact_text(
        f"{question} {slot_text} {events} {hints} {extra_terms}"
    )
