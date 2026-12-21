from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

from kg_clean.lang import (
    LANG_ZH,
    RETRIEVAL_LANGUAGE_DIRECTIVE,
    needs_language_directive,
)
from kg_clean.llm_client import chat_json

from .domain_profiles import DomainProfile, active_profile
from .log_utils import log, preview
from .step_00_schemas import (
    DEFAULT_SLOTS,
    compact_text,
    hydrate_plan,
    unique_keep_order,
)

# 新代码请使用 system_prompt()；SYSTEM_PROMPT 保留为农业场景的兼容别名。
SYSTEM_PROMPT_TEMPLATE = (
    "你是{scenario}知识图谱问答系统的任务感知智能体。"
    "严格遵循用户实际询问范围，不得擅自扩展检索主题。只输出严格 JSON，不要解释。"
)
SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(scenario="作物病虫害")


def system_prompt() -> str:
    """按当前领域 profile 返回系统提示词。

    农业场景下 ``SYSTEM_PROMPT_TEMPLATE.format(scenario="作物病虫害")`` 与旧的
    硬编码 ``SYSTEM_PROMPT`` 逐字相同，因此这里统一走模板，行为不变。
    """
    return SYSTEM_PROMPT_TEMPLATE.format(scenario=active_profile().system_scenario)


def _render_slots_json(profile: DomainProfile, base_indent: str) -> str:
    """渲染提示词中的 slots JSON 片段。"""
    names = profile.slot_names()
    if not names:
        return "{}"
    inner = ",\n".join(f'{base_indent}  "{name}": ""' for name in names)
    return "{\n" + inner + "\n" + base_indent + "}"


def _render_requirements(profile: DomainProfile, question: str = "") -> str:
    """按 profile 渲染编号要求。

    模板本身不含任何领域词：槽位列表、事件类型、关系词示例、指代示例、
    复合需求示例全部来自 profile，新增领域无需改动本函数。
    """
    plan_fields = ["rewritten_question", "intent", "answer_type", "slots"]
    if profile.event_types:
        plan_fields.append("target_event_types")
    plan_fields += ["relation_hints", "query_terms"]

    items: List[str] = [
        (
            "检索范围必须严格对应用户明确询问的意图。用户未明确询问防治、防控、处置、"
            "药剂、施药或措施时，不得生成处置类 target_event_types、relation_hints、"
            "query_terms 或 sub_questions；不得把天气、症状、风险、机制类问题自动扩展成"
            "防治建议。"
        ),
        (
            "判断关键信息是否缺失。只有当缺少作物、病害、地区、生育期、时间等关键条件"
            "会阻碍可靠回答，并且当前问题和会话上下文都无法确定这些信息时，"
            "才设置 need_clarification=true。一次只追问最关键的 1～2 项，"
            "clarifying_question 要具体说明需要补充什么；如果问题可以独立回答，禁止机械追问。"
        ),
        (
            "判断问题是否信息充足。如果用户说“" + "、".join(profile.deixis_examples)
            + "”等指代不清，且无法从问题中确定具体对象，则 need_clarification=true，并给出 clarifying_question。"
        ) if profile.deixis_examples else (
            "判断问题是否信息充足。如果用户提问中存在指代不清，且无法从问题中确定具体对象，"
            "则 need_clarification=true，并给出 clarifying_question。"
        ),
        f"如果信息充足，生成 {'、'.join(plan_fields)}。",
        (
            "rewritten_question 必须把方言、田间口语和不规范表达改写为规范农业书面语，"
            "并统一作物、病害、症状、农事操作和药剂等术语；数字、剂量、单位、地点、"
            "否定关系和不确定语气必须原样保留。sub_questions 的 rewritten_question 同样适用。"
        ),
    ]
    # 提问语言与提示词语言不一致时才需要显式约束；一致时插入会扰动模型输出。
    if needs_language_directive(question):
        items.append(RETRIEVAL_LANGUAGE_DIRECTIVE[LANG_ZH])
    if profile.slot_names():
        items.append("slots 必须与知识图谱三元组限定字段兼容，字段固定为：\n   "
                     + "、".join(profile.slot_names()) + "。")
    else:
        items.append("本领域不设置领域槽位，slots 一律输出空对象 {}。")
    if profile.event_types:
        items.append("target_event_types 只能从这些事件类型中选择：" + "、".join(profile.event_types))
    if profile.relation_hint_examples:
        items.append("relation_hints 是关系谓词提示词，例如：" + "、".join(profile.relation_hint_examples) + "。")
    else:
        items.append("relation_hints 是关系谓词提示词，请给出可直接匹配图中谓词的简短词。")
    if profile.slot_names():
        items.append("query_terms 是检索扩写词，包含实体别名、槽位词、关系词、关键短语。")
    else:
        items.append("query_terms 是检索扩写词，包含实体别名、关系词、关键短语。")
    items.append(
        "如果问题包含" + "、".join(["多个并列意图", "多个对象", "比较", *profile.composite_examples])
        + "等复合需求，请拆成 1～3 个 sub_questions。"
    )
    sub_fields = (
        (["slots"] if profile.slot_names() else [])
        + (["event_type"] if profile.event_types else [])
        + ["relation_hints", "query_terms"]
    )
    items.append(
        "sub_questions 可以为空；如果不为空，每个子问题要尽量独立、可检索，并带上自己的 "
        + " / ".join(sub_fields) + "。"
    )
    items.append("如果只是单一关系问题，例如“A 和 B 是什么关系”，不要强行拆分。")
    return "\n".join(f"{idx}. {text}" for idx, text in enumerate(items, start=1))


def _render_weather_requirements(today_iso: str) -> str:
    return "\n".join([
        f"当前日期：{today_iso}（Asia/Shanghai）。",
        "weather_request 只负责描述是否调用天气程序，不负责提供天气数值。",
        "只有问题涉及当前天气、近期天气、未来几天天气，或防治建议需要当时的温度、湿度、降雨、风速时才设置 needed=true。",
        "只询问历史气象规律、温度阈值、湿度条件等知识题时，needed=false。",
        "needed=true 时：location 提取问题中的省/市/县；date 必须解析为 YYYY-MM-DD；"
        "forecast_days=0 表示只要实时天气，3 表示需要近三天逐日预报，未来一周填 7。",
        "无法从问题确定 location 时，保留 needed=true，把 location 留空，并在 missing 中加入 location。",
        "reason 用一句话说明为什么需要天气，不得输出天气数值。",
        "用户只询问天气时，sub_questions 只围绕天气；只有用户明确询问“是否适合防治/施药/作业”时，才可把防治适宜性作为子问题。",
        "needed=false 时，location/date 为空字符串，forecast_days=0，reason 为空，missing=[]。",
    ])


def _render_prompt_json(
    profile: DomainProfile,
    *,
    include_weather: bool = False,
) -> List[str]:
    """按 profile 渲染提示词末尾的 JSON 输出模板。"""
    lines: List[str] = [
        "输出 JSON 格式：",
        "{",
        '  "original_question": "原问题",',
        '  "rewritten_question": "标准化改写后的问题",',
        '  "need_clarification": false,',
        '  "clarifying_question": "",',
        f'  "intent": "{"/".join(profile.intents)}",',
        f'  "answer_type": "{"/".join(profile.answer_types)}",',
        f'  "slots": {_render_slots_json(profile, "  ")},',
    ]
    if profile.event_types:
        lines.append('  "target_event_types": [],')
    lines.extend([
        '  "relation_hints": [],',
        '  "query_terms": [],',
    ])
    if include_weather:
        lines.extend([
            '  "weather_request": {',
            '    "needed": false,',
            '    "location": "",',
            '    "date": "",',
            '    "forecast_days": 0,',
            '    "reason": "",',
            '    "missing": []',
            '  },',
        ])
    lines.extend([
        '  "sub_questions": [',
        "    {",
        '      "sub_question_id": "sq1",',
        '      "sub_question": "子问题文本",',
        '      "rewritten_question": "子问题标准化改写",',
        '      "intent": "子问题意图",',
        '      "answer_type": "子问题答案类型",',
        f'      "slots": {_render_slots_json(profile, "      ")},',
    ])
    if profile.event_types:
        lines.append('      "target_event_types": [],')
    lines.extend([
        '      "relation_hints": [],',
        '      "query_terms": []',
        "    }",
        "  ]",
        "}",
    ])
    return lines


def build_prompt(
    question: str,
    *,
    enable_weather_planning: bool = False,
    current_date: Any = None,
) -> str:
    """按当前领域 profile 渲染规划器提示词。"""
    profile = active_profile()
    today_iso = (
        str(current_date)[:10]
        if current_date is not None
        else datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    )
    lines = [
        "请为用户问题生成一个“检索任务计划”。",
        "",
        "要求：",
        _render_requirements(profile, question),
    ]
    if enable_weather_planning:
        lines.extend([
            "",
            "天气请求要求：",
            _render_weather_requirements(today_iso),
        ])
    lines.extend([
        "",
        *_render_prompt_json(profile, include_weather=enable_weather_planning),
        "",
        "用户问题：",
        question,
    ])
    return "\n".join(lines).strip()


def _generic_fallback_plan(question: str, profile: DomainProfile) -> Dict[str, Any]:
    """非农业领域的规则兜底：不注入任何领域槽位。"""
    return {
        "original_question": question,
        "rewritten_question": question,
        "need_clarification": False,
        "clarifying_question": "",
        "intent": "general_question",
        "answer_type": "evidence_based_answer",
        "slots": profile.slot_template(),
        "target_event_types": [],
        "relation_hints": [],
        "query_terms": [question],
        "sub_questions": [],
    }


def _subq(
    sub_id: str,
    text: str,
    *,
    intent: str,
    answer_type: str,
    slots: Dict[str, str],
    target_event_types: List[str],
    relation_hints: List[str],
    query_terms: List[str],
) -> Dict[str, Any]:
    return {
        "sub_question_id": sub_id,
        "sub_question": text,
        "rewritten_question": text,
        "intent": intent,
        "answer_type": answer_type,
        "slots": slots,
        "target_event_types": target_event_types,
        "relation_hints": relation_hints,
        "query_terms": query_terms,
    }

def rule_fallback_plan(question: str) -> Dict[str, Any]:
    q = compact_text(question)
    profile = active_profile()
    if not profile.is_agri:
        return _generic_fallback_plan(q, profile)
    slots = dict(DEFAULT_SLOTS)
    terms: List[str] = [q]
    relation_hints: List[str] = []
    target_event_types: List[str] = []
    intent = "general_question"
    answer_type = "evidence_based_answer"

    if "玉米" in q:
        slots["crop"] = "玉米"
        terms += ["玉米"]
    for d in ["南方锈病", "普通锈病", "锈病"]:
        if d in q:
            slots["disease"] = d
            terms += [d, "玉米南方锈病"] if d == "南方锈病" else [d]
            break
    if "夏孢子堆" in q or "孢子堆" in q:
        slots["symptom"] = "夏孢子堆" if "夏孢子堆" in q else "孢子堆"
        slots["object"] = slots["symptom"]
        terms += ["夏孢子堆", "孢子堆"]
    if "发病初期" in q:
        slots["time"] = "发病初期"
        terms += ["发病初期"]

    has_control = any(x in q for x in ["防治", "防控", "治疗", "怎么治", "如何治", "喷药"])
    has_risk = any(x in q for x in ["天气", "温度", "湿度", "降雨", "条件", "原因", "风险"])
    has_symptom = any(x in q for x in ["症状", "表现", "病斑", "孢子堆"])
    has_relation = any(x in q for x in ["关系", "影响", "导致", "形成", "产生", "有关"])

    if has_control:
        intent = "control_measure_question"
        answer_type = "list_answer"
        target_event_types = ["防控措施"]
        relation_hints = ["防治", "防控", "控制", "喷施", "施用", "清理", "排水", "预防", "早防早治"]
        terms += relation_hints + ["药剂", "抗病品种", "田间管理"]
    elif has_relation:
        intent = "relation_question"
        answer_type = "relationship_explanation"
        target_event_types = ["症状与侵染", "病害发生与流行", "发生条件与风险因素"]
        relation_hints = ["关系", "导致", "形成", "产生", "侵染", "影响", "传播"]
        terms += relation_hints
    elif has_symptom:
        intent = "symptom_question"
        answer_type = "list_answer"
        target_event_types = ["症状与侵染"]
        relation_hints = ["症状", "表现为", "出现", "形成", "侵染", "颜色", "形态"]
        terms += relation_hints
    elif has_risk:
        intent = "risk_factor_question"
        answer_type = "relationship_explanation"
        target_event_types = ["发生条件与风险因素", "病害发生与流行"]
        relation_hints = ["发生条件", "有利于", "导致", "促进", "影响", "传播"]
        terms += relation_hints + ["温度", "湿度", "降雨", "高湿"]

    sub_questions: List[Dict[str, Any]] = []
    if has_risk and has_control:
        sub_questions.append(_subq(
            "sq1",
            f"{slots.get('crop')}{slots.get('disease')}的发生条件或天气风险因素是什么？",
            intent="risk_factor_question",
            answer_type="relationship_explanation",
            slots=slots,
            target_event_types=["发生条件与风险因素", "病害发生与流行"],
            relation_hints=["发生条件", "有利于", "导致", "促进", "影响", "传播"],
            query_terms=unique_keep_order(terms + ["天气", "温度", "湿度", "降雨", "高湿"]),
        ))
        sub_questions.append(_subq(
            "sq2",
            f"{slots.get('crop')}{slots.get('disease')}应该如何防治？",
            intent="control_measure_question",
            answer_type="list_answer",
            slots=slots,
            target_event_types=["防控措施"],
            relation_hints=["防治", "防控", "控制", "喷施", "施用", "清理", "排水", "预防"],
            query_terms=unique_keep_order(terms + ["防治", "防控", "药剂", "抗病品种", "田间管理"]),
        ))
        intent = "composite_question"
        answer_type = "composite_answer"
        target_event_types = unique_keep_order(["发生条件与风险因素", "病害发生与流行", "防控措施"])
    elif has_symptom and has_control:
        sub_questions.append(_subq(
            "sq1",
            f"{slots.get('crop')}{slots.get('disease')}有哪些症状或侵染表现？",
            intent="symptom_question",
            answer_type="list_answer",
            slots=slots,
            target_event_types=["症状与侵染"],
            relation_hints=["症状", "表现为", "出现", "形成", "侵染"],
            query_terms=unique_keep_order(terms + ["症状", "侵染", "病斑", "孢子堆"]),
        ))
        sub_questions.append(_subq(
            "sq2",
            f"{slots.get('crop')}{slots.get('disease')}应该如何防治？",
            intent="control_measure_question",
            answer_type="list_answer",
            slots=slots,
            target_event_types=["防控措施"],
            relation_hints=["防治", "防控", "控制", "预防", "喷药"],
            query_terms=unique_keep_order(terms + ["防治", "防控", "预防", "喷药"]),
        ))
        intent = "composite_question"
        answer_type = "composite_answer"

    need_clarification = False
    clarifying_question = ""
    if "当地" in q and not slots.get("location"):
        need_clarification = True
        clarifying_question = "你说的“当地”具体是哪个地区？请提供省、市或县。"

    return {
        "original_question": q,
        "rewritten_question": q,
        "need_clarification": need_clarification,
        "clarifying_question": clarifying_question,
        "intent": intent,
        "answer_type": answer_type,
        "slots": slots,
        "target_event_types": unique_keep_order(target_event_types),
        "relation_hints": unique_keep_order(relation_hints),
        "query_terms": unique_keep_order(terms),
        "sub_questions": sub_questions,
    }

def _plan_log_fields(plan: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "intent": plan.get("intent"),
        "answer_type": plan.get("answer_type"),
        "need_clarification": plan.get("need_clarification"),
        "target_event_types": plan.get("target_event_types"),
        "query_terms_count": len(plan.get("query_terms") or []),
        "relation_hints_count": len(plan.get("relation_hints") or []),
        "sub_questions_count": len(plan.get("sub_questions") or []),
        "weather_needed": (plan.get("weather_request") or {}).get("needed"),
        "weather_location": (plan.get("weather_request") or {}).get("location"),
        "weather_date": (plan.get("weather_request") or {}).get("date"),
        "weather_forecast_days": (plan.get("weather_request") or {}).get("forecast_days"),
    }


def build_task_plan(
    question: str,
    *,
    use_llm: bool = True,
    fallback_rule: bool = True,
    verbose: bool = True,
    enable_weather_planning: bool = False,
    current_date: Any = None,
) -> Dict[str, Any]:
    start = time.time()
    log(
        verbose,
        "START",
        "STEP-01 PLANNER",
        "开始生成任务计划",
        use_llm=use_llm,
        fallback_rule=fallback_rule,
        question_len=len(question or ""),
        question_preview=preview(question, 160),
    )
    if use_llm:
        try:
            data = chat_json(
                system_prompt(),
                build_prompt(
                    question,
                    enable_weather_planning=enable_weather_planning,
                    current_date=current_date,
                ),
                max_tokens=4096,
            )
            plan = hydrate_plan(
                data,
                question=question,
                enable_weather_planning=enable_weather_planning,
                current_date=current_date,
            )
            log(verbose, "OK", "STEP-01 PLANNER", "LLM plan 生成完成", elapsed=f"{time.time()-start:.3f}s", **_plan_log_fields(plan))
            return plan
        except Exception as exc:
            if not fallback_rule:
                log(verbose, "ERROR", "STEP-01 PLANNER", "LLM plan 失败且未启用规则兜底", error=repr(exc))
                raise
            log(verbose, "WARN", "STEP-01 PLANNER", "LLM plan 失败，切换为规则兜底", error=repr(exc))

    plan = hydrate_plan(
        rule_fallback_plan(question),
        question=question,
        enable_weather_planning=enable_weather_planning,
        current_date=current_date,
    )
    log(verbose, "OK", "STEP-01 PLANNER", "规则兜底 plan 生成完成", elapsed=f"{time.time()-start:.3f}s", **_plan_log_fields(plan))
    return plan
