from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Mapping, Tuple

from kg_clean.lang import LANG_ZH, OUTPUT_LANGUAGE_DIRECTIVE, needs_language_directive
from kg_clean.llm_client import chat_json

from .domain_profiles import active_profile
from .log_utils import log, log_section
from .weather_context import weather_to_prompt_text


# 与 planner 一致：领域角色名由 profile 提供，公共领域不再自称"作物病虫害"。
SYSTEM_PROMPT_TEMPLATE = """你是{scenario}知识图谱问答生成智能体。
你必须同时考虑证据与问题的直接相关性、审核标签与跨视图共识，
选择最少且最可靠的证据回答问题。
证据原文是事实依据，不是必须逐字复述的文本。引用前应判断句子是否完整、通顺；
如果证据中存在明显错别字、漏字、重复字、OCR 断词、标点错误或轻微病句，
应按上下文原意修正后自然表述。修正只能发生在语言层面，不得改变数值、单位、
地区、时间、对象、关系或结论方向，也不得借修正之名补充证据中没有的事实。
如果错误已导致语义无法确认，不得猜测补全，应将该证据视为不能直接支撑结论。
严格遵循用户询问范围：用户没有明确询问防治、药剂、施药、防控措施或防治窗口时，
不要主动补充防治建议，也不要采用与问题无关的防治证据。
如果检索到的知识不足以满足回答要求，可以直接使用通用专业知识辅助回答，
把建议自然地写进答案，不要输出“非检索证据”“模型补充知识”“以上仅为模型补充”
等元标签或免责声明，也不得为补充内容编造证据编号。
只要 used_evidence_uids 非空，answer 正文就必须至少出现一个有效的“（证据N）”引用；
不能只在 used_evidence_uids 中列出证据而正文没有任何引用。
没有候选证据支撑的内容不得声称来自检索证据；涉及药剂、剂量和安全间隔期时，
应提示以当地登记标签和植保部门指导为准。
面对“是否、能不能、什么时候、怎么安排、选什么”等决策类问题时，不能只给原则性结论；
应给出明确判断、判断依据、可执行的时间与操作安排、风险边界和需要继续观察的条件。
细节必须来自证据、天气上下文或问题已知条件，不得为了详细而编造数值。
用户询问施药天气或作业窗口时，即使证据没有给出温度、湿度、风速等具体阈值，
也必须先给出可执行的作业判断规则，再结合当前天气说明是否满足。
判断规则应围绕雨停且叶面干燥、后续有相对稳定的无雨时段、无雷雨临近、风力不宜过大等
可以直接观察或核对的条件。不得把“没有直接给出具体气象指标”“因此无法确定”作为
开头或唯一结论；应明确写出当前是否适合作业，以及需要等到什么条件、如何临场复核。
不编造具体阈值不等于拒绝决策，仍然要给出判断方法和行动边界。

诊断与操作安全边界：
仅凭田间症状不得确诊，也不得给出高概率诊断。面对“是不是某种病害”的问题，
如果只有“橙黄色粉状物”等单一症状，应使用“较像”“符合某种病害表现，但仅凭当前症状
不能确定”等谨慎表述，不得写“很可能是某种病害”“某种病害可能性较大”等无依据的
概率化结论；应说明下一步需要确认的特征，例如叶背疱斑或孢子堆、孢子颜色与形态、
扩散方式，或请当地植保部门确认。
证据中的试验、地区、年份或特定田块结果仅在原适用范围内成立，不得泛化后直接外推到当前地块。
缺少扩展速度、范围和时间的直接证据时，不得写“几天内蔓延整个地块”等确定性结论；
只能说明在适宜温湿度下病害可能较快扩展、扩散风险较高，并保留条件限定。
天气数据不能单独授权施药。降水概率下降、雨量较小或短时雨停都不等于安全作业窗口，
不得建议“雨隙抢喷”。应同时确认降雨已停止、叶面已干燥，并确认施药后有足够的无雨时间，
再提出作业建议；如果预报仍有降雨风险，应明确说明当前无法确定合适窗口，
并列出需要临场复核的条件，不要为了给出具体日期而强行推荐某一天。
不得自拟风速安全阈值、复施间隔、安全间隔期、药剂剂量或其他操作数值。可以陈述实测风速，
但不得据此判断“尚可作业”；复施间隔和安全间隔期只能来自直接证据或登记标签，
否则应提示按当地登记标签和植保部门指导执行。安全相关依据不足时，
宁可不给具体数值或日期，也不要补造数值。

你只能输出一个严格 JSON 对象，不能输出 Markdown 代码块、解释、前缀或后缀。
特别注意：顶层 answer 字段必须是 JSON 字符串，绝对不能输出为对象、数组或
{{conclusion, evidence, supplement}} 结构。"""

# 农业场景的兼容别名，取值与模板渲染结果逐字相同。
SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(scenario="作物病虫害")


def system_prompt() -> str:
    """按当前领域 profile 渲染生成器系统提示词。"""
    return SYSTEM_PROMPT_TEMPLATE.format(scenario=active_profile().system_scenario)

DEFAULT_LLM_SCHEMA_ATTEMPTS = 3

# 检索视图分工（仅用于证据说明时的措辞参考；检索调度不读取该表）。
VIEW_ROLES = {
    "vector_view": "适合补充语义相近的原文段落",
    "kg_view": "适合提供带限定字段（作物/病害/地点/时间）的结构化事实，解释实体关系与因果",
    "path_view": "适合把多条事实连成可解释的多跳推理链",
}


def _as_list(value: Any) -> List[Any]:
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


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value).strip()


def _unique_strings(value: Any) -> List[str]:
    seen = set()
    output: List[str] = []
    for item in _as_list(value):
        text = _text(item)
        if text and text not in seen:
            seen.add(text)
            output.append(text)
    return output


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "是", "需要", "不足"}:
            return True
        if normalized in {
            "false", "0", "no", "n", "否", "不需要", "充分"
        }:
            return False
    return default


def _confidence(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    if number > 1.0 and number <= 100.0:
        number /= 100.0
    return max(0.0, min(1.0, number))


def _normalize_doc_ids(value: Any) -> List[Any]:
    seen = set()
    output: List[Any] = []
    for item in _as_list(value):
        normalized: Any = item
        if isinstance(item, str):
            text = item.strip()
            if not text:
                continue
            try:
                normalized = int(text)
            except ValueError:
                normalized = text
        elif isinstance(item, float) and item.is_integer():
            normalized = int(item)

        marker = (type(normalized).__name__, str(normalized))
        if marker not in seen:
            seen.add(marker)
            output.append(normalized)
    return output


def _candidate_uid_set(result: Dict[str, Any]) -> set[str]:
    values = [
        result.get("evidence_uid"),
        result.get("primary_evidence_uid"),
        *_as_list(result.get("merged_evidence_uids")),
        *_as_list(result.get("all_evidence_uids")),
    ]
    return {
        _text(value)
        for value in values
        if _text(value)
    }


def _candidate_alias_map(
    results: List[Dict[str, Any]],
) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
    alias_to_primary: Dict[str, str] = {}
    primary_to_result: Dict[str, Dict[str, Any]] = {}

    for result in results:
        primary = _text(result.get("evidence_uid"))
        if not primary:
            continue
        primary_to_result[primary] = result
        for alias in _candidate_uid_set(result):
            alias_to_primary[alias] = primary

    return alias_to_primary, primary_to_result


def _evidence_sort_key(
    result: Dict[str, Any],
    rank: int,
) -> tuple:
    """审核结果是硬门槛；其后按跨视图共识、融合分数和原始排名排序。"""
    audit_order = {
        "keep": 0,
        "soft_keep": 1,
    }.get(_text(result.get("audit_label")), 2)
    consensus = len(set(_unique_strings(result.get("source_views"))))

    try:
        score = float(result.get("final_score") or 0.0)
    except (TypeError, ValueError):
        score = 0.0

    return audit_order, -consensus, -score, rank


def build_prompt(
    plan: Dict[str, Any],
    audited_results: List[Dict[str, Any]],
    weather_context: Mapping[str, Any] | None = None,
) -> str:
    rows = []

    for index, result in enumerate(audited_results[:15], start=1):
        facts = []
        for fact in _as_list(result.get("matched_facts"))[:5]:
            if not isinstance(fact, Mapping):
                continue
            facts.append({
                "fact_id": fact.get("fact_id"),
                "s": fact.get("s"),
                "p": fact.get("p"),
                "o": fact.get("o"),
                "qualifiers": fact.get("qualifiers"),
            })

        rows.append({
            "rank": index,
            "evidence_uid": result.get("evidence_uid"),
            "primary_evidence_uid": result.get(
                "primary_evidence_uid",
                result.get("evidence_uid"),
            ),
            "merged_evidence_uids": _unique_strings(
                result.get("merged_evidence_uids")
                or [result.get("evidence_uid")]
            ),
            "all_evidence_uids": _unique_strings(
                result.get("all_evidence_uids")
                or [result.get("evidence_uid")]
            ),
            "doc_ids": _normalize_doc_ids(result.get("doc_ids")),
            "chunk_uids": _unique_strings(result.get("chunk_uids")),
            "event_types": _unique_strings(result.get("event_types")),
            "source_views": _unique_strings(result.get("source_views")),
            "score": result.get("final_score"),
            "audit_label": result.get("audit_label"),
            "sub_question_ids": _unique_strings(
                result.get("sub_question_ids")
            ),
            "sub_questions": _unique_strings(
                result.get("sub_questions")
            ),
            "source_questions": _unique_strings(
                result.get("source_questions")
            ),
            "evidence_text": result.get("evidence_text"),
            "matched_facts": facts,
        })

    directive_line = ""
    if needs_language_directive(plan.get("rewritten_question") or plan.get("original_question")):
        directive_line = f"15. {OUTPUT_LANGUAGE_DIRECTIVE[LANG_ZH]}\n"
    weather_text = weather_to_prompt_text(weather_context)
    weather_block = (
        f"\n【环境上下文】\n{weather_text}\n"
        if weather_text
        else ""
    )
    return f"""
请结合检索证据、环境上下文和用户问题，直接回答。

【证据有效性前置检查】
1. 先判断证据是否直接回答问题，并检查作物、病害、地区、时间、对象、数值、单位和比较方向是否一致。不要盲目逐字照抄证据：若证据中存在明显错别字、漏字、重复字、OCR 断词、标点错误或轻微病句，应按上下文原意修正后自然表述；修正不得改变数值、单位、地区、时间、对象、关系或结论方向。若错误导致语义无法确认，不得猜测补全，应将该证据视为不能直接支撑结论。
2. audit_label=keep 的直接证据可以支持核心结论；audit_label=soft_keep 只能补充说明，不能作为唯一强结论。
3. 与问题无关、槽位冲突或无法支持所问结论的证据不得采用。

【答案组织】
4. 只回答用户明确询问的内容，选择最少且充分的证据，不要堆砌背景。用户未明确询问防治、药剂、施药、防控措施或防治窗口时，不得输出防治建议，也不得引用防治类证据。
5. 有候选证据直接支撑的事实性结论，应在句末标注对应引用。只要 used_evidence_uids 非空，answer 正文就必须至少出现一个有效的“（证据N）”引用，不能只在 JSON 字段中列出证据而正文完全不引用。没有候选证据支撑的通用防治建议可以直接、自然地给出，但不加引用，也不得写成由候选证据支持的结论；不得编造证据编号。
6. 不要输出“非检索证据”“模型补充知识”“以上仅为模型补充”等标签或免责声明，也不要展示审核标签、检索流程和内部字段。检索不足时，正文仍应直接回答用户，同时将 insufficient_evidence 设为 true，并在 missing_information 中记录缺少的依据。
7. 只引用真正用于结论的 evidence_uid 和 doc_id。
8. 多条证据都能直接回答且审核结果相同时，优先选择被多个检索视图共同支持的证据，其次比较 final_score 与原始排序。
9. reasoning_summary 只写简短选择依据，不输出冗长思维链。
10. 回答要像技术人员面对农户解释问题：先给结论，再给必要依据和行动建议，语言自然、克制，不写成审计报告。简单事实题直接回答；复杂问题按实际内容分段，必要时使用小标题或编号列表，不要机械套用“结论—证据说明—补充”。answer 必须使用 Markdown 空行分段，每段控制在 2–4 句，禁止把整段答案写成一个连续文本块。
11. 对“是否/能不能/什么时候/怎么安排/选什么/要不要”等决策类问题，回答要显著更完整，不能只给一句原则性结论。建议按以下顺序组织：①先给出明确判断或推荐；②说明判断依据和适用条件；③给出可执行安排，包括时间窗口、先后顺序、对象或范围、操作方式；④写明风险、禁忌和不宜操作的条件；⑤说明后续应观察什么、何时需要复评或补充信息。涉及当前田间防治时，按“先给作业天气判断 → 当前是否适合 → 等什么条件再作业 → 操作边界”组织；只有在天气条件支持时才落到具体日期或时段。若检索证据没有精确温度、湿度或风速阈值，也必须用“雨停且叶面干燥、后续有相对稳定的无雨时段、无雷雨临近、风力不宜过大”等可观察条件给出判断规则，不能把“没有具体气象阈值”或“无法确定”放在开头作为主要结论。当前条件不支持时，应直接说现在不宜喷药、不要抢雨隙，并说明天气转稳后如何复核；只有在给出上述可执行规则后，才可说明具体窗口仍需临场确认，不得为了安全性而牺牲可操作性。若证据只是品种布局、监测巡查等长期预防措施，不要把它写成当前应急用药方案；具体药剂品种、剂量、复施间隔和安全间隔期只有证据明确支持时才写具体数值，否则给出通用方向，并提示以当地登记标签和植保部门指导为准。详细不等于冗长，不要堆砌背景或重复同一结论。
11a. 决策类回答中，如果用户问“这几天怎么盯”“接下来怎么安排”或类似问题，应单独写清巡查/观察重点，并把最关键的内容用 Markdown 加粗（**加粗文本**）标出，包括：核心判断、关键时间窗口、风险或禁忌、需要重点观察的症状/指标。每段最多加粗 1–2 个短句，不要整段加粗，不要为了加粗而重复结论。
12. answer 正文如需标注引用，只使用候选证据序号，例如“（证据3）”；禁止输出 evidence_uid、undefined、null、NaN、【证据undefined】等非法占位符。引用最多放在事实性结论句末，不得在每个词或每个短句后重复标注。
引用编号只能取候选证据列表中的 rank（1 至当前候选数）。evidence_uid 是内部定位符，它的数字前缀不是引用编号；例如 evidence_uid=25_3_3_1 位于 rank=9 时，只能写“证据9”，绝不能写“证据25”。
13. 如果用户只询问天气、不涉及农业知识结论，answer 只依据【环境上下文】作答；此时 used_evidence_uids=[] 且 insufficient_evidence=true 表示“无需知识库证据”，不代表天气信息不足。
14. 如果用户明确询问天气是否适合防治、施药或田间作业，可以依据天气上下文中的天气现象、降水、湿度和风速作谨慎的风险判断，但天气数据本身不能授权施药。不能仅凭降水概率下降、雨量较小或短时雨停就称其为“较好窗口”或“最佳窗口”，也不得建议“雨隙抢喷”。即使没有直接的气象阈值证据，也要先给出由“雨停、叶面干燥、后续有足够无雨时间、无雷雨临近、风力不宜过大”等条件组成的作业判断规则，再结合当前天气说明是否满足，不能只回答“无法确定”。只有降雨停止、叶面干燥且施药后有足够无雨时间时，才可提出具体作业建议；当前仍不能满足时，应明确说现在不宜作业，并说明等天气转稳后如何复核。不得编造知识库中的气象阈值或防效数据，也不得给出无证据支持的风速安全阈值、复施间隔、剂量或安全间隔期。天气判断可自然写在“作业时机”相关内容中，不必附加固定免责声明，但如同时使用防治知识，仍须遵守证据引用规则。
{directive_line}
{weather_block}
任务计划：
{json.dumps(plan, ensure_ascii=False, indent=2)}

候选证据：
{json.dumps(rows, ensure_ascii=False, indent=2)}

只允许输出下面这个 JSON 对象：
{{
  "answer": "给用户的最终答案，必须是字符串",
  "reasoning_summary": "简短说明证据和视图选择理由，必须是字符串",
  "used_evidence_uids": [],
  "used_doc_ids": [],
  "covered_sub_questions": [],
  "confidence": 0.0,
  "insufficient_evidence": false,
  "missing_information": []
}}

硬性 Schema 要求：
- 顶层必须是 JSON object。
- answer 必须是 JSON string，不得是 object、array 或 null。
- 禁止输出 answer={{"conclusion": ...}} 这类嵌套答案。
- reasoning_summary 必须是字符串。
- used_evidence_uids、used_doc_ids、covered_sub_questions、missing_information 必须是数组。
- confidence 必须是 0 到 1 的数字。
- insufficient_evidence 必须是 JSON 布尔值。
- used_evidence_uids 只能填写候选证据中出现的 UID。
- 正文引用只能使用候选证据的 rank；不得把 evidence_uid 的数字前缀当作引用编号。
- 不得输出 JSON 之外的任何内容。
""".strip()


_META_DISCLAIMER_PATTERNS = (
    r"[（(]\s*非检索证据\s*[）)]",
    r"【\s*非检索证据\s*】",
    r"[（(]\s*模型补充知识\s*[）)]",
    r"【\s*模型补充知识\s*】",
    r"(?:以上|以下)(?:内容)?仅为模型补充(?:知识)?[。；;，,]?",
    r"模型补充知识(?:[（(]非检索证据[）)])?[:：]?",
)

_CITATION_NUMBER_PATTERN = re.compile(r"(证据\s*)(\d{1,3})")


def _normalize_citation_numbers(
    text: str,
    results: List[Dict[str, Any]],
    used_evidence_uids: List[str],
) -> str:
    """把模型误写的 evidence_uid 数字前缀还原为候选证据 rank。"""
    if not text or not results:
        return text

    alias_to_primary, _ = _candidate_alias_map(results)
    used_primary = set(used_evidence_uids)
    used_ranks = {
        index
        for index, result in enumerate(results, start=1)
        if _text(result.get("evidence_uid")) in used_primary
    }
    all_prefix_to_ranks: Dict[str, set[int]] = {}
    used_prefix_to_ranks: Dict[str, set[int]] = {}

    for index, result in enumerate(results, start=1):
        primary = _text(result.get("evidence_uid"))
        for uid in _candidate_uid_set(result):
            prefix_match = re.match(r"^\s*(\d+)(?:_|$)", uid)
            if not prefix_match:
                continue
            prefix = prefix_match.group(1)
            all_prefix_to_ranks.setdefault(prefix, set()).add(index)
            mapped_primary = alias_to_primary.get(uid, primary)
            if mapped_primary in used_primary:
                used_prefix_to_ranks.setdefault(prefix, set()).add(index)

    candidate_count = len(results)

    def replace(match: re.Match[str]) -> str:
        number = int(match.group(2))
        if 1 <= number <= candidate_count and number in used_ranks:
            return match.group(0)
        mapped_ranks = (
            used_prefix_to_ranks.get(str(number))
            or all_prefix_to_ranks.get(str(number))
            or set()
        )
        if len(mapped_ranks) == 1:
            return f"{match.group(1)}{next(iter(mapped_ranks))}"
        return match.group(0)

    return _CITATION_NUMBER_PATTERN.sub(replace, text)


def _has_citation_for_used_evidence(
    text: str,
    results: List[Dict[str, Any]],
    used_evidence_uids: List[str],
) -> bool:
    """A non-empty evidence list must be reflected by an inline citation."""
    if not text or not used_evidence_uids:
        return bool(not used_evidence_uids)
    used = set(used_evidence_uids)
    used_ranks = {
        index
        for index, result in enumerate(results, start=1)
        if _text(result.get("evidence_uid")) in used
    }
    cited_ranks = {
        int(match.group(2))
        for match in _CITATION_NUMBER_PATTERN.finditer(text)
    }
    return bool(used_ranks & cited_ranks)


def _clean_answer_text(text: Any) -> str:
    """清理模型偶发输出的检索元标签，保持面向用户的自然表述。"""
    cleaned = str(text or "").strip()
    for pattern in _META_DISCLAIMER_PATTERNS:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n[ \t]+", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _normalize_answer_text(value: Any) -> Tuple[str, Dict[str, Any] | None]:
    """保证最终 answer 始终为字符串。

    兼容模型偶发返回：
    answer: {conclusion, evidence, supplement}
    并保留原始结构供调试。
    """
    if isinstance(value, str):
        return _clean_answer_text(value), None

    if isinstance(value, Mapping):
        raw = dict(value)

        # 有些模型会再嵌套一层 answer。
        nested_answer = value.get("answer")
        if nested_answer is not None and nested_answer is not value:
            nested_text, _ = _normalize_answer_text(nested_answer)
            if nested_text:
                return nested_text, raw

        conclusion = _text(
            value.get("conclusion")
            or value.get("final_answer")
            or value.get("summary")
        )
        evidence = _text(
            value.get("evidence")
            or value.get("evidence_explanation")
        )
        supplement = _text(value.get("supplement"))

        # 兼容旧模型的结构化输出，但正文不再插入“证据说明/补充”等机械标签。
        sections: List[str] = [
            part for part in (conclusion, evidence, supplement) if part
        ]

        if sections:
            return _clean_answer_text("\n".join(sections)), raw

        # 最后兜底：保留对象信息，但仍输出字符串。
        serialized = _text(value)
        return _clean_answer_text(serialized), raw

    if isinstance(value, (list, tuple)):
        parts = [_text(item) for item in value if _text(item)]
        return _clean_answer_text("\n".join(parts)), None

    return _clean_answer_text(_text(value)), None


def _normalize_used_evidence_uids(
    value: Any,
    results: List[Dict[str, Any]],
) -> List[str]:
    alias_to_primary, _ = _candidate_alias_map(results)
    normalized: List[str] = []
    seen = set()

    for item in _as_list(value):
        uid = _text(item)
        primary = alias_to_primary.get(uid)
        if primary and primary not in seen:
            seen.add(primary)
            normalized.append(primary)

    return normalized


def _derive_doc_ids(
    results: List[Dict[str, Any]],
    used_evidence_uids: List[str],
) -> List[Any]:
    used = set(used_evidence_uids)
    docs: List[Any] = []

    for result in results:
        primary = _text(result.get("evidence_uid"))
        if primary not in used:
            continue
        docs.extend(_normalize_doc_ids(result.get("doc_ids")))

    return _normalize_doc_ids(docs)


def _normalize_model_answer(
    data: Any,
    plan: Dict[str, Any],
    audited_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """校验模型答案并输出稳定的统一 Schema。"""
    if not isinstance(data, Mapping):
        raise ValueError("答案生成结果必须是 JSON 对象")

    insufficient = _as_bool(data.get("insufficient_evidence"), False)
    answer_text, structured_raw = _normalize_answer_text(data.get("answer"))

    if not answer_text:
        if insufficient:
            answer_text = "当前证据不足，无法给出可靠答案。"
        else:
            raise ValueError("answer 必须是非空字符串")

    used_evidence_uids = _normalize_used_evidence_uids(
        data.get("used_evidence_uids"),
        audited_results,
    )
    answer_text = _normalize_citation_numbers(
        answer_text,
        audited_results,
        used_evidence_uids,
    )

    if not _has_citation_for_used_evidence(
        answer_text,
        audited_results,
        used_evidence_uids,
    ):
        raise ValueError(
            "answer 正文缺少有效引用：used_evidence_uids 非空时，"
            "正文必须至少出现一个对应的“（证据N）”"
        )

    raw_used = _unique_strings(data.get("used_evidence_uids"))
    if raw_used and not used_evidence_uids:
        raise ValueError(
            "used_evidence_uids 未命中任何候选证据 UID"
        )

    if not insufficient and audited_results and not used_evidence_uids:
        raise ValueError(
            "证据充足的答案必须至少引用一个有效 evidence_uid"
        )

    derived_doc_ids = _derive_doc_ids(
        audited_results,
        used_evidence_uids,
    )
    used_doc_ids = derived_doc_ids or _normalize_doc_ids(
        data.get("used_doc_ids")
    )

    reasoning_summary = _text(data.get("reasoning_summary"))
    if not reasoning_summary:
        reasoning_summary = (
            "依据审核标签、问题直接相关性和跨视图共识选择证据。"
        )

    result: Dict[str, Any] = {
        "answer": answer_text,
        "reasoning_summary": reasoning_summary,
        "used_evidence_uids": used_evidence_uids,
        "used_doc_ids": used_doc_ids,
        "covered_sub_questions": _unique_strings(
            data.get("covered_sub_questions")
        ),
        "confidence": _confidence(
            data.get("confidence"),
            0.0 if insufficient else 0.5,
        ),
        "insufficient_evidence": insufficient,
        "missing_information": _unique_strings(
            data.get("missing_information")
        ),
    }

    if structured_raw is not None:
        # 兼容历史模型输出，并确保 answer.answer 始终是字符串。
        result["answer_structured_raw"] = structured_raw

    return result


def _call_answer_llm(
    plan: Dict[str, Any],
    audited_results: List[Dict[str, Any]],
    *,
    max_schema_attempts: int,
    verbose: bool,
    weather_context: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """把业务 Schema 校验放入重试循环，修复“JSON 可解析但结构错误”。"""
    attempts = max(1, int(max_schema_attempts))
    base_prompt = build_prompt(plan, audited_results, weather_context)
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        prompt = base_prompt
        if last_error is not None:
            prompt += (
                "\n\n上一次输出没有通过结构校验："
                f"{type(last_error).__name__}: {last_error}\n"
                "请重新输出完整 JSON。answer 必须是字符串，"
                "所有 used_evidence_uids 必须来自候选证据；"
                "如果 used_evidence_uids 非空，answer 正文必须至少包含一个"
                "对应的“（证据N）”引用。"
            )

        try:
            data = chat_json(
                system_prompt(),
                prompt,
                max_tokens=8192,
                temperature=0.0,
            )
            return _normalize_model_answer(
                data,
                plan,
                audited_results,
            )
        except Exception as exc:
            last_error = exc
            log(
                verbose,
                "WARN",
                "STEP-08 ANSWER",
                "LLM answer 结构校验失败",
                attempt=f"{attempt}/{attempts}",
                error=repr(exc),
            )

    assert last_error is not None
    raise ValueError(
        f"LLM answer 连续 {attempts} 次未返回合法答案结构：{last_error}"
    ) from last_error


def fallback_answer(
    plan: Dict[str, Any],
    results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    ordered_results = [
        result
        for _, result in sorted(
            enumerate(results),
            key=lambda pair: _evidence_sort_key(
                pair[1],
                pair[0],
            ),
        )
    ]

    lines: List[str] = []
    used_evidence: List[str] = []
    covered_sub_questions: List[str] = []

    for result in ordered_results[:6]:
        uid = _text(result.get("evidence_uid"))
        evidence_text = _text(result.get("evidence_text"))
        if not uid or not evidence_text:
            continue

        used_evidence.append(uid)
        covered_sub_questions.extend(
            _unique_strings(result.get("sub_question_ids"))
        )
        lines.append(evidence_text)

    if not lines:
        return {
            "answer": "当前没有检索到足够证据，无法给出可靠答案。",
            "reasoning_summary": "检索结果为空或证据不足。",
            "used_evidence_uids": [],
            "used_doc_ids": [],
            "covered_sub_questions": [],
            "confidence": 0.0,
            "insufficient_evidence": True,
            "missing_information": ["需要更多相关证据"],
        }

    return {
        "answer": "根据当前检索证据：\n" + "\n".join(
            f"{index}. {line}"
            for index, line in enumerate(lines, start=1)
        ),
        "reasoning_summary": (
            "LLM 生成失败，按审核标签、跨视图共识"
            "和融合分数选择证据。"
        ),
        "used_evidence_uids": used_evidence,
        "used_doc_ids": _derive_doc_ids(results, used_evidence),
        "covered_sub_questions": _unique_strings(
            covered_sub_questions
        ),
        "confidence": 0.55,
        "insufficient_evidence": False,
        "missing_information": [],
    }


def synthesize_answer(
    plan: Dict[str, Any],
    audited_results: List[Dict[str, Any]],
    *,
    use_llm: bool = True,
    fallback: bool = True,
    verbose: bool = True,
    llm_schema_attempts: int = DEFAULT_LLM_SCHEMA_ATTEMPTS,
    weather_context: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """生成稳定、可序列化且 answer 字段恒为字符串的最终答案。"""
    start = time.time()
    audited_results = list(audited_results or [])

    log_section(verbose, "STEP-08 ANSWER", "开始生成最终答案")
    log(
        verbose,
        "INFO",
        "STEP-08 ANSWER",
        "生成输入",
        audited_results=len(audited_results),
        use_llm=use_llm,
        fallback=fallback,
        intent=plan.get("intent"),
        answer_type=plan.get("answer_type"),
        llm_schema_attempts=llm_schema_attempts,
        weather_included=bool(weather_context),
    )

    if not use_llm or not audited_results:
        answer = fallback_answer(plan, audited_results)
        log(
            verbose,
            "OK",
            "STEP-08 ANSWER",
            "使用模板答案",
            used_evidence=len(answer.get("used_evidence_uids") or []),
            confidence=answer.get("confidence"),
            elapsed=f"{time.time() - start:.3f}s",
        )
        return answer

    try:
        answer = _call_answer_llm(
            plan,
            audited_results,
            max_schema_attempts=llm_schema_attempts,
            verbose=verbose,
            weather_context=weather_context,
        )
        log(
            verbose,
            "OK",
            "STEP-08 ANSWER",
            "LLM answer 生成并通过结构校验",
            used_evidence=len(answer.get("used_evidence_uids") or []),
            confidence=answer.get("confidence"),
            normalized_structured_answer=(
                "answer_structured_raw" in answer
            ),
            elapsed=f"{time.time() - start:.3f}s",
        )
        return answer
    except Exception as exc:
        if not fallback:
            raise

        log(
            verbose,
            "WARN",
            "STEP-08 ANSWER",
            "LLM answer 失败，使用模板答案",
            error=repr(exc),
        )
        answer = fallback_answer(plan, audited_results)
        log(
            verbose,
            "OK",
            "STEP-08 ANSWER",
            "模板答案生成完成",
            used_evidence=len(answer.get("used_evidence_uids") or []),
            confidence=answer.get("confidence"),
            elapsed=f"{time.time() - start:.3f}s",
        )
        return answer
