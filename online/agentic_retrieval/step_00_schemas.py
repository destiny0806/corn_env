from __future__ import annotations

import json
import re
import unicodedata
from datetime import date as Date
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional

from kg_clean.lang import cjk_ratio

from .domain_profiles import active_profile, active_profile_name

VIEW_VECTOR = "vector_view"
VIEW_ENTITY = "entity_constraint_view"
VIEW_RELATION = "relation_view"
# 第三条路线：实体锚定受限多跳路径检索（views/step_06_path_view.py）。
VIEW_PATH = "path_view"
# 图证据视图：实体约束 + 关系谓词合并后的统一视图（views/step_04_05_kg_evidence_view.py）。
# 设计见 docs/07_KG_EVIDENCE_VIEW_DESIGN.md。
# VIEW_ENTITY / VIEW_RELATION 是已下线的旧两路，仅为兼容旧入口脚本而保留常量；
# 当前在跑的消融组合只用下面这三条视图。
VIEW_KG = "kg_view"
ALL_VIEWS = [VIEW_VECTOR, VIEW_KG, VIEW_PATH]

# 当前领域 profile 的槽位模板；在 import 期求值，切换领域需先设置
# KG_DOMAIN_PROFILE（或调用 domain_profiles.set_active_profile）。
ACTIVE_SLOT_TEMPLATE: Dict[str, str] = active_profile().slot_template()
# 兼容别名：旧代码统一按此名引用。
DEFAULT_SLOTS: Dict[str, str] = ACTIVE_SLOT_TEMPLATE

EVENT_TYPE_NAMES: List[str] = list(active_profile().event_types)

DEFAULT_PLAN: Dict[str, Any] = {
    "original_question": "",
    "rewritten_question": "",
    "need_clarification": False,
    "clarifying_question": "",
    "intent": "general_question",
    "answer_type": "evidence_based_answer",
    "slot_profile": active_profile_name(),
    "slots": dict(DEFAULT_SLOTS),
    "target_event_types": [],
    "relation_hints": [],
    "query_terms": [],
    # v5: each sub question may be a string or a structured object.
    # hydrate_plan() will normalize to structured dicts.
    "sub_questions": [],
}

# ---------------------------------------------------------------------------
# 文本归一化：均为纯函数，检索期会被同一字符串反复调用（单题可达百万次），
# 因此做进程内记忆化。命中与重算结果逐字一致，只是省掉重复正则开销。
# ---------------------------------------------------------------------------
_COMPACT_TEXT_CACHE_SIZE = 200000


@lru_cache(maxsize=_COMPACT_TEXT_CACHE_SIZE)
def _compact_text_str(text: str) -> str:
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def compact_text(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    return _compact_text_str(value)


@lru_cache(maxsize=_COMPACT_TEXT_CACHE_SIZE)
def _norm_for_match_str(text: str) -> str:
    text = text.lower()
    text = text.replace("：", ":")
    text = text.replace("~", "～").replace("∼", "～")
    text = text.replace("°c", "℃").replace("∘c", "℃")
    return re.sub(r"\s+", "", text)


def norm_for_match(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    return _norm_for_match_str(value)

# 中文占比达到该值即按"无词边界"语料处理（与 kg_clean.lang 的中文判定一致）。
_LOOSE_CJK_RATIO_THRESHOLD = 0.05
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_ASCII_WORD_RE = re.compile(r"[a-z0-9]+")

def _ascii_word_tokens(text: str) -> List[str]:
    return _ASCII_WORD_RE.findall(text.lower())

def _tokens_aligned(needle: List[str], hay: List[str]) -> bool:
    """needle 词序列在 hay 中"按词边界对齐"出现；仅末词允许前缀匹配。

    末词前缀容忍用于保留 SPAD -> SPAD911、EC -> EC50 这类型号/缩写写法；
    起始词必须整词对齐，因此 art 不会命中 part。
    """
    n = len(needle)
    if n == 0 or len(hay) < n:
        return False
    for i in range(len(hay) - n + 1):
        if all(needle[j] == hay[i + j] for j in range(n - 1)):
            last = hay[i + n - 1]
            if needle[n - 1] == last or last.startswith(needle[n - 1]):
                return True
    return False

def loose_contains(text: Any, term: Any) -> bool:
    """检索用的宽松包含判定。

    - 中文语境（term 含中文，或 text 以中文为主）：沿用"去空白后双向子串"。
      中文没有词边界，子串即语义匹配，行为与改造前逐字一致；
    - 拉丁语境：改为"按词边界对齐的词序列包含"，避免 art 命中 part、
      EC 命中 recommended 这类跨词子串误报。
    """
    t_raw = compact_text(text)
    q_raw = compact_text(term)
    if not t_raw or not q_raw:
        return False
    t = norm_for_match(t_raw)
    q = norm_for_match(q_raw)
    if not t or not q:
        return False
    if _CJK_CHAR_RE.search(q_raw) or cjk_ratio(t_raw) >= _LOOSE_CJK_RATIO_THRESHOLD:
        return q in t or t in q
    q_tokens = _ascii_word_tokens(q_raw)
    t_tokens = _ascii_word_tokens(t_raw)
    if not q_tokens or not t_tokens:
        return q in t or t in q
    return _tokens_aligned(q_tokens, t_tokens) or _tokens_aligned(t_tokens, q_tokens)

def safe_json_loads(value: Any, default: Any = None) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(str(value))
    except Exception:
        return default

def ensure_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]

def unique_keep_order(values: Iterable[Any]) -> List[Any]:
    out: List[Any] = []
    seen = set()
    for value in values:
        if value is None:
            continue
        key = json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else str(value)
        if key in seen:
            continue
        seen.add(key)
        out.append(value)
    return out

def normalize_sub_questions(value: Any) -> List[Dict[str, Any]]:
    """Normalize sub_questions to structured dicts.

    Accepted formats:
    - ["子问题1", "子问题2"]
    - [{"sub_question": "...", "slots": {...}, ...}]
    """
    rows = ensure_list(value)
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(rows, start=1):
        if isinstance(item, str):
            text = compact_text(item)
            if not text:
                continue
            out.append({
                "sub_question_id": f"sq{idx}",
                "sub_question": text,
                "rewritten_question": text,
                "intent": "",
                "answer_type": "",
                "slots": {},
                "target_event_types": [],
                "relation_hints": [],
                "query_terms": [text],
            })
            continue

        if isinstance(item, dict):
            text = compact_text(
                item.get("sub_question")
                or item.get("question")
                or item.get("rewritten_question")
                or item.get("original_question")
            )
            if not text:
                continue
            raw_slots = item.get("slots") if isinstance(item.get("slots"), dict) else {}
            slots = {k: compact_text(v) for k, v in raw_slots.items() if k in DEFAULT_SLOTS and compact_text(v)}
            out.append({
                "sub_question_id": compact_text(item.get("sub_question_id") or item.get("id") or f"sq{idx}"),
                "sub_question": text,
                "rewritten_question": compact_text(item.get("rewritten_question") or text),
                "intent": compact_text(item.get("intent", "")),
                "answer_type": compact_text(item.get("answer_type", "")),
                "slots": slots,
                "target_event_types": [compact_text(x) for x in ensure_list(item.get("target_event_types")) if compact_text(x)],
                "relation_hints": [compact_text(x) for x in ensure_list(item.get("relation_hints")) if compact_text(x)],
                "query_terms": [compact_text(x) for x in ensure_list(item.get("query_terms")) if compact_text(x)],
            })
    # de-duplicate by question text
    deduped: List[Dict[str, Any]] = []
    seen = set()
    for sq in out:
        key = norm_for_match(sq.get("sub_question"))
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(sq)
    return deduped

_WEATHER_TERM_RE = re.compile(
    r"天气|气温|温度|湿度|降雨|降水|下雨|连雨|高湿|气象|台风|风力|"
    r"雨情|田间作业|农事作业|"
    r"未来\s*(?:一|1|两|2|三|3|五|5|七|7)\s*天|未来\s*(?:一|1)?\s*周|"
    r"近\s*(?:一|1|两|2|三|3|五|5|七|7)\s*天|"
    r"接下来\s*(?:一|1|两|2|三|3|五|5|七|7)\s*天|后续\s*(?:一|1|两|2|三|3|五|5|七|7)\s*天"
)
_WEATHER_SITUATION_RE = re.compile(
    r"现在|当前|目前|今天|今日|今早|今晚|明天|明日|后天|本周|这周|当地|本地|"
    r"未来|近期|近\s*(?:一|1|两|2|三|3|五|5|七|7)\s*天|接下来|后续|最近|这两天|这几天"
)
_WEATHER_DECISION_RE = re.compile(
    r"是否|要不要|需不需要|能否|可不可以|该不该|打药|施药|用药|喷药|防治|防控|预防|"
    r"风险|窗口|时机|安排|下地|田间作业|适合(?:打药|施药|喷药|防治|作业)"
)
_WEATHER_ACTION_RE = re.compile(r"打药|施药|喷药|用药|田间作业|农事作业|下地")

_PROVINCE_NAMES = (
    "北京", "天津", "上海", "重庆", "河北", "山西", "辽宁", "吉林",
    "黑龙江", "江苏", "浙江", "安徽", "福建", "江西", "山东", "河南",
    "湖北", "湖南", "广东", "海南", "四川", "贵州", "云南", "陕西",
    "甘肃", "青海", "台湾", "内蒙古", "广西", "西藏", "宁夏", "新疆",
    "香港", "澳门",
)
_PROVINCE_RE = re.compile(
    "(?:" + "|".join(_PROVINCE_NAMES) + ")(?:省|市|自治区|特别行政区)?"
)
_CITY_RE = re.compile(r"^([\u4e00-\u9fff]{2,6}?(?:市|地区|自治州|州|盟))")
_COUNTY_RE = re.compile(r"^([\u4e00-\u9fff]{2,6}?(?:县|区|旗))")
_BARE_ADMIN_RE = re.compile(
    r"(?:^|[，。,.！？?\s在到去于])([\u4e00-\u9fff]{2,8}?(?:县|区|旗|市|地区|州|盟))"
)


def _infer_weather_location(question: str) -> str:
    text = compact_text(question)
    if not text:
        return ""
    text = re.sub(
        r"^(?:请问一下|请问|我想问一下|我想问|帮我查一下|帮我查|查询一下|查询|看一下|看看)[，,：:]?",
        "",
        text,
    ).strip()
    province = _PROVINCE_RE.search(text)
    if province:
        parts = [province.group(0)]
        tail = text[province.end():].strip()
        city = _CITY_RE.match(tail)
        if city:
            parts.append(city.group(1))
            tail = tail[city.end():].strip()
        county = _COUNTY_RE.match(tail)
        if county:
            parts.append(county.group(1))
        return "".join(parts)
    bare = _BARE_ADMIN_RE.search(text)
    if bare:
        return bare.group(1)
    return ""


def _today_iso(current_date: Any = None) -> str:
    if isinstance(current_date, datetime):
        return current_date.date().isoformat()
    if isinstance(current_date, Date):
        return current_date.isoformat()
    if isinstance(current_date, str):
        value = compact_text(current_date)
        try:
            return Date.fromisoformat(value[:10]).isoformat()
        except ValueError:
            pass
    return datetime.now(timezone(timedelta(hours=8))).date().isoformat()


def _weather_relative_date(question: str, today_iso: str) -> str:
    today = Date.fromisoformat(today_iso)
    if re.search(r"后天", question):
        return (today + timedelta(days=2)).isoformat()
    if re.search(r"明天|明日", question):
        return (today + timedelta(days=1)).isoformat()
    return ""


def _weather_forecast_days(question: str, raw_value: Any) -> int:
    inferred = 0
    if re.search(
        r"未来\s*(?:三|3)\s*天|近\s*(?:三|3)\s*天|三天内|未来三天|"
        r"接下来\s*(?:三|3)\s*天|后续\s*(?:三|3)\s*天",
        question,
    ):
        inferred = 3
    elif re.search(
        r"未来\s*(?:七|7)\s*天|近\s*(?:七|7)\s*天|一周|7\s*天|"
        r"接下来\s*(?:七|7)\s*天",
        question,
    ):
        inferred = 7
    elif re.search(
        r"未来\s*(?:两|2)\s*天|近\s*(?:两|2)\s*天|两天内|"
        r"接下来\s*(?:两|2)\s*天",
        question,
    ):
        inferred = 2
    elif re.search(r"近期|最近|这两天|这几天", question):
        inferred = 3
    elif re.search(r"明天|明日", question):
        inferred = 2
    elif re.search(r"后天", question):
        inferred = 3
    try:
        parsed = int(raw_value)
    except (TypeError, ValueError):
        parsed = 0
    return max(0, min(7, max(parsed, inferred)))


def normalize_weather_request(
    raw: Any,
    *,
    question: str = "",
    location_hint: str = "",
    current_date: Any = None,
) -> Dict[str, Any]:
    raw = raw if isinstance(raw, dict) else {}
    question_text = compact_text(question)
    today_iso = _today_iso(current_date)
    inferred_needed = bool(
        (
            _WEATHER_TERM_RE.search(question_text)
            and (
                _WEATHER_SITUATION_RE.search(question_text)
                or _WEATHER_DECISION_RE.search(question_text)
            )
        )
        or (
            _WEATHER_SITUATION_RE.search(question_text)
            and _WEATHER_ACTION_RE.search(question_text)
        )
    )
    needed = bool(raw.get("needed")) or inferred_needed
    location = compact_text(
        raw.get("location")
        or raw.get("region")
        or location_hint
        or _infer_weather_location(question_text)
    )
    forecast_days = _weather_forecast_days(question_text, raw.get("forecast_days"))

    date_text = compact_text(raw.get("date"))
    date_value = ""
    if date_text:
        try:
            date_value = Date.fromisoformat(date_text[:10]).isoformat()
        except ValueError:
            date_value = ""
    if not date_value:
        date_value = _weather_relative_date(question_text, today_iso)
    if needed and not date_value:
        date_value = today_iso

    reason = compact_text(raw.get("reason") or raw.get("purpose"))
    if needed and not reason:
        reason = question_text[:160]

    missing = [
        compact_text(item)
        for item in ensure_list(raw.get("missing"))
        if compact_text(item)
    ]
    if needed and not location and "location" not in missing:
        missing.append("location")
    if not needed:
        location = ""
        date_value = ""
        forecast_days = 0
        reason = ""
        missing = []

    return {
        "needed": needed,
        "location": location,
        "date": date_value,
        "forecast_days": forecast_days,
        "reason": reason,
        "missing": unique_keep_order(missing),
    }


def hydrate_plan(
    raw: Optional[Dict[str, Any]],
    question: str = "",
    *,
    enable_weather_planning: bool = False,
    current_date: Any = None,
) -> Dict[str, Any]:
    plan = json.loads(json.dumps(DEFAULT_PLAN, ensure_ascii=False))
    if isinstance(raw, dict):
        for k, v in raw.items():
            if k == "slots" and isinstance(v, dict):
                plan["slots"].update({kk: compact_text(vv) for kk, vv in v.items() if kk in DEFAULT_SLOTS})
            elif k == "sub_questions":
                plan["sub_questions"] = normalize_sub_questions(v)
            elif k in plan:
                plan[k] = v

    plan["original_question"] = compact_text(plan.get("original_question") or question)
    plan["rewritten_question"] = compact_text(plan.get("rewritten_question") or question)
    plan["need_clarification"] = bool(plan.get("need_clarification"))
    plan["clarifying_question"] = compact_text(plan.get("clarifying_question", ""))
    plan["intent"] = compact_text(plan.get("intent") or "general_question")
    plan["answer_type"] = compact_text(plan.get("answer_type") or "evidence_based_answer")
    plan["slot_profile"] = compact_text(plan.get("slot_profile")) or active_profile_name()
    plan["target_event_types"] = unique_keep_order([compact_text(x) for x in ensure_list(plan.get("target_event_types")) if compact_text(x)])
    plan["relation_hints"] = unique_keep_order([compact_text(x) for x in ensure_list(plan.get("relation_hints")) if compact_text(x)])
    plan["query_terms"] = [compact_text(x) for x in ensure_list(plan.get("query_terms")) if compact_text(x)]
    plan["sub_questions"] = normalize_sub_questions(plan.get("sub_questions"))

    if question and question not in plan["query_terms"]:
        plan["query_terms"].append(question)
    if plan["rewritten_question"] and plan["rewritten_question"] not in plan["query_terms"]:
        plan["query_terms"].append(plan["rewritten_question"])
    for slot_value in plan["slots"].values():
        if slot_value and slot_value not in plan["query_terms"]:
            plan["query_terms"].append(slot_value)
    plan["query_terms"] = unique_keep_order(plan["query_terms"])
    if enable_weather_planning:
        raw_weather = raw.get("weather_request") if isinstance(raw, dict) else None
        if not isinstance(raw_weather, dict) and isinstance(raw, dict):
            if any(
                key in raw
                for key in (
                    "need_weather",
                    "weather_location",
                    "weather_date",
                    "weather_forecast_days",
                )
            ):
                raw_weather = {
                    "needed": raw.get("need_weather"),
                    "location": raw.get("weather_location"),
                    "date": raw.get("weather_date"),
                    "forecast_days": raw.get("weather_forecast_days"),
                    "reason": raw.get("weather_reason"),
                }
        plan["weather_request"] = normalize_weather_request(
            raw_weather,
            question=question,
            location_hint=compact_text((plan.get("slots") or {}).get("location")),
            current_date=current_date,
        )
    return plan

def view_enabled(plan: Dict[str, Any], view_name: str) -> bool:
    """已废弃：视图启用由 AgenticRetrievalPipeline 的 enabled_views 决定。

    保留此函数只为兼容尚未迁移的旧入口（scripts/agentic_retrieval/*），恒返回 True。
    """
    return True

def make_candidate(
    *,
    evidence_uid: str,
    evidence_text: str,
    source_view: str,
    view_score: float,
    doc_id: Any = None,
    chunk_uid: str = "",
    chunk_id: Any = None,
    keypoint_uid: str = "",
    event_type_name: str = "",
    pdf_page_start: Any = None,
    pdf_page_end: Any = None,
    pdf_pages: Optional[List[Any]] = None,
    pdf_page_exact: bool = False,
    page_status: str = "",
    matched_facts: Optional[List[Dict[str, Any]]] = None,
    matched_routes: Optional[List[str]] = None,
    reasons: Optional[List[str]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    item = {
        "evidence_uid": compact_text(evidence_uid),
        "evidence_text": compact_text(evidence_text),
        "source_view": source_view,
        "view_score": float(view_score or 0.0),
        "doc_id": doc_id,
        "chunk_uid": compact_text(chunk_uid),
        "chunk_id": chunk_id,
        "keypoint_uid": compact_text(keypoint_uid),
        "event_type_name": compact_text(event_type_name),
        "pdf_page_start": pdf_page_start,
        "pdf_page_end": pdf_page_end,
        "pdf_pages": list(pdf_pages or []),
        "pdf_page_exact": bool(pdf_page_exact),
        "page_status": compact_text(page_status),
        "matched_facts": matched_facts or [],
        "matched_routes": matched_routes or [source_view],
        "reasons": reasons or [],
    }
    if extra:
        item.update(extra)
    return item

def candidate_text_key(candidate: Dict[str, Any]) -> str:
    # Use the complete normalized text.  Truncating to 500 characters can
    # incorrectly merge long Evidence records that only share a prefix.
    text = unicodedata.normalize("NFKC", compact_text(candidate.get("evidence_text")))
    return norm_for_match(text)

def uid_sort_key(uid: Any):
    text = str(uid or "")
    parts = []
    for p in re.split(r"[_:]+", text):
        if p.isdigit():
            parts.append((0, int(p)))
        else:
            parts.append((1, p))
    return parts
