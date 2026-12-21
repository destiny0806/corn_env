# -*- coding: utf-8 -*-
"""领域 profile 注册表：把“领域知识”从检索逻辑中抽离。

设计原则
--------
1. 领域由调用方**显式**指定，程序不做自动判定：
   - 环境变量 ``KG_DOMAIN_PROFILE``（默认 ``agri``）；
   - 进程内 :func:`set_active_profile`，优先级更高，供上层按参数覆盖。
2. 默认 profile ``agri`` 的每一项取值都与改造前的硬编码常量一致，
   保证农业场景的检索结果不变。
3. 新增领域只需在本文件登记一个 :class:`DomainProfile`，检索代码无需改动。

注意
----
``online.agentic_retrieval.step_00_schemas`` 在导入时会读取当前 profile，
因此切换领域时必须在 import 之前设置 ``KG_DOMAIN_PROFILE``。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Mapping, Optional, Tuple

from kg_clean.lang import LANG_EN, LANG_ZH, resolve_lang

DEFAULT_PROFILE_NAME = "agri"
PROFILE_ENV_VAR = "KG_DOMAIN_PROFILE"

# Fact 节点上真实存在的限定字段（属于图 schema 层，不是领域层）。
GRAPH_QUALIFIER_FIELDS: Tuple[str, ...] = ("crop", "disease", "location", "time")


@dataclass(frozen=True)
class DomainProfile:
    """一个领域的全部可插拔配置。"""

    name: str
    description: str
    # 规划器提示词与计划 schema 中出现的槽位（有序；值恒为空串）。
    slots: Mapping[str, str]
    # 事件类型枚举；无领域事件体系的语料留空。
    event_types: Tuple[str, ...]
    # 参与 fact 打分的槽位及其权重。
    slot_weights: Mapping[str, float]
    # 参与"冲突判定 + 扣分"的槽位集合：值不匹配即判 conflict，
    # 并按 conflict_penalty 统一扣分。
    conflict_slots: Tuple[str, ...]
    # 槽位冲突的统一扣分（单一可标定参数，不再按槽位分档）。
    conflict_penalty: float
    # 必须命中的"硬"槽位，用于 required_slot_coverage。
    required_slots: Tuple[str, ...]
    # 一旦冲突就直接判负的槽位。
    hard_conflict_slots: Tuple[str, ...]
    # 子问题从父问题继承的槽位。
    inherit_slots: Tuple[str, ...]
    # relation_view 用来做锚点的槽位。
    relation_anchor_slots: Tuple[str, ...]
    # relation_view 的候选门控：
    #   "strict" —— 锚点与关系谓词必须同时命中同一条 Fact（农业 schema 的默认，精度优先）；
    #   "recall" —— 锚点、谓词、关系词命中任意一个即入选，交由 coarse_score 与后续细排排序。
    # 公共多跳语料里，锚点事实的谓词常与问句要的关系不同名（如 "release year" vs "released_in"），
    # strict 会把整条事实掐掉，因此公共域用 recall。
    relation_gate_mode: str = "strict"
    # 关系族词表：族名 -> 触发词。
    relation_families: Mapping[str, Tuple[str, ...]] = None  # type: ignore[assignment]
    # 过于泛化、不适合当检索词的关键词。
    generic_query_terms: FrozenSet[str] = frozenset()
    # Fact 节点上的限定字段；默认为公共图 schema。
    graph_qualifier_fields: Tuple[str, ...] = GRAPH_QUALIFIER_FIELDS
    # 规划器提示词里的系统角色描述（“……知识图谱问答系统”）。
    system_scenario: str = "知识图谱问答"
    # 提示词第 1 条"指代不清"的示例词；留空则只保留通用表述。
    deixis_examples: Tuple[str, ...] = ()
    # 提示词"复合需求需要拆子问题"的示例；通用示例写在模板里，这里只放领域补充。
    composite_examples: Tuple[str, ...] = ()
    # 该领域默认的提示词语言（zh/en）。仅为兜底，显式参数与 KG_PROMPT_LANG 优先级更高。
    prompt_lang: str = LANG_ZH
    # relation_hints 的示例词表。
    relation_hint_examples: Tuple[str, ...] = ()
    # intent 枚举（写进提示词）。
    intents: Tuple[str, ...] = ()
    # answer_type 枚举（写进提示词）。
    answer_types: Tuple[str, ...] = ()
    # 查询改写 "entity" 变体使用的槽位（顺序即拼接顺序）。
    query_variant_slots: Tuple[str, ...] = ()
    # 查询改写 "metric" 变体使用的槽位（顺序即拼接顺序）。
    metric_variant_slots: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.relation_families is None:
            object.__setattr__(self, "relation_families", {})

    @property
    def conflict_penalties(self) -> Dict[str, float]:
        """兼容旧接口：把统一扣分展开成"槽位 -> 扣分"映射。"""
        return {slot: self.conflict_penalty for slot in self.conflict_slots}

    def slot_names(self) -> List[str]:
        return list(self.slots)

    def slot_template(self) -> Dict[str, str]:
        return {name: "" for name in self.slots}

    @property
    def is_agri(self) -> bool:
        return self.name == "agri"


# ---------------------------------------------------------------------------
# AGRI 槽位权重：两档结构（限定槽位档 / 主体槽位档）。
#
# score_fact_slots 用的是加权平均（分母 = 已请求槽位权重之和），因此绝对数值
# 不重要，只有"限定档 : 主体档"的比值 r 有意义——这正是本步骤唯一需要标定
# 的自由度。标定期间用 KG_AGRI_QUALIFIER_WEIGHT / KG_AGRI_SUBJECT_WEIGHT 扫参，
# 定型后把下面两个默认值改成最终取值即可。
# ---------------------------------------------------------------------------
AGRI_QUALIFIER_SLOTS: Tuple[str, ...] = ("location", "time", "disease", "crop")
AGRI_SUBJECT_SLOTS: Tuple[str, ...] = ("subject", "object")
AGRI_QUALIFIER_WEIGHT = float(os.environ.get("KG_AGRI_QUALIFIER_WEIGHT", "1.0"))
AGRI_SUBJECT_WEIGHT = float(os.environ.get("KG_AGRI_SUBJECT_WEIGHT", "1.0"))


AGRI_PROFILE = DomainProfile(
    name="agri",
    description="作物病害知识图谱（默认；取值与改造前硬编码一致）",
    prompt_lang=LANG_ZH,
    slots={
        "crop": "",
        "disease": "",
        "location": "",
        "time": "",
        "symptom": "",
        "control_method": "",
        "subject": "",
        "object": "",
    },
    system_scenario="作物病虫害",
    deixis_examples=("当地", "这里", "这个病", "这种症状"),
    composite_examples=("原因+措施", "症状+防治"),
    relation_hint_examples=("防治", "导致", "形成", "发生条件", "传播", "侵染", "颜色", "形态"),
    intents=(
        "relation_question",
        "control_measure_question",
        "risk_factor_question",
        "symptom_question",
        "pathogen_question",
        "compare_question",
        "general_question",
    ),
    answer_types=(
        "relationship_explanation",
        "list_answer",
        "fact_answer",
        "summary_answer",
        "composite_answer",
    ),
    query_variant_slots=("time", "location", "crop", "disease"),
    metric_variant_slots=("subject", "object"),
    event_types=(
        "病害信息与病原",
        "病害发生与流行",
        "症状与侵染",
        "发生条件与风险因素",
        "危害程度与损失",
        "防控措施",
        "其他",
    ),
    # 两档权重：限定槽位（location/time/disease/crop）+ 主体槽位（subject/object）。
    slot_weights={
        **{name: AGRI_QUALIFIER_WEIGHT for name in AGRI_QUALIFIER_SLOTS},
        **{name: AGRI_SUBJECT_WEIGHT for name in AGRI_SUBJECT_SLOTS},
    },
    # 冲突槽位集合与原分档表一致；扣分统一为单一标量。location/time 属硬否决槽位，
    # 该值不参与排序，仅用于合成 conflict_penalty 与置位 has_hard_conflict。
    conflict_slots=("location", "time", "disease", "crop"),
    conflict_penalty=0.60,
    required_slots=("location", "time", "disease", "crop"),
    hard_conflict_slots=("location", "time"),
    inherit_slots=("crop", "disease", "location", "time"),
    relation_anchor_slots=("disease", "crop", "symptom", "control_method", "subject"),
    relation_gate_mode="strict",
    relation_families={
        "发生时间": ("发生时间", "爆发时间", "发病时期", "流行时期", "始见期", "高发期", "月份", "季节"),
        "发生条件": ("发生条件", "流行条件", "适宜条件", "诱发因素", "气象条件", "有利于", "促进", "影响"),
        "防治措施": ("防治措施", "防控方法", "防治方法", "推荐药剂", "药剂防治", "施药方式", "喷施", "防控"),
        "药剂用量": ("药剂用量", "推荐用量", "使用浓度", "施用剂量", "剂量", "浓度"),
        "症状表现": ("症状表现", "典型症状", "叶片表现", "病斑特征", "症状", "表现为", "形态"),
        "危害影响": ("危害影响", "危害程度", "导致减产", "产量损失", "减产", "损失"),
        "统计指标": ("统计指标", "发生面积", "病株率", "病情指数", "天数", "比例", "检出率"),
        "病原信息": ("病原", "病原菌", "菌源", "来源", "传播", "侵染"),
    },
    generic_query_terms=frozenset({
        "发生", "发生期间", "超过", "天数", "多少", "查询", "气象条件",
        "发生条件与风险因素", "病害发生与流行",
    }),
)


# ---------------------------------------------------------------------------
# 公共域的"条件槽位"扩展（默认关闭，行为与改造前逐位一致）。
#
# 背景：公共图 schema 里 location/time 是真实存在的限定字段，但 public profile
# 的查询侧只有 subject/object/relation，而 score_fact_slots 只遍历"查询侧槽位"，
# 于是 row["qualifiers"] 永不被读取（K 视图的 slot/coverage/strong 空转）。
#
# 打开本开关后：查询侧增加 location/time 两个槽位，qualifier 分支被激活。
# 注意：必须在 import 之前设置（step_00_schemas 在导入时固化槽位模板），
# 且必须配合"重新生成 planner 计划"，否则旧计划里没有这两个键。
# ---------------------------------------------------------------------------
PUBLIC_QUALIFIER_SLOTS_ENABLED = os.environ.get("KG_PUBLIC_QUALIFIER_SLOTS", "0") == "1"
PUBLIC_QUALIFIER_WEIGHT = float(os.environ.get("KG_PUBLIC_QUALIFIER_WEIGHT", "0.30"))

_PUBLIC_SLOTS: Dict[str, str] = {"subject": "", "object": "", "relation": ""}
_PUBLIC_SLOT_WEIGHTS: Dict[str, float] = {"subject": 0.45, "object": 0.35, "relation": 0.20}
if PUBLIC_QUALIFIER_SLOTS_ENABLED:
    _PUBLIC_SLOTS = {**_PUBLIC_SLOTS, "location": "", "time": ""}
    _PUBLIC_SLOT_WEIGHTS = {
        **_PUBLIC_SLOT_WEIGHTS,
        "location": PUBLIC_QUALIFIER_WEIGHT,
        "time": PUBLIC_QUALIFIER_WEIGHT,
    }


PUBLIC_PROFILE = DomainProfile(
    name="public",
    description="公共多跳问答（通用 s/p/o 槽位；无领域限定字段）",
    # 通用槽位层：两域共用，匹配时自动对应 Fact 的 s / p / o。
    slots=_PUBLIC_SLOTS,
    system_scenario="公共领域",
    prompt_lang=LANG_EN,
    deixis_examples=("this place", "that person", "the aforementioned film"),
    composite_examples=("多跳推理", "跨实体比较", "时间/地点并列"),
    relation_hint_examples=("located_in", "born_in", "directed_by", "released_in", "part_of"),
    intents=("general_question", "comparison_question", "bridge_question", "multi_hop_question"),
    answer_types=("fact_answer", "list_answer", "summary_answer", "comparison_answer"),
    query_variant_slots=("subject", "object"),
    metric_variant_slots=("relation",),
    event_types=(),
    # 公共域权重独立给定：不能沿用农业权重（那里 subject/object 只占 0.12/0.08）。
    slot_weights=_PUBLIC_SLOT_WEIGHTS,
    # 公共 KG 只抽 location/time 两类限定字段（见 kg_clean.extraction_profile.PUBLIC_PROFILE），
    # 检索侧必须与抽取侧对齐，否则 crop/disease 槽位会去读一个永远为空的 qualifier，
    # 而不是回落到 s/p/o。
    graph_qualifier_fields=("location", "time"),
    # 先不设冲突惩罚与硬冲突，避免误杀多跳证据；观察一版指标后再调。
    conflict_slots=(),
    conflict_penalty=0.0,
    required_slots=(),
    hard_conflict_slots=(),
    # 多跳子问题的实体通常与主问题不同，继承会注入错误约束，因此不继承。
    inherit_slots=(),
    relation_anchor_slots=("subject", "object"),
    relation_gate_mode="recall",
    relation_families={},
    generic_query_terms=frozenset(),
)


PROFILES: Dict[str, DomainProfile] = {
    AGRI_PROFILE.name: AGRI_PROFILE,
    PUBLIC_PROFILE.name: PUBLIC_PROFILE,
}

# 便于外部按习惯名引用。
PROFILE_ALIASES: Dict[str, str] = {
    "default": "agri",
    "corn": "agri",
    "generic": "public",
    "hotpotqa": "public",
    "2wiki": "public",
}

_active_name: Optional[str] = None


def available_profiles() -> List[str]:
    return sorted(PROFILES)


def resolve_profile_name(name: Optional[str]) -> str:
    key = (name or "").strip().lower()
    if not key:
        key = DEFAULT_PROFILE_NAME
    key = PROFILE_ALIASES.get(key, key)
    if key not in PROFILES:
        raise ValueError(
            f"未知领域 profile: {name!r}；可用取值: {', '.join(available_profiles())}"
            f"（别名: {', '.join(sorted(PROFILE_ALIASES))}）"
        )
    return key


def get_profile(name: Optional[str]) -> DomainProfile:
    return PROFILES[resolve_profile_name(name)]


def set_active_profile(name: str) -> DomainProfile:
    """显式指定当前进程使用的领域 profile（覆盖环境变量）。"""
    global _active_name
    _active_name = resolve_profile_name(name)
    return PROFILES[_active_name]


def active_profile_name() -> str:
    if _active_name is None:
        return resolve_profile_name(os.getenv(PROFILE_ENV_VAR))
    return _active_name


def active_profile() -> DomainProfile:
    return PROFILES[active_profile_name()]


def profile_for_plan(plan: Optional[Mapping[str, Any]]) -> DomainProfile:
    """按 plan 自带的 slot_profile 取领域；缺省回退到当前进程 profile。

    plan 自带领域标识后，同一进程可以安全地混合处理不同领域的请求。
    """
    name = ""
    if isinstance(plan, Mapping):
        name = str(plan.get("slot_profile") or "").strip()
    if not name:
        return active_profile()
    return get_profile(name)


def prompt_lang_for(
    question: Optional[str] = None,
    *,
    explicit: Optional[str] = None,
    profile: Optional[DomainProfile] = None,
) -> str:
    """解析当前上下文应使用的提示词语言，返回 ``zh`` 或 ``en``。

    优先级：``explicit`` > 环境变量 ``KG_PROMPT_LANG`` > ``profile.prompt_lang`` > ``zh``。
    ``question`` 只在上面某一层显式配置为 ``auto`` 时参与判断。
    """
    prof = profile or active_profile()
    return resolve_lang(question, explicit=explicit, default=prof.prompt_lang)
