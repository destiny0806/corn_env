# -*- coding: utf-8 -*-
"""离线抽取 profile：把"领域知识"从 02~07、10 的抽取提示词里抽离。

与在线侧 ``online/agentic_retrieval/domain_profiles.py`` 对应：
- 同一个环境变量 ``KG_DOMAIN_PROFILE``（默认 ``agri``）选择领域，调用方只需给一个标识；
- 领域由调用方**显式**指定，程序不做自动判定；
- ``agri`` 的每个取值都与改造前的硬编码文案逐字一致；
- ``public`` 面向公共/英文语料：示例词换成英文，事件类型收敛为单一通用类型。

注意
----
``kg_clean.config`` 在 import 期会读取当前 profile 的事件类型，因此切换领域必须
在 import 之前设置 ``KG_DOMAIN_PROFILE``（或调用 :func:`set_active_profile`）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

DEFAULT_PROFILE_NAME = "agri"
PROFILE_ENV_VAR = "KG_DOMAIN_PROFILE"

# 中文数量词（提示词里"只允许 X 个字段"用）。
_CN_NUMERALS = {1: "一", 2: "两", 3: "三", 4: "四", 5: "五", 6: "六"}


def cn_numeral(count: int) -> str:
    return _CN_NUMERALS.get(int(count), str(int(count)))


@dataclass(frozen=True)
class ExtractionProfile:
    """一个领域的离线抽取配置。"""

    name: str
    description: str
    # 各脚本系统提示词里的角色名（"你是{...}。"）
    keypoint_system_role: str          # 05 SYSTEM_PROMPT
    keypoint_body_role: str            # 05 正文首行
    evidence_system_role: str          # 06 SYSTEM_PROMPT
    triple_system_role: str            # 07 SYSTEM_PROMPT
    normalize_system_role: str         # 10 SYSTEM_PROMPT 首行
    # 05：判断文本块是否值得抽取
    knowledge_scope: Tuple[str, ...]      # 与...等无关
    noise_types: Tuple[str, ...]          # 通常不需要抽取的内容
    extractable_sections: Tuple[str, ...]  # 可以抽取的章节
    chunk_domain_phrase: str              # "明确的{...}"
    # 06：概述型/引导型句子示例（“本文介绍”“概述如下”…）
    evidence_overview_examples: Tuple[str, ...]
    # 06：优先选择的证据句内容
    evidence_focus: Tuple[str, ...]
    # 07：任务表述 + 概述型句子示例 + qualifiers 允许字段
    triple_task_phrase: str
    triple_overview_examples: Tuple[str, ...]
    qualifier_fields: Tuple[str, ...]
    # 10：归一化判断要检查的约束维度
    normalization_facets: Tuple[str, ...]
    # 事件类型表（id/name 必须与下游产物一致）
    event_types: Tuple[Mapping[str, Any], ...] = ()
    # 无法判断事件类型时的兜底项
    fallback_event_type: Optional[Mapping[str, Any]] = None
    # 05 提示词 JSON 示例里展示的事件类型（仅用于示例，不影响抽取）
    keypoint_example_event_type: Optional[Mapping[str, Any]] = None
    # 09 HAC 聚类时给词条拼接的 embedding instruction 前缀（key=类别名）。
    # agri 逐字保留改造前的中文文案；public 用英文。
    # TODO(bge-m3): 后续把 HAC 编码统一到 bge-m3 服务时，这里的 instruction 需按
    #   bge-m3 的用法再复核（bge-m3 检索型 instruction 与 bge-large-zh 不同）。
    hac_instruction_prefixes: Mapping[str, str] = field(default_factory=dict)
    # 语料/提示词主语言：分句等文本处理按它选择规则（与在线 domain_profiles.prompt_lang 同名）。
    prompt_lang: str = "zh"

    def event_type_names(self) -> List[str]:
        return [str(x["name"]) for x in self.event_types]

    def fallback_event_type_name(self) -> str:
        if self.fallback_event_type:
            return str(self.fallback_event_type["name"])
        return self.event_type_names()[-1] if self.event_types else ""


AGRI_PROFILE = ExtractionProfile(
    name="agri",
    description="作物病害科技文献（默认；取值与改造前硬编码逐字一致）",
    keypoint_system_role="作物病害知识抽取助手",
    keypoint_body_role="农业病虫害知识抽取助手",
    evidence_system_role="作物病害知识图谱证据句抽取助手",
    triple_system_role="农业病害知识图谱三元组抽取助手",
    normalize_system_role="农业病害知识图谱归一化审查专家",
    knowledge_scope=("作物病害", "虫害", "病原", "症状", "发生流行", "风险因素", "危害损失", "防控措施"),
    noise_types=("参考文献", "致谢", "基金项目", "作者单位", "通讯作者", "版权声明", "页眉页脚", "目录", "无实际知识含义的标题"),
    extractable_sections=("摘要", "引言", "结论", "讨论"),
    chunk_domain_phrase="作物病虫害知识",
    evidence_overview_examples=("本文介绍", "概述如下", "包括以下", "研究表明"),
    evidence_focus=("具体病害", "病原", "症状", "发生条件", "危害", "防控措施"),
    triple_task_phrase="农业病害知识三元组",
    triple_overview_examples=("本文介绍", "概述如下", "包括以下"),
    qualifier_fields=("location", "time", "crop", "disease"),
    normalization_facets=("作物", "病害", "地区", "时间", "剂量", "数值", "阶段", "对象"),
    event_types=[{'id': 1, 'code': 'occurrence_epidemic', 'name': '病害发生与流行', 'description': '发生、出现、报道、检出、暴发、流行、扩散、蔓延等情况。'},
 {'id': 2, 'code': 'symptom_infection', 'name': '症状与侵染', 'description': '侵染、感染、症状、病斑、霉层、孢子堆、腐烂、萎蔫、坏死等。'},
 {'id': 3, 'code': 'disease_pathogen_info', 'name': '病害信息与病原', 'description': '病害名称、别名、寄主、病原菌、鉴定、分离、致病性等。'},
 {'id': 4, 'code': 'risk_factor', 'name': '发生条件与风险因素', 'description': '温度、湿度、降雨、密植、品种、抗性、田间管理等风险因素。'},
 {'id': 5, 'code': 'damage_loss', 'name': '危害程度与损失', 'description': '发病率、病情指数、严重度、减产、品质下降、经济损失等。'},
 {'id': 6, 'code': 'control_measure', 'name': '防控措施', 'description': '药剂防治、抗病品种、种子处理、栽培管理、轮作、生物防治等。'},
 {'id': 7, 'code': 'other', 'name': '其他', 'description': '与作物病害知识相关但不能归入以上类型的内容。'}],
    fallback_event_type={"id": 7, "code": "other", "name": "其他", "description": "与作物病害知识相关但不能归入以上类型的内容。"},
    keypoint_example_event_type={"id": 4, "name": "发生条件与风险因素"},
    hac_instruction_prefixes={
        "entities": "为这个农业病害知识图谱实体词生成语义表示：",
        "relations": "为这个农业病害知识图谱关系词生成语义表示：",
        "locations": "为这个农业病害知识图谱地点词生成语义表示：",
        "times": "为这个农业病害知识图谱时间词生成语义表示：",
        "crops": "为这个农业作物名称生成语义表示：",
        "diseases": "为这个作物病害名称生成语义表示：",
    },
    prompt_lang="zh",
)


PUBLIC_PROFILE = ExtractionProfile(
    name="public",
    description="公共/开放领域语料（英文示例 + 单一通用事件类型）",
    keypoint_system_role="公共领域知识抽取助手",
    keypoint_body_role="公共领域知识抽取助手",
    evidence_system_role="公共领域知识图谱证据句抽取助手",
    triple_system_role="公共领域知识图谱三元组抽取助手",
    normalize_system_role="公共领域知识图谱归一化审查专家",
    knowledge_scope=("人物", "地点", "组织", "作品", "事件", "时间", "数量", "因果关系", "比较关系"),
    noise_types=("References", "Acknowledgements", "Funding", "Author affiliations", "Corresponding author",
                 "Copyright", "headers/footers", "table of contents", "section headings without knowledge"),
    extractable_sections=("Abstract", "Introduction", "Conclusion", "Discussion"),
    chunk_domain_phrase="事实性知识",
    evidence_overview_examples=("this article introduces", "as follows", "the following", "studies show"),
    evidence_focus=("人物", "地点", "组织", "作品", "时间", "数量", "因果关系"),
    triple_task_phrase="事实知识三元组",
    triple_overview_examples=("this article introduces", "as follows", "the following"),
    qualifier_fields=("location", "time"),
    normalization_facets=("实体类型", "时间", "地点", "数量", "单位", "语义角色", "指代对象"),
    event_types=(
        {"id": 0, "code": "general_knowledge", "name": "general_knowledge",
         "description": "开放领域事实知识。"},
    ),
    fallback_event_type={"id": 0, "code": "general_knowledge", "name": "general_knowledge",
                         "description": "开放领域事实知识。"},
    keypoint_example_event_type={"id": 0, "name": "general_knowledge"},
    hac_instruction_prefixes={
        "entities": "Represent this entity name for knowledge graph clustering: ",
        "relations": "Represent this relation phrase for knowledge graph clustering: ",
        "locations": "Represent this location name for knowledge graph clustering: ",
        "times": "Represent this time expression for knowledge graph clustering: ",
        "crops": "Represent this crop name for knowledge graph clustering: ",
        "diseases": "Represent this disease name for knowledge graph clustering: ",
    },
    prompt_lang="en",
)


PROFILES: Dict[str, ExtractionProfile] = {
    AGRI_PROFILE.name: AGRI_PROFILE,
    PUBLIC_PROFILE.name: PUBLIC_PROFILE,
}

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
    key = (name or "").strip().lower() or DEFAULT_PROFILE_NAME
    key = PROFILE_ALIASES.get(key, key)
    if key not in PROFILES:
        raise ValueError(
            f"未知离线抽取 profile: {name!r}；可用取值: {', '.join(available_profiles())}"
            f"（别名: {', '.join(sorted(PROFILE_ALIASES))}）"
        )
    return key


def get_profile(name: Optional[str]) -> ExtractionProfile:
    return PROFILES[resolve_profile_name(name)]


def set_active_profile(name: str) -> ExtractionProfile:
    """显式指定当前进程使用的抽取 profile（覆盖环境变量）。"""
    global _active_name
    _active_name = resolve_profile_name(name)
    return PROFILES[_active_name]


def active_profile_name() -> str:
    if _active_name is None:
        return resolve_profile_name(os.getenv(PROFILE_ENV_VAR))
    return _active_name


def active_profile() -> ExtractionProfile:
    return PROFILES[active_profile_name()]
