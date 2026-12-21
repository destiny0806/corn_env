# -*- coding: utf-8 -*-
"""提示词语言解析：显式优先，绝不因为检测到输入语言就擅自改变既有行为。

语言来源优先级（高 → 低）：
    1. 调用方显式传入的 ``explicit``；
    2. 环境变量 ``KG_PROMPT_LANG``；
    3. 调用方给定的 ``default``（通常来自领域 profile）；
    4. 兜底 ``"zh"``。

``auto`` 是一个**显式选项**：只有当上面某一层明确等于 ``auto`` 时，
才会退化为"按输入文本检测语言"。

本模块不 import 项目内其它模块，避免循环依赖。
"""

from __future__ import annotations

import os
import re
from typing import Optional

PROMPT_LANG_ENV_VAR = "KG_PROMPT_LANG"

LANG_ZH = "zh"
LANG_EN = "en"
LANG_AUTO = "auto"

SUPPORTED_LANGS = (LANG_ZH, LANG_EN)
DEFAULT_LANG = LANG_ZH
# 当前提示词文本是单套中文；将来补英文提示词时改这里即可。
DEFAULT_PROMPT_TEXT_LANG = LANG_ZH

# 显式取值别名（大小写、连字符、中英文写法都接受）。
_LANG_ALIASES = {
    "zh": LANG_ZH,
    "cn": LANG_ZH,
    "zh-cn": LANG_ZH,
    "zh_cn": LANG_ZH,
    "zh-hans": LANG_ZH,
    "chinese": LANG_ZH,
    "中文": LANG_ZH,
    "汉语": LANG_ZH,
    "en": LANG_EN,
    "en-us": LANG_EN,
    "en_us": LANG_EN,
    "en-gb": LANG_EN,
    "english": LANG_EN,
    "英文": LANG_EN,
    "英语": LANG_EN,
    "auto": LANG_AUTO,
    "自动": LANG_AUTO,
}

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LETTER_RE = re.compile(r"[A-Za-z\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

# 中文字符占"字母类字符"的比例达到该阈值即判定为中文。
CJK_RATIO_THRESHOLD = 0.15

# 检索字段的语言约束：这些字段直接进 Milvus / Neo4j 查询，一旦被翻译成
# 另一种语言，检索就会打空。与输出语言约束分开表述，因为作用对象不同。
RETRIEVAL_LANGUAGE_DIRECTIVE = {
    LANG_ZH: (
        "rewritten_question、sub_question、query_terms、relation_hints 和 slots 的取值"
        "必须与用户提问使用同一种语言，禁止翻译成另一种语言。"
    ),
    LANG_EN: (
        "The values of rewritten_question, sub_question, query_terms, relation_hints and slots "
        "must stay in the same language as the user's question; never translate them."
    ),
}

# 输出语言约束：所有提示词共用这一份文案，避免各文件各写一份。
OUTPUT_LANGUAGE_DIRECTIVE = {
    LANG_ZH: "输出语言必须与用户提问的语言一致：用户用中文问就用中文回答，用户用英文问就用英文回答。",
    LANG_EN: (
        "Always write the answer in the same language as the user's question: "
        "answer in Chinese for a Chinese question, and in English for an English question."
    ),
}


def normalize_lang(value: Optional[str]) -> Optional[str]:
    """把显式配置值归一化为 ``zh`` / ``en`` / ``auto``；空值返回 None。"""
    key = (value or "").strip().lower()
    if not key:
        return None
    if key in _LANG_ALIASES:
        return _LANG_ALIASES[key]
    raise ValueError(
        f"未知语言取值: {value!r}；可用取值: {', '.join(SUPPORTED_LANGS)}、{LANG_AUTO}"
        f"（环境变量 {PROMPT_LANG_ENV_VAR}）"
    )


def cjk_ratio(text: Optional[str]) -> float:
    """中文字符占"字母类字符"的比例；没有字母类字符时返回 0.0。"""
    if not text:
        return 0.0
    letters = len(_LETTER_RE.findall(text))
    if not letters:
        return 0.0
    return len(_CJK_RE.findall(text)) / letters


def detect_lang(text: Optional[str]) -> Optional[str]:
    """按输入文本判断语言；无法判断（空串、纯数字/符号）时返回 None。"""
    if not text or not _LETTER_RE.search(text):
        return None
    return LANG_ZH if cjk_ratio(text) >= CJK_RATIO_THRESHOLD else LANG_EN


def needs_language_directive(
    question: Optional[str],
    *,
    prompt_text_lang: Optional[str] = None,
) -> bool:
    """提问语言与提示词文本语言不一致时，才需要显式插入语言约束。

    一致时约束恒等成立，插入它只会扰动模型输出（实测会让农业计划的
    query_terms 发生变化），因此不插入。
    """
    prompt_lang = normalize_lang(prompt_text_lang) or DEFAULT_PROMPT_TEXT_LANG
    question_lang = detect_lang(question)
    return bool(question_lang) and question_lang != prompt_lang


def resolve_lang(
    text: Optional[str] = None,
    *,
    explicit: Optional[str] = None,
    default: Optional[str] = None,
    env_value: Optional[str] = None,
) -> str:
    """解析提示词语言，返回 ``zh`` 或 ``en``。

    Args:
        text: 输入文本；仅当某一层显式配置为 ``auto`` 时才会被用来检测语言。
        explicit: 调用方显式指定的语言，优先级最高。
        default: 兜底语言，通常来自领域 profile。
        env_value: 覆盖环境变量读取（便于测试）。
    """
    env = os.getenv(PROMPT_LANG_ENV_VAR) if env_value is None else env_value
    for candidate in (explicit, env, default):
        lang = normalize_lang(candidate)
        if lang is None:
            continue
        if lang != LANG_AUTO:
            return lang
        detected = detect_lang(text)
        if detected:
            return detected
    return DEFAULT_LANG
