# -*- coding: utf-8 -*-
"""数值型 / 时间型词条的判定与规则归一化。

为什么需要单独一层：

* 百分比、浓度、用量这类词条（``50.1%`` / ``0.28 μg/cm²``）在 embedding 空间里
  彼此距离极小（实测 ``50.1%`` vs ``50.2%`` 余弦距离仅 0.041），放进 HAC 聚类
  必然抱团成与语义无关的噪声簇，所以必须从实体聚类里剔除，改由规则归一化。
* 时间型词条（``2015`` / ``2015年`` / ``2014—2023年``）不一样：同一年份的两种写法
  距离 0.053（应合并），而相邻年份 ``2015`` vs ``2016`` 距离 0.331（不会误并）。
  因此时间型应当保留并参与聚类，只是从 ``entities`` 归到 ``times`` 类别。

本模块被 08（准备归一化输入）、09（HAC 聚类过滤）与 11/12（构建 facts 时应用
归一化）共用，保证判定逻辑只有一个来源。
"""
from __future__ import annotations

import re


# 计量单位/量词：判数值型时会被剥离，剥离后若几乎没有汉字则认为该词条是纯数值。
NUMERIC_UNIT_TOKENS = (
    "个", "株", "片", "叶", "次", "倍", "亩", "元", "万元", "亿", "万",
    "℃", "度", "小时", "天", "年", "月", "日", "号", "代",
    "g", "kg", "mg", "μg", "ug", "mL", "ml", "L", "m2", "m²", "cm2", "cm²",
    "hm2", "hm²", "μm", "um", "nm", "mm", "cm", "m", "d", "h", "min", "s", "ai", "as",
)

_NUMERIC_STRIP_RE = re.compile(r"[\d\s\.．%％,，、~～\-—+/≤≥＜＞<>()（）\[\]【】²·:]")
_NUMERIC_UNIT_RE = re.compile("|".join(re.escape(u) for u in NUMERIC_UNIT_TOKENS), re.IGNORECASE)
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")

# 纯时间表达：年份 / 年份区间 / 年月 / 年旬 / 年月日。
_TIME_LIKE_RE = re.compile(
    r"^\s*(1[89]\d{2}|20\d{2})\s*(年|年度)?"
    r"(\s*[-—~～至到]\s*(1[89]\d{2}|20\d{2})\s*(年|年度)?)?"
    r"(\s*\d{1,2}\s*月)?"
    r"(\s*[上中下]\s*旬)?"
    r"(\s*\d{1,2}\s*[日号])?\s*$"
)


def is_numeric_like(text: str) -> bool:
    """判断词条是否基本由数字 + 计量单位组成（不含实质性语义词）。

    True  -> 视为数值型，不参与实体聚类。
    False -> 保留（例如 ``郑单958``、``40%氟硅唑`` 这类含实义名词的词条）。
    """
    text = "" if text is None else str(text)
    if not text:
        return False
    if not _HAN_RE.search(text) and not re.search(r"[A-Za-z]", text):
        return bool(re.search(r"\d", text))
    if not re.search(r"\d", text):
        return False
    residue = _NUMERIC_STRIP_RE.sub("", text)
    residue = _NUMERIC_UNIT_RE.sub("", residue)
    return len(_HAN_RE.findall(residue)) <= 1


def is_time_like(text: str) -> bool:
    """判断词条是否为纯时间表达（年份、年份区间、年月日等）。"""
    text = "" if text is None else str(text)
    if not text:
        return False
    return bool(_TIME_LIKE_RE.match(text))


def normalize_word(text: str) -> str:
    """词条的规则规范化（确定性，不依赖 embedding）。

    作用：
    * 全角数字/字母/标点 -> 半角（``80．54％`` -> ``80.54%``）
    * 范围连接符统一（``—`` / ``～`` / ``~`` -> ``-``，``2014—2023年`` -> ``2014-2023年``）
    * 上标单位统一（``m2`` / ``cm2`` / ``hm2`` -> ``m²`` / ``cm²`` / ``hm²``）
    * 数字与单位间空格压缩、连续空格压缩

    规范化后相同的词条会在 08 的 Counter 阶段直接合并计数，不必占用聚类与 LLM 调用。
    """
    text = "" if text is None else str(text)
    text = text.strip()
    if not text:
        return ""

    # 全角数字/字母 -> 半角
    out = []
    for ch in text:
        code = ord(ch)
        if code == 0x3000:
            out.append(" ")
        elif 0xFF01 <= code <= 0xFF5E:
            out.append(chr(code - 0xFEE0))
        else:
            out.append(ch)
    text = "".join(out)

    text = text.replace("％", "%")
    for sep in ("～", "~", "—", "－", "–", "−"):
        text = text.replace(sep, "-")
    text = re.sub(r"\s+", " ", text).strip()

    # 单位上标统一：m2/cm2/hm2 -> m²/cm²/hm²（前面允许是数字，如 667m2）
    text = re.sub(r"(?<![A-Za-z])(m|cm|hm)2(?![0-9A-Za-z])", lambda m: f"{m.group(1)}²", text)
    # 数字与单位之间的空格压掉：0.28 μg -> 0.28μg（保留纯字母单位之间的分隔）
    text = re.sub(r"(?<=\d)\s+(?=[%a-zA-Zμ])", "", text)
    # 数字与汉字量词之间的空格压掉：2023 年 -> 2023年、6 月 -> 6月
    text = re.sub(r"(?<=\d)\s+(?=[年月日天次代号旬季周℃度个株片叶倍亩元])", "", text)
    # 量词后紧接数字的空格也压掉：2023年 6月 -> 2023年6月
    text = re.sub(r"(?<=[年月日号])\s+(?=\d)", "", text)
    return text.strip()


def normalize_numeric(text: str) -> str:
    """数值型/时间型词条的归一化（``normalize_word`` 的兼容别名）。"""
    return normalize_word(text)
