# -*- coding: utf-8 -*-
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .io_utils import compact_text, normalize_space
from .lang import cjk_ratio

# ---- 分句参数（可按语料调整）----
MAX_SENTENCE_CHARS = 120      # 主分句切出来的片段超过这个长度，判定为"没切开"，触发二级切分
SOFT_SPLIT_TARGET_CHARS = 60  # 二级切分沿弱分隔符累积，接近这个长度才允许切一刀，避免碎成几个字一条
HARD_CUT_CHARS = 200          # 三级兜底：连弱分隔符都没有时按定长硬切，防止出现几百字的"一句话"
MIN_FRAGMENT_CHARS = 4        # 二级/三级切分产出片段的最短长度，太短的丢弃

# 主分隔符：中文/英文终止符 + 分号（分号在中文科技文献里通常也是独立小句边界，新增）。
# 英文句号单独处理：只有「字母/%/右括号 + 句号」后面紧跟「空格+大写字母」或到结尾，才当句末，
# 避免把 "82.7%"、"3. Institute" 这类小数、列表编号里的句号也切开。
SENTENCE_END_RE = re.compile(
    r"(?<=[。！？!?；;])"
    r"|(?<=[a-zA-Z%\)]\.)(?=\s+[A-Z]|\s*$)"
)

# 弱分隔符：逗号、顿号，只在主分句失败（超长）时才用来做二级切分
WEAK_SPLIT_RE = re.compile(r"[，,、]")

# ---- 英文分句参数 ----
# 中文按"字"计长，英文按"字符"计长，同样 120 字符对英文太短，会把正常长句/并列句
# 切碎。因此拉丁语料单独一套阈值：只在真的超长时才兜底切分。
EN_MAX_SENTENCE_CHARS = 240
EN_SOFT_SPLIT_TARGET_CHARS = 120
EN_HARD_CUT_CHARS = 320
EN_MIN_FRAGMENT_CHARS = 4

# 英文句末：.!? 之后跟空白 + 大写/数字/引号开头，或到结尾。
EN_SENTENCE_END_RE = re.compile(
    r"(?<=[.!?])(?=\s+[\"'“”‘’(]*[A-Z0-9]|\s*$)"
)

# 常见缩写词尾：其后的句点不算句末（避免把 "Mr. Smith"/"U.S. Army" 切开）。
EN_ABBREV_RE = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|St|No|Vol|Fig|Eq|Ref|vs|etc|Inc|Ltd|Jr|Sr|"
    r"U\.S|U\.K|e\.g|i\.e|cf|al)\.)$",
    re.IGNORECASE,
)

# 英文超长片段的二级/三级兜底：优先在分号/冒号后切，最后按定长硬切。
EN_WEAK_SPLIT_RE = re.compile(r"(?<=[;:])\s+")

# 标题层级补充规则只在"标题不含中文"时生效，保证中文语料行为不变。
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

# 结构性边界：论文摘要常见元信息字段名，OCR 结果里经常和正文粘在一起、中间没有标点，
# 单靠句末标点切不开，需要单独识别这类结构性边界（放在最前面切，优先级最高）。
STRUCTURAL_MARKERS = [
    "摘要", "关键词", "中图分类号", "文献标识码", "文章编号",
    "Abstract", "Key words", "Keywords",
]
STRUCTURAL_BOUNDARY_RE = re.compile(
    "(?=(?:" + "|".join(re.escape(m) for m in STRUCTURAL_MARKERS) + ")[:：]?)"
)


def _split_by_structural_markers(text: str) -> List[str]:
    parts = [p for p in STRUCTURAL_BOUNDARY_RE.split(text) if p.strip()]
    return parts if parts else [text]


def _reflow_long_segment(segment: str) -> List[str]:
    """主分句之后仍然超长（> MAX_SENTENCE_CHARS）的片段：
    沿逗号/顿号累积到接近 SOFT_SPLIT_TARGET_CHARS 才切一刀；
    连弱分隔符都没有的（比如连续数字表格）按 HARD_CUT_CHARS 定长硬切兜底。
    """
    if len(segment) <= MAX_SENTENCE_CHARS:
        return [segment]

    pieces = WEAK_SPLIT_RE.split(segment)
    out: List[str] = []
    buf = ""
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        candidate = (buf + "，" + piece) if buf else piece
        if len(candidate) >= SOFT_SPLIT_TARGET_CHARS:
            out.append(candidate)
            buf = ""
        else:
            buf = candidate
    if buf:
        out.append(buf)

    final: List[str] = []
    for p in out:
        if len(p) <= HARD_CUT_CHARS:
            final.append(p)
        else:
            for i in range(0, len(p), HARD_CUT_CHARS):
                final.append(p[i:i + HARD_CUT_CHARS])
    return final if final else [segment]


def split_sentences(text: str, lang: Optional[str] = None) -> List[str]:
    """分句。

    ``lang`` 由调用方按领域显式指定（``kg_clean.extraction_profile`` 的
    ``prompt_lang``），**不自动嗅探语料**：
        - ``None`` / ``"zh"``：原有中文路径，逐字不变；
        - ``"en"``：英文/拉丁路径（阈值与断句规则不同）；
        - ``"auto"``：按 CJK 比例嗅探（仅在调用方明确要求时启用）。
    """
    text = normalize_space(text)
    if not text:
        return []

    if lang == "auto":
        lang = "en" if is_latin_text(text) else "zh"
    if lang == "en":
        return _split_sentences_latin(text)

    out: List[str] = []
    for block in _split_by_structural_markers(text):
        raw_parts = [p.strip() for p in SENTENCE_END_RE.split(block) if p.strip()]
        if not raw_parts:
            raw_parts = [block]
        for part in raw_parts:
            part = part.strip()
            if not part:
                continue
            if len(part) <= MAX_SENTENCE_CHARS:
                # 主分句已经够短，走原来的最小长度判断，行为和旧版本完全一致
                part = compact_text(part)
                if len(part) >= 2:
                    out.append(part)
            else:
                # 主分句失败（没切开/切出来还是太长），二级/三级兜底切分
                for piece in _reflow_long_segment(part):
                    piece = compact_text(piece)
                    if len(piece) >= MIN_FRAGMENT_CHARS:
                        out.append(piece)
    return out


def is_latin_text(text: str, cjk_threshold: float = 0.05) -> bool:
    """几乎没有中文字符时，按拉丁/英文语料处理。"""
    return cjk_ratio(text) < cjk_threshold


def _reflow_long_segment_en(segment: str) -> List[str]:
    """英文片段仍然超长时的兜底：优先在分号/冒号后切，实在不行按定长硬切。

    与中文版不同，这里不会用逗号切分，也不会改写任何标点。
    """
    if len(segment) <= EN_MAX_SENTENCE_CHARS:
        return [segment]

    pieces = [p for p in EN_WEAK_SPLIT_RE.split(segment) if p.strip()]
    out: List[str] = []
    buf = ""
    for piece in pieces:
        candidate = (buf + " " + piece) if buf else piece
        if len(candidate) >= EN_SOFT_SPLIT_TARGET_CHARS:
            out.append(candidate.strip())
            buf = ""
        else:
            buf = candidate
    if buf.strip():
        out.append(buf.strip())

    final: List[str] = []
    for p in out:
        if len(p) <= EN_HARD_CUT_CHARS:
            final.append(p)
        else:
            for i in range(0, len(p), EN_HARD_CUT_CHARS):
                final.append(p[i:i + EN_HARD_CUT_CHARS])
    return final if final else [segment]


def _split_sentences_latin(text: str) -> List[str]:
    """英文/拉丁语料分句：只在 .!? 处断句，并回并缩写词误切。"""
    out: List[str] = []
    for block in _split_by_structural_markers(text):
        raw_parts = [p for p in EN_SENTENCE_END_RE.split(block)]
        merged: List[str] = []
        for part in raw_parts:
            if merged and EN_ABBREV_RE.search(merged[-1].rstrip()):
                merged[-1] = merged[-1] + part
            else:
                merged.append(part)
        for part in merged:
            part = part.strip()
            if not part:
                continue
            if len(part) <= EN_MAX_SENTENCE_CHARS:
                part = compact_text(part)
                if len(part) >= 2:
                    out.append(part)
            else:
                for piece in _reflow_long_segment_en(part):
                    piece = compact_text(piece)
                    if len(piece) >= EN_MIN_FRAGMENT_CHARS:
                        out.append(piece)
    return out


def first_text_field(item: Dict[str, Any], fields: List[str]) -> str:
    for field in fields:
        value = item.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def guess_title_level(text: str) -> int:
    """规则兜底：无法调用 LLM 时，粗略判断标题层级。"""
    t = compact_text(text)

    if re.match(r"^第[一二三四五六七八九十百千万0-9]+[章节篇部分]", t):
        return 1
    if re.match(r"^[一二三四五六七八九十]+[、.．]", t):
        return 1
    if re.match(r"^\d+[、.．]\s*\S+", t):
        dots = t.split()[0].count(".") if " " in t else t[:8].count(".")
        return min(dots + 1, 4) if dots else 1
    if re.match(r"^\d+\.\d+", t):
        return 2
    if re.match(r"^\d+\.\d+\.\d+", t):
        return 3
    # ---- 英文标题补充规则（仅当标题不含中文时生效，中文语料行为不变）----
    if not _CJK_CHAR_RE.search(t):
        if re.match(r"^(chapter|part|appendix|unit)\b", t, re.IGNORECASE):
            return 1
        if re.match(r"^section\b", t, re.IGNORECASE):
            return 2
        if re.match(r"^[IVXLCDM]+[.)]\s+\S+", t):
            return 1
        # 编号标题：编号后必须紧跟 ASCII 字母，且整行足够短（标题形态）。
        # 否则像 "4 ～ \\mathrm{...}"、"4 ． Xintai ..." 这类正文行会被误判成标题。
        if len(t) <= 80 and re.match(r"^\d+(\.\d+)*[.)]?\s+[A-Za-z]", t):
            dots = t.split()[0].count(".")
            return min(dots + 1, 4) if dots else 1
    if len(t) <= 20:
        return 2
    return 3
