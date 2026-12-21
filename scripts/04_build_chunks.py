#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""
04 根据 03_structure.json 构建 chunks。

输出：
    OUTPUT_ROOT/04_chunks.jsonl

说明：
    本版本保持输出字段与旧版 04_build_chunks.py 完全一致，但修正旧版在
    cfg.MAX_CHARS 处兜底硬切导致句子/词语被截断的问题。

核心策略：
    1. section 仍然是 chunk 构建边界，不跨 section 合并。
    2. section 内按 page_idx / order / paragraph_id 排序。
    3. paragraph 是第一优先级边界；不会先把整个 section 压成一行再切。
    4. 过长 paragraph 再按句末、分号、弱标点、空白位置逐级切。
    5. 只有完全找不到可用边界时才硬切。
"""

from kg_clean import config as cfg
from kg_clean.checkpoint import compute_fingerprint, is_up_to_date, save_checkpoint
from kg_clean.id_utils import chunk_uid
from kg_clean.io_utils import compact_text, read_json, write_jsonl
from kg_clean.output_paths import CHUNKS, STRUCTURE
from kg_clean.page_utils import page_fields


# 强边界：中文/英文终止符、分号。中文科技文献中分号经常是完整小句边界。
STRONG_BOUNDARY_RE = re.compile(
    r"(?<=[。！？!?；;])"
    r"|(?<=[a-zA-Z%\)]\.)(?=\s+[A-Z]|\s*$)"
)

# 弱边界：只在强边界仍然过长时使用。
WEAK_BOUNDARY_RE = re.compile(r"(?<=[，,、：:])")

# 常见结构性标记。用于避免摘要、关键词等和正文粘连时一直不切。
STRUCTURAL_MARKERS = [
    "摘要", "关键词", "中图分类号", "文献标识码", "文章编号",
    "Abstract", "Key words", "Keywords",
]
STRUCTURAL_BOUNDARY_RE = re.compile(
    r"(?=(?:" + "|".join(re.escape(x) for x in STRUCTURAL_MARKERS) + r")[:：]?)"
)

# 兜底硬切前优先寻找这些字符作为边界。
FALLBACK_BOUNDARY_CHARS = set("。！？!?；;，,、：: \t\n")


def _unique_keep_order(values: Iterable[Any]) -> List[Any]:
    out: List[Any] = []
    seen = set()
    for value in values:
        if value is None:
            continue
        key = str(value)
        if key in seen:
            continue
        seen.add(key)
        out.append(value)
    return out


def _split_by_boundary(text: str, pattern: re.Pattern[str]) -> List[str]:
    parts = [compact_text(x) for x in pattern.split(text) if compact_text(x)]
    return parts if parts else ([compact_text(text)] if compact_text(text) else [])


def _find_safe_cut(text: str, max_chars: int, hard_max_chars: int) -> int:
    """为没有标点的大段文本找一个尽量自然的切点。

    优先在 max_chars 之前寻找边界；找不到时，再在 max_chars 到 hard_max_chars
    之间向后寻找边界。仍找不到才返回 max_chars。
    """
    n = len(text)
    if n <= max_chars:
        return n

    hard_max_chars = max(max_chars, hard_max_chars)
    left_floor = max(1, int(max_chars * 0.60))
    right_limit = min(n, max_chars)

    for i in range(right_limit, left_floor, -1):
        if text[i - 1] in FALLBACK_BOUNDARY_CHARS:
            return i

    forward_limit = min(n, hard_max_chars)
    for i in range(max_chars + 1, forward_limit + 1):
        if text[i - 1] in FALLBACK_BOUNDARY_CHARS:
            return i

    return min(n, max_chars)


def _hard_split_safely(text: str, max_chars: int, hard_max_chars: int) -> List[str]:
    text = compact_text(text)
    if not text:
        return []
    out: List[str] = []
    rest = text
    while len(rest) > hard_max_chars:
        cut = _find_safe_cut(rest, max_chars, hard_max_chars)
        if cut <= 0:
            cut = max_chars
        piece = compact_text(rest[:cut])
        if piece:
            out.append(piece)
        rest = compact_text(rest[cut:])
    if rest:
        out.append(rest)
    return out


def _split_oversize_piece(text: str, max_chars: int, hard_max_chars: int) -> List[str]:
    """对单个过长片段逐级切分：结构标记 -> 强边界 -> 弱边界 -> 安全硬切。"""
    text = compact_text(text)
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    candidates: List[str] = []
    for structural_part in _split_by_boundary(text, STRUCTURAL_BOUNDARY_RE):
        for strong_part in _split_by_boundary(structural_part, STRONG_BOUNDARY_RE):
            if len(strong_part) <= max_chars:
                candidates.append(strong_part)
                continue

            weak_parts = _split_by_boundary(strong_part, WEAK_BOUNDARY_RE)
            if len(weak_parts) <= 1:
                candidates.extend(_hard_split_safely(strong_part, max_chars, hard_max_chars))
                continue

            buf = ""
            for weak_part in weak_parts:
                weak_part = compact_text(weak_part)
                if not weak_part:
                    continue
                if not buf:
                    buf = weak_part
                    continue
                candidate = compact_text(buf + " " + weak_part)
                if len(candidate) <= max_chars:
                    buf = candidate
                else:
                    if buf:
                        candidates.extend(_hard_split_safely(buf, max_chars, hard_max_chars))
                    buf = weak_part
            if buf:
                candidates.extend(_hard_split_safely(buf, max_chars, hard_max_chars))

    final: List[str] = []
    for item in candidates:
        item = compact_text(item)
        if not item:
            continue
        if len(item) <= hard_max_chars:
            final.append(item)
        else:
            final.extend(_hard_split_safely(item, max_chars, hard_max_chars))
    return final


def split_long_text(text: str, max_chars: int, hard_max_chars: Optional[int] = None) -> List[str]:
    """兼容旧函数名：输入一段文本，输出不超过 hard_max_chars 的片段列表。

    与旧版不同的是，这里不直接每 max_chars 字硬切，而是尽量在自然边界切。
    """
    hard_max_chars = hard_max_chars or max_chars
    text = compact_text(text)
    if len(text) <= max_chars:
        return [text] if text else []
    return _split_oversize_piece(text, max_chars, hard_max_chars)


def load_structures(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, dict) and isinstance(data.get("documents"), list):
        return [x for x in data["documents"] if isinstance(x, dict)]
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict) and data.get("doc_id"):
        return [data]
    return []


def _row_sort_key(row: Dict[str, Any]) -> Tuple[int, int, int]:
    return (
        int(row.get("page_idx") or 0),
        int(row.get("order") or 0),
        int(row.get("paragraph_id") or 0),
    )


def _append_piece(
    pieces: List[Dict[str, Any]],
    text: str,
    block_id: Any,
    page_idx: Any,
    *,
    max_chars: int,
    hard_max_chars: int,
) -> None:
    for part in split_long_text(text, max_chars, hard_max_chars):
        part = compact_text(part)
        if part:
            pieces.append({"text": part, "block_id": block_id, "page_idx": page_idx})


def _emit_chunk(
    *,
    doc_id: int,
    chunk_id: int,
    doc_title: str,
    section_id: int,
    title: Any,
    title_path: Any,
    split_index: int,
    parts: List[str],
    block_ids: List[Any],
    pages: List[Any],
) -> Dict[str, Any]:
    text = compact_text("\n".join(parts))
    return {
        "doc_id": doc_id,
        "chunk_id": chunk_id,
        "chunk_uid": chunk_uid(doc_id, chunk_id),
        "doc_title": doc_title,
        "section_id": section_id,
        "title": title,
        "title_path": title_path,
        "content": text,
        "source_block_ids": _unique_keep_order(block_ids),
        "char_count": len(text),
        "split_index": split_index,
        **page_fields(pages),
    }


def build_chunks(
    structure: Dict[str, Any],
    *,
    min_chars: int = cfg.MIN_CHARS,
    max_chars: int = cfg.MAX_CHARS,
    hard_max_chars: int = cfg.HARD_MAX_CHARS,
) -> List[Dict[str, Any]]:
    doc_id = int(structure["doc_id"])
    doc_title = structure["doc_title"]
    paras = structure.get("paragraphs", [])

    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for p in paras:
        if not isinstance(p, dict):
            continue
        grouped[int(p.get("section_id", 0) or 0)].append(p)

    chunks: List[Dict[str, Any]] = []
    chunk_id = 0

    for section_id in sorted(grouped.keys()):
        rows = sorted(grouped[section_id], key=_row_sort_key)
        if not rows:
            continue

        title = rows[0].get("title", "")
        title_path = rows[0].get("title_path", [])

        # paragraph 是第一优先级边界：逐段切分为 pieces，再装箱成 chunk。
        pieces: List[Dict[str, Any]] = []
        for row in rows:
            content = compact_text(row.get("content", ""))
            if not content:
                continue
            _append_piece(
                pieces,
                content,
                row.get("block_id"),
                row.get("page_idx"),
                max_chars=max_chars,
                hard_max_chars=hard_max_chars,
            )

        if not pieces:
            continue

        buf_parts: List[str] = []
        buf_block_ids: List[Any] = []
        buf_pages: List[Any] = []
        split_index = 0

        def flush() -> None:
            nonlocal chunk_id, split_index, buf_parts, buf_block_ids, buf_pages
            text = compact_text("\n".join(buf_parts))
            if not text:
                buf_parts = []
                buf_block_ids = []
                buf_pages = []
                return
            chunk_id += 1
            split_index += 1
            chunks.append(_emit_chunk(
                doc_id=doc_id,
                chunk_id=chunk_id,
                doc_title=doc_title,
                section_id=section_id,
                title=title,
                title_path=title_path,
                split_index=split_index,
                parts=buf_parts,
                block_ids=buf_block_ids,
                pages=buf_pages,
            ))
            buf_parts = []
            buf_block_ids = []
            buf_pages = []

        for piece in pieces:
            piece_text = compact_text(piece.get("text", ""))
            if not piece_text:
                continue
            piece_block_id = piece.get("block_id")

            if not buf_parts:
                buf_parts = [piece_text]
                buf_block_ids = [piece_block_id]
                buf_pages = [piece.get("page_idx")]
                continue

            current_text = compact_text("\n".join(buf_parts))
            candidate_text = compact_text("\n".join(buf_parts + [piece_text]))

            if len(candidate_text) <= max_chars:
                buf_parts.append(piece_text)
                buf_block_ids.append(piece_block_id)
                buf_pages.append(piece.get("page_idx"))
            elif len(current_text) < min_chars and len(candidate_text) <= hard_max_chars:
                # 避免生成过短 chunk；但仍然受 HARD_MAX_CHARS 保护。
                buf_parts.append(piece_text)
                buf_block_ids.append(piece_block_id)
                buf_pages.append(piece.get("page_idx"))
            else:
                flush()
                buf_parts = [piece_text]
                buf_block_ids = [piece_block_id]
                buf_pages = [piece.get("page_idx")]

        if buf_parts:
            flush()

    return chunks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=str(cfg.OUTPUT_ROOT))
    parser.add_argument("--min-chars", type=int, default=cfg.MIN_CHARS)
    parser.add_argument("--max-chars", type=int, default=cfg.MAX_CHARS)
    parser.add_argument("--hard-max-chars", type=int, default=cfg.HARD_MAX_CHARS)
    parser.add_argument("--force", action="store_true", help="忽略断点，强制重算")
    args = parser.parse_args()

    output_root = Path(args.output).expanduser().resolve()

    # ---- 断点：输入与分块参数一致、输出完整时直接跳过 ----
    ckpt_name = f"04_build_chunks__{args.min_chars}_{args.max_chars}_{args.hard_max_chars}"
    input_paths = [output_root / STRUCTURE]
    output_paths = [output_root / CHUNKS]
    fingerprint = compute_fingerprint(input_paths)
    if not args.force and is_up_to_date(
        output_root, ckpt_name, fingerprint=fingerprint, outputs=output_paths
    ):
        print("[SKIP] 04 输入未变化且输出完整，跳过（--force 可强制重算）")
        return

    structures = load_structures(read_json(output_root / STRUCTURE))

    all_chunks: List[Dict[str, Any]] = []
    for structure in structures:
        chunks = build_chunks(
            structure,
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            hard_max_chars=args.hard_max_chars,
        )
        all_chunks.extend(chunks)
        print(f"[OK] doc_id={structure['doc_id']} chunks={len(chunks)}")

    write_jsonl(output_root / CHUNKS, all_chunks)
    save_checkpoint(
        output_root,
        ckpt_name,
        fingerprint=fingerprint,
        outputs=output_paths,
        extra={"chunks": len(all_chunks)},
    )
    print(f"\n完成：chunks={len(all_chunks)}")


if __name__ == "__main__":
    main()
