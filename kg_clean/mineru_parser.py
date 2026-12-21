# -*- coding: utf-8 -*-
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

from .io_utils import compact_text, read_json


def find_layout_files(root: Path, layout_filename: str = "layout.json") -> List[Path]:
    if root.is_file() and root.name == layout_filename:
        return [root]
    return sorted(p for p in root.rglob(layout_filename) if p.is_file())


def block_raw_text(block: Dict[str, Any]) -> str:
    parts: List[str] = []

    if isinstance(block.get("lines"), list):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                content = span.get("content", "")
                if content:
                    parts.append(str(content))
        return "".join(parts).strip()

    if isinstance(block.get("content"), str):
        return block["content"].strip()

    if isinstance(block.get("text"), str):
        return block["text"].strip()

    return ""


def clean_text(text: str) -> str:
    text = str(text or "")
    text = text.replace("&nbsp;", " ").replace("\xa0", " ").replace("\u3000", " ")
    text = text.replace("∼", "～").replace("~", "～")
    text = re.sub(r"(\d+(?:\.\d+)?)\s*[∘°]\s*C", r"\1℃", text)
    text = re.sub(r"(?<=\d)\s+%", "%", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_blocks(layout_path: Path, doc_id: int) -> List[Dict[str, Any]]:
    layout = read_json(layout_path)
    blocks: List[Dict[str, Any]] = []
    block_id = 0

    for page_idx, page in enumerate(layout.get("pdf_info", []) or []):
        for local_i, block in enumerate(page.get("para_blocks", []) or []):
            mineru_type = str(block.get("type", "unknown") or "unknown")
            index = block.get("index", local_i)
            bbox = block.get("bbox")

            if mineru_type == "list" and isinstance(block.get("blocks"), list):
                for sub_i, sub in enumerate(block.get("blocks", []) or []):
                    raw = block_raw_text(sub)
                    text = clean_text(raw)
                    if not text:
                        continue
                    block_id += 1
                    blocks.append({
                        "doc_id": doc_id,
                        "block_id": block_id,
                        "page_idx": page_idx + 1,
                        "order": index,
                        "sub_order": sub_i,
                        "mineru_type": "list_item",
                        "is_title": False,
                        "text": text,
                        "raw_text": raw,
                        "bbox": sub.get("bbox", bbox),
                    })
                continue

            raw = block_raw_text(block)
            text = clean_text(raw)
            if not text:
                continue

            block_id += 1
            blocks.append({
                "doc_id": doc_id,
                "block_id": block_id,
                "page_idx": page_idx + 1,
                "order": index,
                "sub_order": 0,
                "mineru_type": mineru_type,
                "is_title": mineru_type == "title",
                "text": text,
                "raw_text": raw,
                "bbox": bbox,
            })

    blocks.sort(key=lambda x: (x["page_idx"], x["order"], x["sub_order"], x["block_id"]))
    return blocks


def infer_doc_title(blocks: List[Dict[str, Any]], fallback: str) -> str:
    for block in blocks:
        if block.get("is_title") and compact_text(block.get("text")):
            return compact_text(block["text"])
    return compact_text(fallback)
