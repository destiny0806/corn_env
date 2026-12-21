# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Any, Dict, Iterable


PAGE_FIELD_NAMES = (
    "pdf_page_start",
    "pdf_page_end",
    "pdf_pages",
    "pdf_page_exact",
    "page_status",
)


def page_fields(values: Iterable[Any]) -> Dict[str, Any]:
    pages = sorted({
        int(value)
        for value in values
        if value is not None and str(value).strip().isdigit() and int(value) > 0
    })
    return {
        "pdf_page_start": pages[0] if pages else None,
        "pdf_page_end": pages[-1] if pages else None,
        "pdf_pages": pages,
        "pdf_page_exact": len(pages) == 1,
        "page_status": "exact" if len(pages) == 1 else ("range" if pages else "unresolved"),
    }


def copy_page_fields(source: Dict[str, Any]) -> Dict[str, Any]:
    return {name: source.get(name) for name in PAGE_FIELD_NAMES}
