#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Freeze an existing normalization lexicon and process only new literature.

This step is intentionally conservative.  It never replaces an existing
canonical term.  New terms are linked only when their normalized spelling is
already present as an old alias/canonical and their numeric signatures agree;
otherwise they remain separate and are recorded in ``normalization_delta``.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kg_clean import config as cfg
from kg_clean.id_utils import normalize_lookup
from kg_clean.io_utils import compact_text, read_json, read_jsonl, write_json, write_jsonl
from kg_clean.output_paths import (
    DOCUMENTS,
    NORMALIZATION_RESULT_DIR,
    TRIPLE_MENTIONS,
)


CATEGORIES = ("entities", "relations", "locations", "times", "crops", "diseases")
MAP_FILES = {name: f"10_{name}_replace_map.json" for name in CATEGORIES}
NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:\s*[%％℃]|\s*(?:mg|kg|g|ml|l|hm2|hm²|m2|m²|d|天|小时|h)\b)?", re.IGNORECASE)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _numbers(value: Any) -> Tuple[str, ...]:
    return tuple(item.replace(" ", "").casefold() for item in NUMBER_RE.findall(str(value or "")))


def _load_replace_map(base_dataset: Path, category: str) -> Dict[str, str]:
    path = base_dataset / NORMALIZATION_RESULT_DIR / MAP_FILES[category]
    if not path.is_file():
        return {}
    payload = read_json(path, default={}) or {}
    mapping = payload.get("global_replace_map", payload.get("replace_map", payload))
    if not isinstance(mapping, dict):
        return {}
    return {
        compact_text(key): compact_text(value)
        for key, value in mapping.items()
        if compact_text(key) and compact_text(value)
    }


def _doc_ids(path: Path) -> Set[int]:
    rows = read_json(path, default=[])
    if not isinstance(rows, list):
        return set()
    result: Set[int] = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("doc_id") is None:
            continue
        try:
            result.add(int(row["doc_id"]))
        except (TypeError, ValueError):
            continue
    return result


def _new_terms(release_dataset: Path, base_dataset: Path) -> Dict[str, Set[str]]:
    release_docs = _doc_ids(release_dataset / DOCUMENTS)
    base_docs = _doc_ids(base_dataset / DOCUMENTS)
    new_docs = release_docs - base_docs
    terms: Dict[str, Set[str]] = {name: set() for name in CATEGORIES}
    if not new_docs:
        return terms
    for row in read_jsonl(release_dataset / TRIPLE_MENTIONS):
        if not isinstance(row, dict):
            continue
        try:
            doc_id = int(row.get("doc_id"))
        except (TypeError, ValueError):
            continue
        if doc_id not in new_docs:
            continue
        for field in ("s", "o"):
            value = compact_text(row.get(field))
            if value:
                terms["entities"].add(value)
        relation = compact_text(row.get("p"))
        if relation:
            terms["relations"].add(relation)
        qualifiers = row.get("qualifiers") if isinstance(row.get("qualifiers"), dict) else {}
        for field in ("location", "time", "crop", "disease"):
            value = compact_text(qualifiers.get(field))
            if value:
                terms[f"{field}s"].add(value)
    return terms


def _old_alias_index(base_maps: Dict[str, Dict[str, str]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    result: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for category, mapping in base_maps.items():
        index: Dict[str, Dict[str, Any]] = {}
        ambiguous: Set[str] = set()
        for key, canonical in mapping.items():
            for alias in {key, canonical}:
                normalized = normalize_lookup(alias)
                if not normalized:
                    continue
                previous = index.get(normalized)
                if previous and previous["canonical"] != canonical:
                    ambiguous.add(normalized)
                    continue
                index[normalized] = {
                    "canonical": canonical,
                    "numeric": _numbers(alias),
                }
        for normalized in ambiguous:
            index.pop(normalized, None)
        result[category] = index
    return result


def _write_map(path: Path, category: str, mapping: Dict[str, str], *, base_path: Path, added: int) -> None:
    payload = read_json(base_path, default={}) if base_path.is_file() else {}
    if not isinstance(payload, dict):
        payload = {}
    payload.update(
        {
            "name": category,
            "global_replace_map": dict(sorted(mapping.items())),
            "num_replacements": len(mapping),
            "incremental": True,
            "incremental_added": added,
        }
    )
    write_json(path, payload)


def main() -> int:
    parser = argparse.ArgumentParser(description="增量归一化：冻结旧 canonical，只处理新文献词项")
    parser.add_argument("--output", default=str(cfg.OUTPUT_ROOT), help="新 release 数据集目录")
    parser.add_argument("--base-output", required=True, help="当前活动数据集目录")
    args = parser.parse_args()

    output = Path(args.output).expanduser().resolve()
    base = Path(args.base_output).expanduser().resolve()
    if not (base / TRIPLE_MENTIONS).is_file():
        raise SystemExit(f"基线缺少 {TRIPLE_MENTIONS}: {base}")
    if not (output / TRIPLE_MENTIONS).is_file():
        raise SystemExit(f"新版本缺少 {TRIPLE_MENTIONS}: {output}")

    base_maps = {category: _load_replace_map(base, category) for category in CATEGORIES}
    alias_index = _old_alias_index(base_maps)
    new_terms = _new_terms(output, base)
    merged_maps = {category: dict(base_maps[category]) for category in CATEGORIES}
    delta: List[Dict[str, Any]] = []
    review: List[Dict[str, Any]] = []
    lexicon: Dict[str, Any] = {
        "schema_version": 1,
        "strategy": "freeze_old_canonical_then_add_new_terms",
        "base_dataset": str(base),
        "generated_at": _now(),
        "categories": {},
    }

    for category in CATEGORIES:
        category_decisions: Dict[str, Any] = {}
        added = 0
        for term in sorted(new_terms[category]):
            normalized = normalize_lookup(term)
            if not normalized:
                continue
            old = alias_index.get(category, {}).get(normalized)
            if old is None:
                action = "new_canonical"
                canonical = term
                reason = "旧词表没有同一规范化词项；保留为新 canonical"
            elif _numbers(term) != old.get("numeric"):
                action = "needs_review"
                canonical = old["canonical"]
                reason = "规范化词项相同但数值/单位签名不同，禁止自动合并"
                review.append(
                    {
                        "category": category,
                        "term": term,
                        "normalized_term": normalized,
                        "canonical": canonical,
                        "reason": reason,
                    }
                )
            else:
                action = "map_to_existing"
                canonical = old["canonical"]
                reason = "命中旧 canonical 或旧别名，且数值签名一致"
                if normalized not in merged_maps[category] and term != canonical:
                    merged_maps[category][normalized] = canonical
                    added += 1
            delta.append(
                {
                    "category": category,
                    "term": term,
                    "normalized_term": normalized,
                    "action": action,
                    "canonical": canonical,
                    "reason": reason,
                    "numeric_signature": list(_numbers(term)),
                }
            )
            category_decisions[term] = {
                "normalized_term": normalized,
                "action": action,
                "canonical": canonical,
                "reason": reason,
            }
        lexicon["categories"][category] = category_decisions
        base_path = base / NORMALIZATION_RESULT_DIR / MAP_FILES[category]
        _write_map(
            output / NORMALIZATION_RESULT_DIR / MAP_FILES[category],
            category,
            merged_maps[category],
            base_path=base_path,
            added=added,
        )

    result_dir = output / NORMALIZATION_RESULT_DIR
    result_dir.mkdir(parents=True, exist_ok=True)
    write_json(result_dir / "10_normalization_lexicon.json", lexicon)
    write_jsonl(result_dir / "10_normalization_delta.jsonl", delta)
    write_jsonl(result_dir / "10_normalization_review.jsonl", review)
    write_json(
        result_dir / "10_llm_normalize_summary.json",
        {
            "mode": "incremental",
            "base_dataset": str(base),
            "generated_at": _now(),
            "new_document_ids": sorted(_doc_ids(output / DOCUMENTS) - _doc_ids(base / DOCUMENTS)),
            "terms": len(delta),
            "map_to_existing": sum(1 for row in delta if row["action"] == "map_to_existing"),
            "new_canonical": sum(1 for row in delta if row["action"] == "new_canonical"),
            "needs_review": len(review),
        },
    )
    print(
        json.dumps(
            {
                "ok": True,
                "terms": len(delta),
                "map_to_existing": sum(1 for row in delta if row["action"] == "map_to_existing"),
                "new_canonical": sum(1 for row in delta if row["action"] == "new_canonical"),
                "needs_review": len(review),
                "result_dir": str(result_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
