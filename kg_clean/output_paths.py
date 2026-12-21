# -*- coding: utf-8 -*-
from __future__ import annotations

import shutil
from pathlib import Path

from kg_clean.io_utils import jsonl_exists, jsonl_shard_dir


# Canonical step outputs. Keep the step number in every important filename.
DOCUMENTS = "01_documents.json"
BLOCKS = "01_blocks.jsonl"
TITLE_LEVELS = "02_title_levels.jsonl"
STRUCTURE = "03_structure.json"
CHUNKS = "04_chunks.jsonl"
KEYPOINTS = "05_keypoints.jsonl"
EVIDENCE = "06_evidence.jsonl"
TRIPLE_MENTIONS = "07_triple_mentions.jsonl"
FACTS = "11_facts.jsonl"
TRIPLE_MENTIONS_NORMALIZED = "11_triple_mentions_normalized.jsonl"
VECTOR_ITEMS = "12_vector_items.jsonl"

NORMALIZATION_INPUT_DIR = "08_normalization_inputs"
HAC_RESULT_DIR = "09_hac_result"
NORMALIZATION_RESULT_DIR = "10_normalization_result"
COMPAT_DIR = "_compat"
DEBUG_DIR = "_debug"
LOG_DIR = "_logs"


def ensure_standard_dirs(output_root: Path) -> None:
    """Create standard non-step directories if missing."""
    for name in [NORMALIZATION_INPUT_DIR, HAC_RESULT_DIR, NORMALIZATION_RESULT_DIR, COMPAT_DIR, DEBUG_DIR, LOG_DIR]:
        (output_root / name).mkdir(parents=True, exist_ok=True)


def compat_path(output_root: Path, filename: str) -> Path:
    return output_root / COMPAT_DIR / filename


def copy_to_compat(source: Path, output_root: Path, compat_filename: str) -> None:
    """Copy a canonical artifact to _compat for older online/import scripts.

    JSONL artifacts may now be either a single file or a shard directory.  When
    the source is sharded, copy the shard directory under the compatible stem,
    e.g. _compat/all_evidence/part-1.jsonl.
    """
    target = compat_path(output_root, compat_filename)
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        shutil.copyfile(source, target)
        return

    source_shard_dir = jsonl_shard_dir(source)
    if source_shard_dir.is_dir():
        target_shard_dir = jsonl_shard_dir(target)
        if target.is_file():
            target.unlink()
        if target_shard_dir.exists():
            shutil.rmtree(target_shard_dir)
        shutil.copytree(source_shard_dir, target_shard_dir)


def first_existing(*paths: Path) -> Path:
    for path in paths:
        if path.exists() or (path.suffix == ".jsonl" and jsonl_exists(path)):
            return path
    return paths[0]
