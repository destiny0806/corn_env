# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple


PART_FILE_RE = re.compile(r"^part-(\d+)\.jsonl$")
MANIFEST_FILENAME = "manifest.json"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(str(path))
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any, indent: int = 2) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)
    tmp.replace(path)


# ============================================================
# JSONL single-file / sharded-file helpers
# ============================================================

def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off", ""}


def jsonl_shard_dir(path: Path) -> Path:
    """Return the directory used for sharded JSONL output.

    Example:
        04_chunks.jsonl -> 04_chunks/
        chunks.jsonl    -> chunks/
    """
    if path.suffix == ".jsonl":
        return path.with_suffix("")
    return path.with_name(path.name + "_parts")


def jsonl_exists(path: Path) -> bool:
    """True if a JSONL artifact exists as either a file or a shard directory."""
    return path.is_file() or jsonl_shard_dir(path).is_dir()


def _part_sort_key(path: Path) -> int:
    match = PART_FILE_RE.match(path.name)
    if not match:
        return 10**18
    return int(match.group(1))


def list_jsonl_parts(path: Path) -> List[Path]:
    """List JSONL part files in numeric order.

    The preferred format is part-1.jsonl, part-2.jsonl, ... .  If manifest.json
    exists, use it first; otherwise scan the directory and sort by the numeric
    suffix so part-10.jsonl never comes before part-2.jsonl.
    """
    if path.is_file():
        return [path]

    shard_dir = path if path.is_dir() else jsonl_shard_dir(path)
    if not shard_dir.is_dir():
        return []

    manifest_path = shard_dir / MANIFEST_FILENAME
    if manifest_path.is_file():
        try:
            manifest = read_json(manifest_path, default={}) or {}
            part_files = manifest.get("part_files") or []
            parts = [shard_dir / name for name in part_files if isinstance(name, str)]
            existing = [p for p in parts if p.is_file() and PART_FILE_RE.match(p.name)]
            if existing:
                return sorted(existing, key=_part_sort_key)
        except Exception:
            # Fall back to directory scan below.
            pass

    return sorted(
        [p for p in shard_dir.iterdir() if p.is_file() and PART_FILE_RE.match(p.name)],
        key=_part_sort_key,
    )


def iter_jsonl(path: Path, *, limit: Optional[int] = None, required: bool = False) -> Iterator[Dict[str, Any]]:
    """Iterate JSONL rows from either a single file or a sharded directory."""
    parts = list_jsonl_parts(path)
    if not parts:
        if required:
            raise FileNotFoundError(f"JSONL artifact not found: {path} or {jsonl_shard_dir(path)}")
        return

    yielded = 0
    for part in parts:
        with part.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"JSONL parse failed: {part}:{line_no}: {exc}") from exc
                if isinstance(item, dict):
                    yield item
                    yielded += 1
                    if limit is not None and yielded >= limit:
                        return


def read_jsonl(path: Path, limit: Optional[int] = None, required: bool = False) -> List[Dict[str, Any]]:
    return list(iter_jsonl(path, limit=limit, required=required))


def _open_part(tmp_dir: Path, part_no: int):
    part_path = tmp_dir / f"part-{part_no}.jsonl"
    return part_path, part_path.open("w", encoding="utf-8")


def write_jsonl(
    path: Path,
    rows: Iterable[Dict[str, Any]],
    *,
    max_records_per_part: Optional[int] = None,
    max_bytes_per_part: Optional[int] = None,
    force_sharding: Optional[bool] = None,
) -> None:
    """Write JSONL with automatic sharding for large artifacts.

    Backward compatible behavior:
    - small output is written as the original single file, e.g. 04_chunks.jsonl;
    - large output is written to a shard directory, e.g. 04_chunks/part-1.jsonl;
    - readers automatically support both forms.

    Controls:
    - KG_JSONL_MAX_RECORDS_PER_PART, default 100000
    - KG_JSONL_MAX_BYTES_PER_PART, default 209715200 (200 MiB)
    - KG_JSONL_FORCE_SHARDING=1 to always write a shard directory, even for one part
    """
    ensure_dir(path.parent)
    max_records = max_records_per_part or _env_int("KG_JSONL_MAX_RECORDS_PER_PART", 100000)
    max_bytes = max_bytes_per_part or _env_int("KG_JSONL_MAX_BYTES_PER_PART", 200 * 1024 * 1024)
    force = _env_bool("KG_JSONL_FORCE_SHARDING", False) if force_sharding is None else force_sharding

    if max_records <= 0:
        max_records = 100000
    if max_bytes <= 0:
        max_bytes = 200 * 1024 * 1024

    shard_dir = jsonl_shard_dir(path)
    tmp_dir = path.parent / f".{path.name}.shards.tmp"
    tmp_file = path.with_suffix(path.suffix + ".tmp")

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    part_no = 1
    part_records = 0
    part_bytes = 0
    total_records = 0
    total_bytes = 0
    part_files: List[str] = []
    current_part_path, f = _open_part(tmp_dir, part_no)
    part_files.append(current_part_path.name)

    try:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            line_bytes = len(line.encode("utf-8"))

            if part_records > 0 and (
                part_records >= max_records or part_bytes + line_bytes > max_bytes
            ):
                f.close()
                part_no += 1
                part_records = 0
                part_bytes = 0
                current_part_path, f = _open_part(tmp_dir, part_no)
                part_files.append(current_part_path.name)

            f.write(line)
            part_records += 1
            part_bytes += line_bytes
            total_records += 1
            total_bytes += line_bytes
    finally:
        f.close()

    if total_records == 0:
        # Preserve old semantics: an empty JSONL output is still a real empty file.
        if tmp_file.exists():
            tmp_file.unlink()
        tmp_file.write_text("", encoding="utf-8")
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        if shard_dir.exists():
            shutil.rmtree(shard_dir)
        tmp_file.replace(path)
        shutil.rmtree(tmp_dir)
        return

    actual_part_files = [name for name in part_files if (tmp_dir / name).is_file() and (tmp_dir / name).stat().st_size > 0]
    use_shards = force or len(actual_part_files) > 1

    if not use_shards:
        # Keep the historical single-file layout for small outputs.
        part_path = tmp_dir / actual_part_files[0]
        if tmp_file.exists():
            tmp_file.unlink()
        part_path.replace(tmp_file)
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        if shard_dir.exists():
            shutil.rmtree(shard_dir)
        tmp_file.replace(path)
        shutil.rmtree(tmp_dir)
        return

    manifest = {
        "schema_version": "1.0",
        "artifact_name": path.stem,
        "original_path": path.name,
        "format": "jsonl_sharded",
        "part_pattern": "part-{n}.jsonl",
        "part_start_index": 1,
        "part_count": len(actual_part_files),
        "part_files": actual_part_files,
        "total_records": total_records,
        "total_bytes": total_bytes,
        "max_records_per_part": max_records,
        "max_bytes_per_part": max_bytes,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(tmp_dir / MANIFEST_FILENAME, manifest)

    if path.exists():
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    tmp_dir.replace(shard_dir)


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    """Append one row to a single JSONL file.

    For large pipeline artifacts prefer write_jsonl(), which can shard safely and
    writes manifest metadata. append_jsonl() intentionally keeps historical
    single-file append behavior.
    """
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def read_text(path: Path, default: str = "") -> str:
    if not path.exists():
        return default
    return path.read_text(encoding="utf-8")


def normalize_space(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def compact_text(value: Any) -> str:
    return re.sub(r"\s+", " ", normalize_space(value)).strip()


def safe_filename(value: Any, default: str = "unknown") -> str:
    text = compact_text(value) or default
    text = re.sub(r'[\\/:*?"<>|]+', "_", text)
    text = re.sub(r"\s+", "_", text)
    return text.strip("_") or default


def unique_strings(values: Iterable[Any]) -> List[str]:
    out: List[str] = []
    seen = set()
    for value in values:
        text = compact_text(value)
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def unique_dicts_by_json(items: Iterable[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        key = json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out
