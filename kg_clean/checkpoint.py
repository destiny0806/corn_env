# -*- coding: utf-8 -*-
"""轻量断点 / 输入指纹工具。

面向「可重复运行、但重跑代价不低」的确定性脚本（11/12/13/14 等）：

* 用 ``输入文件的大小 + mtime`` 生成指纹；输入变了指纹自动失效。
* checkpoint 里记录输出清单；任一输出缺失或为空都视为未完成。
* 因此 ``--resume``（默认）可以安全跳过，``--force`` 可强制重算。

只做「跳过已完成工作」，不改变任何计算与产物的内容。
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List


CHECKPOINT_DIR = "_checkpoints"


def compute_fingerprint(paths: Iterable[Path]) -> str:
    """基于文件大小与 mtime 生成输入指纹。"""
    parts: List[str] = []
    for path in paths:
        p = Path(path)
        if p.exists():
            st = p.stat()
            parts.append(f"{p.name}:{st.st_size}:{int(st.st_mtime)}")
        else:
            parts.append(f"{p.name}:missing")
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]


def checkpoint_path(output_root: Path, name: str) -> Path:
    return Path(output_root) / CHECKPOINT_DIR / f"{name}.json"


def load_checkpoint(output_root: Path, name: str) -> Dict[str, Any]:
    path = checkpoint_path(output_root, name)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_checkpoint(
    output_root: Path,
    name: str,
    *,
    fingerprint: str,
    outputs: Iterable[Path],
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    path = checkpoint_path(output_root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    record: Dict[str, Any] = {
        "name": name,
        "fingerprint": fingerprint,
        "outputs": [str(x) for x in outputs],
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if extra:
        record.update(extra)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return record


def is_up_to_date(
    output_root: Path,
    name: str,
    *,
    fingerprint: str,
    outputs: Iterable[Path],
) -> bool:
    """输入指纹一致、且所有输出文件存在非空时才认为可跳过。"""
    record = load_checkpoint(output_root, name)
    if not record:
        return False
    if record.get("fingerprint") != fingerprint:
        return False
    for out in outputs:
        p = Path(out)
        if not p.exists() or p.stat().st_size == 0:
            return False
    return True


class BatchCheckpoint:
    """按 ``(stage, batch_index)`` 记录已完成批次。

    用于 13 这类「分批写入外部存储」的脚本：中断后重跑时跳过已提交的批次。
    每次 mark_done 立即追加落盘（jsonl，一行一条），断电最多丢最后一批。
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._done: set = set()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    self._done.add((str(row.get("stage", "")), int(row.get("batch", 0))))
                except Exception:
                    continue

    def is_done(self, stage: str, batch_index: int) -> bool:
        return (str(stage), int(batch_index)) in self._done

    def mark_done(self, stage: str, batch_index: int) -> None:
        key = (str(stage), int(batch_index))
        if key in self._done:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"stage": stage, "batch": int(batch_index)}, ensure_ascii=False) + "\n")
        self._done.add(key)

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()
        self._done = set()

    def done_count(self) -> int:
        return len(self._done)


class UidCheckpoint:
    """按 uid 记录已完成对象（用于 14 这类非幂等追加写入）。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._done: set = set()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    self._done.add(line)

    def has(self, uid: str) -> bool:
        return str(uid) in self._done

    def add_many(self, uids: Iterable[str]) -> None:
        fresh = [str(u) for u in uids if str(u) and str(u) not in self._done]
        if not fresh:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            for uid in fresh:
                f.write(uid + "\n")
        self._done.update(fresh)

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()
        self._done = set()

    def done_count(self) -> int:
        return len(self._done)


class ResultCache:
    """按 key 记录「逐条处理」的结果，用于 LLM 抽取类脚本断点续跑（05/06 等）。

    与 :class:`UidCheckpoint` 的区别：这里保存整条结果，重跑时可直接复用，
    不必重新调用 LLM；``error`` 非空的记录视为未完成，会在下次运行时重跑。

    每次 :meth:`add` 立即追加落盘（jsonl，一行一条），中断最多丢最后一条。
    """

    def __init__(
        self,
        path: Path,
        *,
        key_field: str = "chunk_uid",
        ok_field: str = "error",
    ):
        self.path = Path(path)
        self.key_field = key_field
        self.ok_field = ok_field
        self._done: Dict[str, Dict[str, Any]] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if not isinstance(row, dict):
                    continue
                key = str(row.get(self.key_field) or "")
                if key and not row.get(self.ok_field):
                    self._done[key] = row

    def has(self, key: Any) -> bool:
        return str(key) in self._done

    def get(self, key: Any) -> Dict[str, Any] | None:
        return self._done.get(str(key))

    def add(self, result: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        key = str(result.get(self.key_field) or "")
        if key and not result.get(self.ok_field):
            self._done[key] = result

    def values(self) -> List[Dict[str, Any]]:
        return list(self._done.values())

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()
        self._done = {}

    def done_count(self) -> int:
        return len(self._done)
