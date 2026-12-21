# -*- coding: utf-8 -*-
"""图连通性证据补全（融合出口后处理）。

动机
----
多跳问答的答案需要「凑齐」多条证据。融合阶段只按单条候选的相关性打分，
被 K/P 视图召回到的「下一跳证据」常常排在 20 名开外（2wiki 上缺失 gold 的
融合排名中位数为 39）。本模块给候选补一个来自知识图谱的信号：
与已选高分证据共享实体（共享实体越稀有越有价值）的候选，排序上调。

边界
----
* 只重排顺序，不丢弃、不新增候选；
* 头部 ``protect`` 条保持原序，保护 Hit@1；
* 开关默认关闭，关闭时行为与改造前逐位一致。

索引
----
索引由 ``scripts/agentic_retrieval/12_build_graph_coverage_index.py`` 从
``11_facts.jsonl`` 预建，结构为::

    {"meta": {...}, "entities": [str], "idf": [float], "chunks": {chunk_uid: [int]}}

用整型实体 id 代替重复字符串，避免索引文件膨胀。
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

# 与槽位匹配保持一致的归一化（小写、去标点、压空格）。
_NORM_RE = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")

# 参与连通性计算的种子证据条数（离线标定值，不随 protect 变化）。
SEED_COUNT = 3


def normalize_entity(value: Any) -> str:
    """实体归一化：小写、非字母数字/汉字替换为空格、压缩空白。"""
    text = str(value or "").lower()
    text = _NORM_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


class GraphCoverageIndex:
    """chunk -> 实体 id 列表 + 实体 idf 权重。"""

    __slots__ = ("entities", "idf", "chunks", "path")

    def __init__(self, entities: List[str], idf: List[float], chunks: Dict[str, List[int]], path: str) -> None:
        self.entities = entities
        self.idf = idf
        self.chunks = chunks
        self.path = path

    @classmethod
    def load(cls, path: str | Path) -> "GraphCoverageIndex":
        resolved = str(Path(path).expanduser().resolve())
        payload = json.loads(Path(resolved).read_text(encoding="utf-8"))
        return cls(
            entities=list(payload.get("entities") or []),
            idf=[float(x) for x in (payload.get("idf") or [])],
            chunks={str(k): list(v) for k, v in (payload.get("chunks") or {}).items()},
            path=resolved,
        )

    def entity_ids(self, chunk_uid: Any) -> Sequence[int]:
        return self.chunks.get(str(chunk_uid or "").strip(), ())

    def connectivity(self, chunk_uid: Any, seed_ids: Set[int]) -> float:
        """候选与种子实体集的 idf 加权共享分。"""
        ids = self.chunks.get(str(chunk_uid or "").strip())
        if not ids or not seed_ids:
            return 0.0
        idf = self.idf
        return sum(idf[i] for i in ids if i in seed_ids)


_INDEX_CACHE: Dict[str, GraphCoverageIndex] = {}


def load_index(path: str | Path) -> GraphCoverageIndex:
    resolved = str(Path(path).expanduser().resolve())
    cached = _INDEX_CACHE.get(resolved)
    if cached is None:
        cached = GraphCoverageIndex.load(resolved)
        _INDEX_CACHE[resolved] = cached
    return cached


def coverage_enabled() -> bool:
    return os.getenv("KG_GRAPH_COVERAGE", "0").strip() == "1"


def coverage_index_path() -> str:
    return os.getenv("KG_GRAPH_INDEX", "").strip()


def coverage_lambda() -> float:
    raw = os.getenv("KG_GRAPH_COVERAGE_LAMBDA", "0.05").strip()
    try:
        return float(raw)
    except ValueError:
        return 0.05


def coverage_min_subquestions() -> int:
    """激活门控：计划中的子问题数不少于该值时才做图连通补全。

    多证据问题（比较/桥接/多跳）才需要「凑齐」证据集合；单跳事实题启用后
    只会把排在后面的 gold 挤出 top-k，得不偿失。默认 2，设为 0 表示始终启用
    （消融用）。
    """
    raw = os.getenv("KG_GRAPH_COVERAGE_MIN_SUBQ", "2").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 2


def coverage_protect() -> int:
    raw = os.getenv("KG_GRAPH_COVERAGE_PROTECT", "5").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 5


def build_index(facts_path: str | Path, *, min_entity_len: int = 2) -> Dict[str, Any]:
    """从 facts.jsonl 构建索引负载（供构建脚本调用）。"""
    entity_to_id: Dict[str, int] = {}
    chunks: Dict[str, Set[int]] = {}
    entity_chunks: Dict[int, Set[str]] = {}

    with Path(facts_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            chunk_uids = [str(x) for x in (row.get("source_chunk_uids") or []) if str(x).strip()]
            if not chunk_uids:
                continue
            names = {normalize_entity(row.get("s")), normalize_entity(row.get("o"))}
            names = {name for name in names if name and len(name) >= min_entity_len}
            if not names:
                continue
            for name in names:
                entity_id = entity_to_id.get(name)
                if entity_id is None:
                    entity_id = len(entity_to_id)
                    entity_to_id[name] = entity_id
                    entity_chunks[entity_id] = set()
                for chunk_uid in chunk_uids:
                    chunks.setdefault(chunk_uid, set()).add(entity_id)
                    entity_chunks[entity_id].add(chunk_uid)

    entities: List[str] = [""] * len(entity_to_id)
    for name, entity_id in entity_to_id.items():
        entities[entity_id] = name
    idf = [
        1.0 / math.log(2.0 + len(entity_chunks.get(entity_id, ())))
        for entity_id in range(len(entities))
    ]
    return {
        "meta": {
            "facts_path": str(Path(facts_path).expanduser().resolve()),
            "num_entities": len(entities),
            "num_chunks": len(chunks),
            "seed_count": SEED_COUNT,
        },
        "entities": entities,
        "idf": [round(value, 8) for value in idf],
        "chunks": {chunk_uid: sorted(ids) for chunk_uid, ids in chunks.items()},
    }


def reorder_for_graph_coverage(
    rows: Sequence[Dict[str, Any]],
    *,
    top_k: int,
    index: Optional[GraphCoverageIndex],
    lam: float,
    protect: int,
    seed_count: int = SEED_COUNT,
) -> List[Dict[str, Any]]:
    """头部保序 + 其余按 ``final_score + λ · 连通分`` 重排。

    ``rows`` 必须是已经按分数降序、且已折叠到 chunk 粒度的列表。返回同一批
    候选的新顺序（长度与输入 ``top_k`` 截断后一致），不新增也不删除候选。
    """
    pool = list(rows[: max(0, int(top_k))])
    if index is None or lam <= 0 or len(pool) <= protect + 1:
        return pool

    seeds: Set[int] = set()
    for row in pool[: max(1, int(seed_count))]:
        seeds.update(index.entity_ids(row.get("chunk_uid")))
    if not seeds:
        return pool

    head = pool[:protect]
    rest = pool[protect:]
    decorated = []
    for position, row in enumerate(rest):
        try:
            base = float(row.get("final_score", 0.0) or 0.0)
        except (TypeError, ValueError):
            base = 0.0
        bonus = lam * index.connectivity(row.get("chunk_uid"), seeds)
        row["graph_coverage_bonus"] = round(bonus, 8)
        decorated.append((-(base + bonus), position, row))
    decorated.sort(key=lambda item: (item[0], item[1]))
    return head + [item[2] for item in decorated]
