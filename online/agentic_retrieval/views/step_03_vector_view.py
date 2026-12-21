from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from kg_clean import config as cfg
from kg_clean.embedding import BGEEncoder

from ..candidate_merging import deduplicate_candidates_by_text
from ..domain_profiles import profile_for_plan
from ..log_utils import log, log_section, preview
from ..step_00_schemas import VIEW_VECTOR, compact_text, make_candidate, safe_json_loads, unique_keep_order
from .slot_matching import (
    EvidenceSlotEnricher,
    apply_condition_aware_rerank,
    build_query_variants,
    rerank_vector_candidates,
)

# 细排前的候选池大小 = max(KG_VECTOR_POOL_MIN, top_k * KG_VECTOR_POOL_MULT)。
# 池越大召回越全、细排越慢；注意 dense_score 用的是池内 min-max 归一化，
# 改变池规模会同时改变候选的相对分数口径，调参时需一并复核 dense/slot 权重。
VECTOR_POOL_MIN = int(os.environ.get("KG_VECTOR_POOL_MIN", "100"))
VECTOR_POOL_MULT = float(os.environ.get("KG_VECTOR_POOL_MULT", "12"))
# 显式预排序候选预算。设置后优先于 POOL_MIN/POOL_MULT，
# 用于把“进入排序的候选数”和“最终返回条数”解耦。
VECTOR_POOL_K = int(os.environ.get("KG_VECTOR_POOL_K", "0"))


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _parse_vector_routes(raw: str) -> set[str]:
    value = (raw or "direct,section").strip().lower()
    if value == "all":
        return {"direct", "keypoint", "section"}
    routes = {part.strip() for part in value.split(",") if part.strip()}
    unknown = routes - {"direct", "keypoint", "section"}
    if unknown:
        raise ValueError(f"未知 KG_VECTOR_ROUTES: {sorted(unknown)}")
    if not routes:
        raise ValueError("KG_VECTOR_ROUTES 不能为空")
    return routes


class VectorViewRetriever:
    """Route-configurable hierarchical evidence retrieval.

    R13 enables the following two routes:
    1. direct evidence
    2. chunk -> title_path section -> keypoint/evidence

    An optional keypoint route remains available for historical ablations.

    All outputs are normalized to evidence_uid candidates.
    """

    source_view = VIEW_VECTOR

    def __init__(
        self,
        *,
        milvus_uri: str = "",
        collection_name: str = "",
        model_path: str = "",
        metric_type: str = "COSINE",
        evidence_top_k: int = 60,
        keypoint_top_k: int = 40,
        chunk_top_k: int = 20,
        keypoint_pool_k: int = 120,
        keypoints_per_chunk: int = 5,
        evidence_per_keypoint: int = 2,
        section_keypoint_top_k: int = 8,
        section_evidence_top_k: int = 12,
        enable_keypoint_child_rerank: bool = True,
        enable_title_path_route: bool = True,
        section_route_mode: str = "",
        section_top_n: int = 0,
        section_weight: float = -1.0,
        section_anchor_k: int = 0,
        consensus_step: float = 0.05,
        consensus_cap: float = 0.15,
        verbose: bool = True,
        single_scan: Optional[bool] = None,
        single_scan_top_k: Optional[int] = None,
        query_variants: str = "",
        condition_mode: str = "",
        condition_lambda: float = -1.0,
        condition_min_coverage: float = -1.0,
    ):
        # Keep defaults aligned with scripts/14_import_vector_items_to_milvus.py.
        # Prefer KG_* env vars used by the offline import step, while still
        # accepting the older MILVUS_* names for compatibility.
        self.milvus_uri = milvus_uri or os.getenv("KG_MILVUS_URI") or os.getenv("MILVUS_URI") or cfg.MILVUS_URI
        self.collection_name = (
            collection_name
            or os.getenv("KG_MILVUS_COLLECTION")
            or os.getenv("MILVUS_COLLECTION_NAME")
            or cfg.MILVUS_COLLECTION_NAME
        )
        self.metric_type = metric_type
        self.evidence_top_k = evidence_top_k
        self.keypoint_top_k = keypoint_top_k
        self.chunk_top_k = chunk_top_k
        self.keypoint_pool_k = keypoint_pool_k
        self.keypoints_per_chunk = keypoints_per_chunk
        self.evidence_per_keypoint = max(1, int(evidence_per_keypoint))
        self.section_keypoint_top_k = max(1, int(section_keypoint_top_k))
        self.section_evidence_top_k = max(1, int(section_evidence_top_k))
        self.enable_keypoint_child_rerank = bool(enable_keypoint_child_rerank)
        self.enable_title_path_route = bool(enable_title_path_route)

        # ------------------------------------------------------------
        # 段落路由（Route 3）模式开关。阶段1：把"段落边界"由字符精确匹配
        # 换成"问句向量 × 段落向量"余弦相似度，anchor 仍决定文档范围。
        #
        #   KG_VECTOR_SECTION_ROUTE=exact   默认，保持原行为（title_path 字典精确匹配）
        #   KG_VECTOR_SECTION_ROUTE=vector  文档内全段落按相似度取 top-N
        #   KG_VECTOR_SECTION_ROUTE=off     关闭 Route 3（等价 enable_title_path_route=False）
        #
        # 其余可调项：KG_VECTOR_SECTION_TOP_N / _WEIGHT / _ANCHORS /
        #            _MAX_CHARS / _CACHE_DIR
        # ------------------------------------------------------------
        raw_mode = (section_route_mode or os.getenv("KG_VECTOR_SECTION_ROUTE", "exact")).strip().lower() or "exact"
        self.section_route_mode = raw_mode if raw_mode in {"exact", "vector", "off"} else "exact"
        if self.section_route_mode == "off":
            self.enable_title_path_route = False
        self.section_top_n = max(1, int(section_top_n or os.getenv("KG_VECTOR_SECTION_TOP_N", "3")))
        raw_weight = float(section_weight)
        if raw_weight < 0:
            raw_weight = float(os.getenv("KG_VECTOR_SECTION_WEIGHT", "0.35"))
        self.section_weight = float(min(1.0, max(0.0, raw_weight)))
        self.section_anchor_k = max(1, int(section_anchor_k or os.getenv("KG_VECTOR_SECTION_ANCHORS", "8")))
        self.section_max_chars = max(64, int(os.getenv("KG_VECTOR_SECTION_MAX_CHARS", "1200")))
        self.section_cache_dir = os.getenv("KG_VECTOR_SECTION_CACHE_DIR", "").strip() or str(Path.cwd() / "cache")

        self.consensus_step = consensus_step
        self.consensus_cap = consensus_cap
        self.enabled_routes = _parse_vector_routes(os.environ.get("KG_VECTOR_ROUTES", ""))
        self.enable_consensus = _env_flag("KG_VECTOR_CONSENSUS", False)
        self.enable_slot_rerank = _env_flag("KG_VECTOR_SLOT_RERANK", False)

        # R13 冻结后的条件感知后处理。旧 slot rerank 会重写所有候选的 dense
        # 分数，已在 R13 上验证为显著负收益；这里保留它仅用于历史消融。
        #
        #   off      关闭条件后处理（R13 正式默认）
        #   filter   仅删除与 location/time 等硬条件冲突的候选
        #   soft     score = base_score + lambda * condition_compatibility
        #   rerank   先 filter，再 soft（完整条件感知重排）
        raw_condition_mode = (
            condition_mode
            or os.getenv("KG_VECTOR_CONDITION_MODE", "off")
        ).strip().lower() or "off"
        condition_aliases = {"none": "off", "on": "rerank", "filter_soft": "rerank", "hybrid": "rerank"}
        raw_condition_mode = condition_aliases.get(raw_condition_mode, raw_condition_mode)
        if raw_condition_mode not in {"off", "filter", "soft", "rerank"}:
            raise ValueError(f"未知 KG_VECTOR_CONDITION_MODE: {raw_condition_mode}")
        self.condition_mode = raw_condition_mode
        self.condition_lambda = max(
            0.0,
            float(
                condition_lambda
                if condition_lambda >= 0.0
                else os.getenv("KG_VECTOR_CONDITION_LAMBDA", "0.02")
            ),
        )
        self.condition_min_coverage = min(
            1.0,
            max(
                0.0,
                float(
                    condition_min_coverage
                    if condition_min_coverage >= 0.0
                    else os.getenv("KG_VECTOR_CONDITION_MIN_COVERAGE", "0.0")
                ),
            ),
        )
        self.verbose = verbose

        # ------------------------------------------------------------
        # 召回步数开关（默认全部关闭，行为与原版完全一致）
        #
        # 原版每个 query 变体都会分别打 3 次 Milvus（evidence/keypoint/chunk），
        # 3 个变体 => 9 次 ANN 搜索。以下两个开关可以把它降到 3 次甚至 1 次：
        #
        #   KG_VECTOR_SINGLE_SCAN=1     三类 item 由一次无过滤 ANN 搜索取回，
        #                               本地按 item_type 分桶（9 -> 3）
        #   KG_VECTOR_VARIANTS=full     只用 full 变体，丢弃 entity/metric
        #                               （3 -> 1，配合上面即 9 -> 1）
        #   2026-10-04 A/B：full-only 显著优于 all（V 层 nDCG@10 +0.0836，
        #   p≈1e-6；VER 层 +0.0224，t 检验 p=0.041），故默认值由 all 改为 full。
        #   可用 KG_VECTOR_VARIANTS=all 或逗号子集（如 full,metric）回退/消融。
        #
        # 单次扫描的 limit 必须覆盖三类 item 的需求，但被检索集合里 chunk 只占
        # 约 11%（当前 3467 条：evidence 1840 / keypoint 1234 / chunk 393）。
        # limit=200 时期望只拿到约 22 个 chunk，而 chunk_top_k=20，余量几乎为零；
        # 默认取 600 让 chunk 桶期望约 66 条，避免分桶时 anchor 不足。
        # ------------------------------------------------------------
        env_single_scan = os.getenv("KG_VECTOR_SINGLE_SCAN", "").strip().lower()
        if single_scan is None:
            self.single_scan = env_single_scan in {"1", "true", "yes", "on"}
        else:
            self.single_scan = bool(single_scan)
        self.single_scan_top_k = int(
            single_scan_top_k
            if single_scan_top_k is not None
            else os.getenv("KG_VECTOR_SINGLE_SCAN_TOP_K", "600")
        )
        self.query_variants = (
            query_variants or os.getenv("KG_VECTOR_VARIANTS", "full")
        ).strip().lower() or "full"
        self.encoder = BGEEncoder(model_path=model_path, max_length=cfg.EMBED_MAX_LENGTH, pooling=cfg.EMBED_POOLING, verbose=verbose)
        self.slot_enricher = EvidenceSlotEnricher(verbose=verbose)
        log(
            self.verbose, "INIT", "STEP-03 VECTOR", "VectorViewRetriever 初始化",
            milvus_uri=self.milvus_uri, collection_name=self.collection_name,
            metric_type=self.metric_type, evidence_top_k=evidence_top_k,
            keypoint_top_k=keypoint_top_k, chunk_top_k=chunk_top_k,
            keypoint_pool_k=keypoint_pool_k, keypoints_per_chunk=keypoints_per_chunk,
            evidence_per_keypoint=self.evidence_per_keypoint,
            section_keypoint_top_k=self.section_keypoint_top_k,
            section_evidence_top_k=self.section_evidence_top_k,
            enable_keypoint_child_rerank=self.enable_keypoint_child_rerank,
            enable_title_path_route=self.enable_title_path_route,
            section_route_mode=self.section_route_mode,
            section_top_n=self.section_top_n,
            section_weight=self.section_weight,
            section_anchor_k=self.section_anchor_k,
            vector_routes=sorted(self.enabled_routes),
            consensus=self.enable_consensus,
            slot_rerank=self.enable_slot_rerank,
            single_scan=self.single_scan,
            single_scan_top_k=self.single_scan_top_k,
            query_variants=self.query_variants,
            embed_pooling=cfg.EMBED_POOLING, embed_max_length=cfg.EMBED_MAX_LENGTH,
        )

        self.collection = None
        self.items: List[Dict[str, Any]] = []
        self.evidence_by_uid: Dict[str, Dict[str, Any]] = {}
        self.evidence_by_keypoint_uid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.keypoints_by_chunk_uid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.keypoint_by_uid: Dict[str, Dict[str, Any]] = {}
        self.chunk_by_uid: Dict[str, Dict[str, Any]] = {}
        self.chunks_by_section: Dict[Tuple[str, Tuple[str, ...]], List[Dict[str, Any]]] = defaultdict(list)
        self.sections_by_doc: Dict[str, List[Tuple[str, Tuple[str, ...]]]] = defaultdict(list)
        self._section_vector_cache: Optional[Dict[Tuple[str, Tuple[str, ...]], np.ndarray]] = None

    @staticmethod
    def _title_path(metadata: Dict[str, Any]) -> Tuple[str, ...]:
        value = metadata.get("title_path")
        if value is None:
            value = safe_json_loads(metadata.get("title_path_json"), default=[])
        if not isinstance(value, list):
            return ()
        return tuple(compact_text(x) for x in value if compact_text(x))

    @classmethod
    def _section_key(cls, item: Dict[str, Any]) -> Tuple[str, Tuple[str, ...]]:
        return compact_text(item.get("doc_id")), cls._title_path(item.get("metadata") or {})

    @staticmethod
    def _chunk_order(item: Dict[str, Any]) -> Tuple[int, str]:
        value = item.get("chunk_id")
        try:
            return int(value), compact_text(item.get("chunk_uid"))
        except Exception:
            return 10**9, compact_text(value or item.get("chunk_uid"))

    @staticmethod
    def _geometric_mean(values: Iterable[float]) -> float:
        clean = [max(0.0, float(x)) for x in values]
        if not clean or any(x <= 0.0 for x in clean):
            return 0.0
        return float(math.prod(clean) ** (1.0 / len(clean)))

    def _connect(self):
        if self.collection is not None:
            return
        log(self.verbose, "START", "STEP-03 VECTOR", "连接 Milvus", uri=self.milvus_uri, collection=self.collection_name)
        from pymilvus import Collection, connections, utility
        if self.verbose:
            print(f"[INFO] 连接 Milvus：{self.milvus_uri}")
            print(f"[INFO] 目标 Collection：{self.collection_name}")
        connections.connect("default", uri=self.milvus_uri)

        try:
            collections = list(utility.list_collections())
        except Exception as exc:
            collections = []
            if self.verbose:
                print(f"[WARN] 无法列出 Milvus collections：{exc}")

        if self.verbose:
            print(f"[INFO] 当前 Milvus collections：{collections}")

        if self.collection_name not in collections:
            if len(collections) == 1:
                old_name = self.collection_name
                self.collection_name = collections[0]
                if self.verbose:
                    print(f"[WARN] 指定 Collection 不存在：{old_name}")
                    print(f"[WARN] 当前库中只有一个 Collection，自动改用：{self.collection_name}")
            else:
                raise RuntimeError(
                    "Milvus Collection 不存在。\n"
                    f"  uri={self.milvus_uri}\n"
                    f"  requested_collection={self.collection_name}\n"
                    f"  available_collections={collections}\n"
                    "解决方法：\n"
                    "  1) 先确认第 14 步是否已导入向量库；\n"
                    "  2) 运行时用 --collection 指定真实 collection 名；\n"
                    "  3) 或设置环境变量 KG_MILVUS_COLLECTION；\n"
                    "  4) 如果使用相对路径 ./paper_vectors.db，请确认当前工作目录与导入时一致，建议改用绝对路径。"
                )

        if self.verbose:
            print(f"[INFO] 打开 Collection：{self.collection_name}")

        self.collection = Collection(self.collection_name)
        try:
            self.collection.load()
        except Exception:
            pass
        if self.verbose:
            try:
                print(f"[OK] Collection rows：{self.collection.num_entities}")
            except Exception:
                pass

    def _available_output_fields(self) -> List[str]:
        """Return output fields that really exist in the current collection.

        Different versions of scripts/14_import_vector_items_to_milvus.py may
        use slightly different schemas.  In older imports, `id` is an INT64
        primary key and the string id is stored in `vector_id`.  Therefore the
        online retriever must not assume `id` is a string.
        """
        assert self.collection is not None
        field_names = {f.name for f in self.collection.schema.fields}
        wanted = ["id", "vector_id", "source", "text", "doc_id", "chunk_id", "item_type", "metadata_json"]
        return [f for f in wanted if f in field_names]

    def _primary_query_expr(self) -> str:
        """Build a safe full-scan expression for Milvus query/query_iterator.

        Avoid expressions such as `id != ""` when the primary key is INT64.
        That was the cause of:
            Invalid expr: id != "": canBeCompared(a, b)
        """
        assert self.collection is not None
        try:
            from pymilvus import DataType
        except Exception:
            DataType = None

        fields = list(self.collection.schema.fields)
        primary = None
        for f in fields:
            if getattr(f, "is_primary", False):
                primary = f
                break
        if primary is None:
            primary = fields[0] if fields else None
        if primary is None:
            return ""

        name = primary.name
        dtype = getattr(primary, "dtype", None)
        dtype_name = str(dtype).upper()

        if DataType is not None:
            if dtype == getattr(DataType, "VARCHAR", object()):
                return f'{name} != ""'
            if dtype in {
                getattr(DataType, "INT8", object()),
                getattr(DataType, "INT16", object()),
                getattr(DataType, "INT32", object()),
                getattr(DataType, "INT64", object()),
                getattr(DataType, "FLOAT", object()),
                getattr(DataType, "DOUBLE", object()),
            }:
                return f"{name} >= 0"

        if "VARCHAR" in dtype_name or "STRING" in dtype_name:
            return f'{name} != ""'
        return f"{name} >= 0"

    def _row_string_id(self, row: Dict[str, Any]) -> str:
        return compact_text(row.get("vector_id") or row.get("source") or row.get("id"))

    def _query_all_rows(self, fields: List[str]) -> List[Dict[str, Any]]:
        assert self.collection is not None
        expr = self._primary_query_expr()
        rows: List[Dict[str, Any]] = []

        try:
            iterator = self.collection.query_iterator(expr=expr, output_fields=fields, batch_size=512)
            while True:
                batch = iterator.next()
                if not batch:
                    break
                rows.extend(batch)
            iterator.close()
            return rows
        except Exception as exc:
            if self.verbose:
                print(f"[WARN] query_iterator 失败，改用 query 兜底：{exc}")

        # Milvus has a hard max limit of 16384.  Do not use 100000.
        try:
            total = int(getattr(self.collection, "num_entities", 0) or 0)
        except Exception:
            total = 0
        limit = min(max(total, 1), 16384)
        try:
            rows = self.collection.query(expr=expr, output_fields=fields, limit=limit)
            if total > limit and self.verbose:
                print(f"[WARN] Collection rows={total} 超过 query 单次上限 {limit}，metadata 缓存可能不完整。建议使用 query_iterator。")
            return rows
        except Exception as exc:
            raise RuntimeError(
                "Milvus metadata 缓存失败。"
                f" expr={expr!r}, fields={fields}, limit={limit}. "
                f"原始错误：{exc}"
            ) from exc

    def _metadata_from_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
        md = safe_json_loads(row.get("metadata_json"), default={}) or {}
        if not isinstance(md, dict):
            md = {}
        for k in ["doc_id", "chunk_id", "item_type"]:
            if row.get(k) is not None and k not in md:
                md[k] = row.get(k)
        return md

    def _uid_from_row(self, row: Dict[str, Any], md: Dict[str, Any], item_type: str) -> str:
        row_sid = self._row_string_id(row)
        if item_type == "evidence":
            return compact_text(md.get("evidence_uid") or row_sid.replace("evidence::", ""))
        if item_type == "keypoint":
            return compact_text(md.get("keypoint_uid") or row_sid.replace("keypoint::", ""))
        if item_type == "chunk":
            return compact_text(md.get("chunk_uid") or row_sid.replace("chunk::", ""))
        return row_sid

    def _cache_items(self):
        self._connect()
        if self.items:
            return
        if self.verbose:
            print("[INFO] 缓存 Milvus metadata，用于回连")
        start = time.time()
        fields = self._available_output_fields()
        log(self.verbose, "INFO", "STEP-03 VECTOR", "读取 Milvus metadata 字段", fields=fields)
        rows = self._query_all_rows(fields)

        for row in rows:
            item_type = compact_text(row.get("item_type") or row.get("source"))
            if item_type.startswith(("chunk::", "keypoint::", "evidence::")):
                item_type = item_type.split("::", 1)[0]
            md = self._metadata_from_row(row)
            uid = self._uid_from_row(row, md, item_type)
            chunk_uid = compact_text(md.get("chunk_uid") or (f"{md.get('doc_id')}_{md.get('chunk_id')}" if md.get("doc_id") is not None and md.get("chunk_id") is not None else ""))
            keypoint_uid = compact_text(md.get("keypoint_uid"))
            item = {
                "id": self._row_string_id(row),
                "type": item_type,
                "uid": uid,
                "text": compact_text(row.get("text")),
                "doc_id": md.get("doc_id"),
                "chunk_id": md.get("chunk_id"),
                "chunk_uid": chunk_uid,
                "keypoint_uid": keypoint_uid,
                "evidence_uid": compact_text(md.get("evidence_uid") or uid if item_type == "evidence" else md.get("evidence_uid")),
                "event_type_name": compact_text(md.get("event_type_name")),
                "pdf_page_start": md.get("pdf_page_start"),
                "pdf_page_end": md.get("pdf_page_end"),
                "pdf_pages": list(md.get("pdf_pages") or []),
                "pdf_page_exact": bool(md.get("pdf_page_exact")),
                "page_status": compact_text(md.get("page_status")),
                "title_path": list(self._title_path(md)),
                "metadata": md,
            }
            self.items.append(item)
            if item_type == "evidence" and item["evidence_uid"]:
                self.evidence_by_uid[item["evidence_uid"]] = item
                if item.get("keypoint_uid"):
                    self.evidence_by_keypoint_uid[item["keypoint_uid"]].append(item)
            elif item_type == "keypoint" and item["keypoint_uid"]:
                self.keypoint_by_uid[item["keypoint_uid"]] = item
                if chunk_uid:
                    self.keypoints_by_chunk_uid[chunk_uid].append(item)
            elif item_type == "chunk" and chunk_uid:
                self.chunk_by_uid[chunk_uid] = item
                section_key = self._section_key(item)
                self.chunks_by_section[section_key].append(item)
                self.sections_by_doc[section_key[0]].append(section_key)

        for chunks in self.chunks_by_section.values():
            chunks.sort(key=self._chunk_order)

        # 文档 -> 段落键去重（保持首次出现顺序，供段落向量路由使用）。
        for doc_id, keys in self.sections_by_doc.items():
            seen: Dict[Tuple[str, Tuple[str, ...]], None] = {}
            for key in keys:
                seen.setdefault(key, None)
            self.sections_by_doc[doc_id] = list(seen)

        if self.verbose:
            counts = Counter(x["type"] for x in self.items)
            print(f"[OK] metadata rows={len(self.items)} elapsed={time.time()-start:.3f}s")
            print(f"[INFO] item counts={dict(counts)}")
            with_paths = sum(bool(x.get("title_path")) for x in self.chunk_by_uid.values())
            print(f"[INFO] title_path chunks={with_paths}/{len(self.chunk_by_uid)} sections={len(self.chunks_by_section)}")
            print(
                f"[INFO] section route mode={self.section_route_mode} "
                f"docs={len(self.sections_by_doc)} max_sections_per_doc={max((len(v) for v in self.sections_by_doc.values()), default=0)}"
            )

    def _hit_from_row(
        self,
        row: Dict[str, Any],
        *,
        rank: int,
        score: float,
        distance: float,
        item_type: str,
    ) -> Dict[str, Any]:
        """Normalize one Milvus row into the internal hit dict."""
        md = self._metadata_from_row(row)
        uid = self._uid_from_row(row, md, item_type)
        chunk_uid = compact_text(md.get("chunk_uid") or (f"{md.get('doc_id')}_{md.get('chunk_id')}" if md.get("doc_id") is not None and md.get("chunk_id") is not None else ""))
        return {
            "rank": rank,
            "score": score,
            "distance": distance,
            "type": item_type,
            "uid": uid,
            "id": self._row_string_id(row),
            "text": compact_text(row.get("text")),
            "doc_id": md.get("doc_id"),
            "chunk_id": md.get("chunk_id"),
            "chunk_uid": chunk_uid,
            "keypoint_uid": compact_text(md.get("keypoint_uid")),
            "evidence_uid": compact_text(md.get("evidence_uid") or uid if item_type == "evidence" else md.get("evidence_uid")),
            "event_type_name": compact_text(md.get("event_type_name")),
            "pdf_page_start": md.get("pdf_page_start"),
            "pdf_page_end": md.get("pdf_page_end"),
            "pdf_pages": list(md.get("pdf_pages") or []),
            "pdf_page_exact": bool(md.get("pdf_page_exact")),
            "page_status": compact_text(md.get("page_status")),
            "metadata": md,
        }

    def _search(self, vector: List[float], item_type: str, limit: int) -> List[Dict[str, Any]]:
        self._connect()
        fields = self._available_output_fields()
        params = {"metric_type": self.metric_type, "params": {}}
        expr = f'item_type == "{item_type}"'
        result = self.collection.search(
            data=[vector],
            anns_field="vector",
            param=params,
            limit=int(limit),
            expr=expr,
            output_fields=fields,
        )
        hits: List[Dict[str, Any]] = []
        for rank, hit in enumerate(result[0], start=1):
            entity = hit.entity
            row = {f: entity.get(f) for f in fields}
            score = float(getattr(hit, "score", getattr(hit, "distance", 0.0)))
            hits.append(self._hit_from_row(
                row,
                rank=rank,
                score=score,
                distance=float(getattr(hit, "distance", score)),
                item_type=item_type,
            ))
        log(self.verbose, "INFO", "STEP-03 VECTOR", "Milvus 向量搜索完成", item_type=item_type, limit=limit, hits=len(hits), top_uid=hits[0].get("uid") if hits else "", top_score=f"{hits[0].get('score', 0):.6f}" if hits else "")
        return hits

    def _search_mixed(self, vector: List[float], limit: int) -> List[Dict[str, Any]]:
        """ONE ANN scan over every item type in the collection.

        evidence / keypoint / chunk rows live in the same collection and share
        the same embedding space, so a single unfiltered ANN scan returns them
        already ranked against each other.  The caller buckets the result by
        `item_type`, which reproduces the per-type ranked lists of `_search`
        while paying for only one round trip to Milvus.

        Returns [] when the collection has no `item_type` field, so callers can
        fall back to the three filtered searches.
        """
        self._connect()
        fields = self._available_output_fields()
        if "item_type" not in fields:
            return []
        params = {"metric_type": self.metric_type, "params": {}}
        result = self.collection.search(
            data=[vector],
            anns_field="vector",
            param=params,
            limit=int(limit),
            output_fields=fields,
        )
        hits: List[Dict[str, Any]] = []
        for rank, hit in enumerate(result[0], start=1):
            entity = hit.entity
            row = {f: entity.get(f) for f in fields}
            item_type = compact_text(row.get("item_type")) or "unknown"
            score = float(getattr(hit, "score", getattr(hit, "distance", 0.0)))
            hits.append(self._hit_from_row(
                row,
                rank=rank,
                score=score,
                distance=float(getattr(hit, "distance", score)),
                item_type=item_type,
            ))
        by_type = Counter(h["type"] for h in hits)
        log(self.verbose, "INFO", "STEP-03 VECTOR", "Milvus 混合一次扫描完成", limit=limit, hits=len(hits), by_type=dict(by_type), top_uid=hits[0].get("uid") if hits else "", top_score=f"{hits[0].get('score', 0):.6f}" if hits else "")
        return hits

    def _candidate_from_evidence(self, ev: Dict[str, Any], score: float, route: str, reason: str = "") -> Dict[str, Any]:
        route_family, _, query_variant = route.partition(":")
        return make_candidate(
            evidence_uid=ev.get("evidence_uid") or ev.get("uid"),
            evidence_text=ev.get("text", ""),
            source_view=self.source_view,
            view_score=float(score),
            doc_id=ev.get("doc_id"),
            chunk_id=ev.get("chunk_id"),
            chunk_uid=ev.get("chunk_uid", ""),
            keypoint_uid=ev.get("keypoint_uid", ""),
            event_type_name=ev.get("event_type_name", ""),
            pdf_page_start=ev.get("pdf_page_start"),
            pdf_page_end=ev.get("pdf_page_end"),
            pdf_pages=ev.get("pdf_pages") or [],
            pdf_page_exact=bool(ev.get("pdf_page_exact")),
            page_status=ev.get("page_status", ""),
            matched_facts=[],
            matched_routes=[route],
            reasons=[reason] if reason else [route],
            extra={
                "route_scores": {route: float(score)},
                "matched_vector_routes": [route],
                "matched_vector_route_families": [route_family],
                "matched_query_variants": [query_variant] if query_variant else [],
            },
        )

    def _encode_item_map(self, items: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
        unique: Dict[str, Dict[str, Any]] = {}
        for item in items:
            uid = compact_text(item.get("uid") or item.get("evidence_uid") or item.get("keypoint_uid"))
            if uid and uid not in unique and compact_text(item.get("text")):
                unique[uid] = item
        if not unique:
            return {}
        uids = list(unique)
        vectors = self.encoder.encode_texts(
            [unique[uid].get("text", "") for uid in uids],
            batch_size=32,
            show_progress=False,
        )
        return {uid: vectors[index] for index, uid in enumerate(uids)}

    def _route2_candidates(
        self,
        *,
        query_vector: List[float],
        kp_hits: List[Dict[str, Any]],
        direct_scores: Dict[str, float],
        variant_name: str,
    ) -> List[Dict[str, Any]]:
        """Select the best child Evidence under each retrieved Keypoint.

        The optimized score is the geometric mean of:
        query-Keypoint similarity, query-Evidence similarity, and
        Keypoint-Evidence consistency.  It is symmetric and introduces no
        hand-written component weights.
        """
        if not self.enable_keypoint_child_rerank:
            legacy: List[Dict[str, Any]] = []
            for kp in kp_hits:
                kp_uid = kp.get("keypoint_uid") or kp.get("uid")
                for ev in self.evidence_by_keypoint_uid.get(kp_uid, []):
                    ev_uid = ev.get("evidence_uid") or ev.get("uid")
                    direct = direct_scores.get(ev_uid)
                    route_score = (
                        0.4 * float(kp["score"]) + 0.6 * float(direct)
                        if direct is not None else 0.7 * float(kp["score"])
                    )
                    legacy.append(self._candidate_from_evidence(
                        ev, route_score, f"direct_keypoint_to_evidence:{variant_name}",
                        f"legacy keypoint_uid={kp_uid}; query_variant={variant_name}",
                    ))
            return legacy

        child_items: List[Dict[str, Any]] = []
        for kp in kp_hits:
            kp_uid = kp.get("keypoint_uid") or kp.get("uid")
            child_items.extend(self.evidence_by_keypoint_uid.get(kp_uid, []))
        evidence_vectors = self._encode_item_map(child_items)
        keypoint_vectors = self._encode_item_map(kp_hits)
        qvec = np.asarray(query_vector, dtype="float32")

        out: List[Dict[str, Any]] = []
        for kp in kp_hits:
            kp_uid = compact_text(kp.get("keypoint_uid") or kp.get("uid"))
            kp_vec = keypoint_vectors.get(kp_uid)
            scored_children: List[Tuple[float, Dict[str, Any], float, float]] = []
            for ev in self.evidence_by_keypoint_uid.get(kp_uid, []):
                ev_uid = compact_text(ev.get("evidence_uid") or ev.get("uid"))
                ev_vec = evidence_vectors.get(ev_uid)
                if ev_vec is None:
                    continue
                query_evidence = max(
                    float(direct_scores.get(ev_uid, 0.0)),
                    float(np.dot(ev_vec, qvec)),
                )
                consistency = float(np.dot(ev_vec, kp_vec)) if kp_vec is not None else 0.0
                score = self._geometric_mean([
                    float(kp.get("score", 0.0)),
                    query_evidence,
                    consistency,
                ])
                scored_children.append((score, ev, query_evidence, consistency))

            scored_children.sort(key=lambda x: x[0], reverse=True)
            for score, ev, query_evidence, consistency in scored_children[: self.evidence_per_keypoint]:
                out.append(self._candidate_from_evidence(
                    ev, score, f"keypoint_child_rerank:{variant_name}",
                    (
                        f"keypoint_uid={kp_uid}; query_variant={variant_name}; "
                        f"query_keypoint={float(kp.get('score', 0.0)):.4f}; "
                        f"query_evidence={query_evidence:.4f}; "
                        f"keypoint_evidence={consistency:.4f}"
                    ),
                ))
        return out

    def _section_child_evidence_order(
        self,
        *,
        section_chunks: List[Dict[str, Any]],
        query_vector: List[float],
        direct_scores: Dict[str, float],
    ) -> List[Dict[str, Any]]:
        """在一个段落范围内做 Keypoint/Evidence 的局部向量重排。

        exact 与 vector 两种段落路由共用这段逻辑，保证只有"段落边界怎么选"
        这一处不同，段落内部的打分完全一致。
        """
        qvec = np.asarray(query_vector, dtype="float32")
        section_chunk_uids = [x.get("chunk_uid") for x in section_chunks if x.get("chunk_uid")]
        keypoints: List[Dict[str, Any]] = []
        evidence: List[Dict[str, Any]] = []
        for chunk_uid in section_chunk_uids:
            chunk_keypoints = self.keypoints_by_chunk_uid.get(chunk_uid, [])
            keypoints.extend(chunk_keypoints)
            for kp in chunk_keypoints:
                kp_uid = kp.get("keypoint_uid") or kp.get("uid")
                evidence.extend(self.evidence_by_keypoint_uid.get(kp_uid, []))

        kp_vectors = self._encode_item_map(keypoints)
        ev_vectors = self._encode_item_map(evidence)
        kp_scores = {
            uid: float(np.dot(vec, qvec)) for uid, vec in kp_vectors.items()
        }
        ev_scores = {
            uid: max(float(direct_scores.get(uid, 0.0)), float(np.dot(vec, qvec)))
            for uid, vec in ev_vectors.items()
        }
        top_keypoints = sorted(
            keypoints,
            key=lambda x: kp_scores.get(compact_text(x.get("keypoint_uid") or x.get("uid")), 0.0),
            reverse=True,
        )[: self.section_keypoint_top_k]
        top_evidence = sorted(
            evidence,
            key=lambda x: ev_scores.get(compact_text(x.get("evidence_uid") or x.get("uid")), 0.0),
            reverse=True,
        )[: self.section_evidence_top_k]

        selected: Dict[str, Dict[str, Any]] = {}
        for ev in top_evidence:
            uid = compact_text(ev.get("evidence_uid") or ev.get("uid"))
            selected[uid] = {
                "evidence": ev,
                "evidence_score": ev_scores.get(uid, 0.0),
                "keypoint_score": 0.0,
            }
        for kp in top_keypoints:
            kp_uid = compact_text(kp.get("keypoint_uid") or kp.get("uid"))
            for ev in self.evidence_by_keypoint_uid.get(kp_uid, []):
                uid = compact_text(ev.get("evidence_uid") or ev.get("uid"))
                row = selected.setdefault(uid, {
                    "evidence": ev,
                    "evidence_score": ev_scores.get(uid, 0.0),
                    "keypoint_score": 0.0,
                })
                row["keypoint_score"] = max(
                    float(row["keypoint_score"]), float(kp_scores.get(kp_uid, 0.0))
                )

        return sorted(
            selected.values(),
            key=lambda x: (
                self._chunk_order(x["evidence"]),
                compact_text(x["evidence"].get("evidence_uid")),
            ),
        )

    def _route3_section_candidates(
        self,
        *,
        query_vector: List[float],
        chunk_hits: List[Dict[str, Any]],
        direct_scores: Dict[str, float],
        variant_name: str,
    ) -> List[Dict[str, Any]]:
        """Retrieve Keypoints and Evidence inside the hit Chunk's title_path."""
        if not self.enable_title_path_route:
            return []
        if self.section_route_mode == "vector":
            return self._route3_section_vector_candidates(
                query_vector=query_vector,
                chunk_hits=chunk_hits,
                direct_scores=direct_scores,
                variant_name=variant_name,
            )

        section_cache: Dict[Tuple[str, Tuple[str, ...]], List[Dict[str, Any]]] = {}
        out: List[Dict[str, Any]] = []

        for anchor in chunk_hits:
            cached_anchor = self.chunk_by_uid.get(anchor.get("chunk_uid", ""), anchor)
            section_key = self._section_key(cached_anchor)
            title_path = list(section_key[1])
            section_chunks = self.chunks_by_section.get(section_key, [])
            if not title_path or not section_chunks:
                # Old vector databases may not contain title_path metadata.
                section_chunks = [cached_anchor] if cached_anchor.get("chunk_uid") else []
            cache_key = section_key
            if not title_path:
                cache_key = (
                    section_key[0],
                    (f"__chunk__:{compact_text(cached_anchor.get('chunk_uid'))}",),
                )

            if cache_key not in section_cache:
                section_cache[cache_key] = self._section_child_evidence_order(
                    section_chunks=section_chunks,
                    query_vector=query_vector,
                    direct_scores=direct_scores,
                )

            for section_order, row in enumerate(section_cache[cache_key], start=1):
                ev = row["evidence"]
                components = [float(anchor.get("score", 0.0)), float(row["evidence_score"])]
                if float(row["keypoint_score"]) > 0:
                    components.append(float(row["keypoint_score"]))
                score = self._geometric_mean(components)
                candidate = self._candidate_from_evidence(
                    ev, score, f"title_path_section:{variant_name}",
                    (
                        f"anchor_chunk_uid={anchor.get('chunk_uid')}; "
                        f"title_path={json.dumps(title_path, ensure_ascii=False)}; "
                        f"section_chunks={len(section_chunks)}; "
                        f"section_order={section_order}; query_variant={variant_name}"
                    ),
                )
                candidate["title_path"] = title_path
                candidate["section_chunk_uids"] = [
                    x.get("chunk_uid") for x in section_chunks if x.get("chunk_uid")
                ]
                candidate["section_order"] = section_order
                out.append(candidate)
        return out

    # ------------------------------------------------------------------
    # 段落向量路由（阶段1）
    # ------------------------------------------------------------------
    @staticmethod
    def _section_display(section_key: Tuple[str, Tuple[str, ...]]) -> str:
        return " > ".join(x for x in section_key[1] if x)

    def _section_text(self, section_key: Tuple[str, Tuple[str, ...]]) -> str:
        """段落编码文本 = 标题路径 + 段内 chunk 正文（截断到 section_max_chars）。"""
        header = self._section_display(section_key)
        body_parts: List[str] = []
        total = 0
        for chunk in self.chunks_by_section.get(section_key, []):
            text = compact_text(chunk.get("text"))
            if not text:
                continue
            body_parts.append(text)
            total += len(text)
            if total >= self.section_max_chars:
                break
        body = "\n".join(body_parts)[: self.section_max_chars]
        if header and body:
            return f"{header}\n{body}"
        return header or body

    def _section_cache_path(self) -> Path:
        safe = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in self.collection_name) or "default"
        return Path(self.section_cache_dir) / f"section_vectors_{safe}.npz"

    @staticmethod
    def _decode_section_key(raw: Any) -> Optional[Tuple[str, Tuple[str, ...]]]:
        try:
            value = json.loads(str(raw))
        except Exception:
            return None
        if not isinstance(value, list) or len(value) != 2:
            return None
        doc_id, path = value
        if not isinstance(path, list):
            return None
        return compact_text(doc_id), tuple(compact_text(x) for x in path)

    def _ensure_section_vectors(self) -> Dict[Tuple[str, Tuple[str, ...]], np.ndarray]:
        """惰性构建"段落向量"，并落盘缓存（fingerprint 变化即重算）。"""
        if self._section_vector_cache is not None:
            return self._section_vector_cache
        keys = [key for key in self.chunks_by_section if key[1]]
        if not keys:
            self._section_vector_cache = {}
            return {}
        texts = [self._section_text(key) for key in keys]
        fingerprint = hashlib.md5(
            "\n".join(
                f"{json.dumps(list(key), ensure_ascii=False)}\t{text}"
                for key, text in zip(keys, texts)
            ).encode("utf-8")
        ).hexdigest()
        cache_path = self._section_cache_path()
        vectors: Dict[Tuple[str, Tuple[str, ...]], np.ndarray] = {}
        if cache_path.exists():
            try:
                with np.load(cache_path, allow_pickle=False) as data:
                    stored = np.asarray(data["fingerprint"]).reshape(-1)
                    if stored.size and str(stored[0]) == fingerprint:
                        matrix = np.asarray(data["vectors"], dtype="float32")
                        for index, raw_key in enumerate(list(data["keys"])):
                            key = self._decode_section_key(raw_key)
                            if key is None or index >= matrix.shape[0]:
                                continue
                            vectors[key] = matrix[index]
            except Exception as exc:
                log(self.verbose, "WARN", "STEP-03 VECTOR", "段落向量缓存读取失败，改为重新编码", error=repr(exc))
                vectors = {}
        if len(vectors) != len(keys):
            if self.verbose:
                print(f"[INFO] 编码段落向量 sections={len(keys)} ...")
            matrix = np.asarray(
                self.encoder.encode_texts(texts, batch_size=32, show_progress=False),
                dtype="float32",
            )
            vectors = {key: matrix[index] for index, key in enumerate(keys)}
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    cache_path,
                    fingerprint=np.array([fingerprint], dtype="U32"),
                    keys=np.array([json.dumps(list(key), ensure_ascii=False) for key in keys], dtype="U"),
                    vectors=np.asarray(matrix, dtype="float32"),
                )
                if self.verbose:
                    print(f"[OK] 段落向量缓存写入 {cache_path} sections={len(keys)}")
            except Exception as exc:
                log(self.verbose, "WARN", "STEP-03 VECTOR", "段落向量缓存写入失败", error=repr(exc))
        self._section_vector_cache = vectors
        return vectors

    def _route3_section_vector_candidates(
        self,
        *,
        query_vector: List[float],
        chunk_hits: List[Dict[str, Any]],
        direct_scores: Dict[str, float],
        variant_name: str,
    ) -> List[Dict[str, Any]]:
        """阶段1：段落边界由"问句 × 段落向量"余弦决定，anchor 只提供文档范围。

        与 exact 版的唯一差别是"选哪些段落"：
        exact 要求 title_path 完全相等，vector 在该 anchor 所属文档的全部段落里
        取相似度 top-N。段落内部的 keypoint/evidence 重排完全共用同一 helper。
        """
        qvec = np.asarray(query_vector, dtype="float32")
        qnorm = float(np.linalg.norm(qvec))
        if qnorm <= 0.0:
            return []
        section_vectors = self._ensure_section_vectors()
        if not section_vectors:
            return []

        section_cache: Dict[Tuple[str, Tuple[str, ...]], List[Dict[str, Any]]] = {}
        out: List[Dict[str, Any]] = []

        for anchor_rank, anchor in enumerate(chunk_hits):
            if anchor_rank >= self.section_anchor_k:
                break
            cached_anchor = self.chunk_by_uid.get(anchor.get("chunk_uid", ""), anchor)
            doc_id = compact_text(cached_anchor.get("doc_id"))
            sections = [
                key for key in self.sections_by_doc.get(doc_id, [])
                if key[1] and key in section_vectors
            ]
            if not sections:
                fallback_key = self._section_key(cached_anchor)
                if fallback_key[1] and fallback_key in section_vectors:
                    sections = [fallback_key]
            if not sections:
                continue

            anchor_score = float(anchor.get("score", 0.0))
            scored_sections: List[Tuple[float, Tuple[str, Tuple[str, ...]]]] = []
            for key in sections:
                vec = np.asarray(section_vectors[key], dtype="float32")
                denom = float(np.linalg.norm(vec)) * qnorm
                sim = float(np.dot(vec, qvec) / denom) if denom > 0.0 else 0.0
                scored_sections.append((sim, key))
            scored_sections.sort(key=lambda x: (-x[0], x[1]))

            for section_sim, section_key in scored_sections[: self.section_top_n]:
                title_path = list(section_key[1])
                if section_key not in section_cache:
                    section_cache[section_key] = self._section_child_evidence_order(
                        section_chunks=self.chunks_by_section.get(section_key, []),
                        query_vector=query_vector,
                        direct_scores=direct_scores,
                    )
                ordered = section_cache[section_key]
                sim_factor = (
                    1.0 - self.section_weight
                    + self.section_weight * max(0.0, min(1.0, section_sim))
                )
                for section_order, row in enumerate(ordered, start=1):
                    ev = row["evidence"]
                    components = [anchor_score, float(row["evidence_score"])]
                    if float(row["keypoint_score"]) > 0:
                        components.append(float(row["keypoint_score"]))
                    score = self._geometric_mean(components) * sim_factor
                    candidate = self._candidate_from_evidence(
                        ev, score, f"title_path_section_vec:{variant_name}",
                        (
                            f"anchor_chunk_uid={cached_anchor.get('chunk_uid')}; "
                            f"title_path={json.dumps(title_path, ensure_ascii=False)}; "
                            f"section_sim={section_sim:.4f}; section_sim_factor={sim_factor:.4f}; "
                            f"section_order={section_order}; query_variant={variant_name}"
                        ),
                    )
                    candidate["title_path"] = title_path
                    candidate["section_chunk_uids"] = [
                        x.get("chunk_uid")
                        for x in self.chunks_by_section.get(section_key, [])
                        if x.get("chunk_uid")
                    ]
                    candidate["section_order"] = section_order
                    candidate["section_similarity"] = section_sim
                    out.append(candidate)
        return out

    def _legacy_route3_candidates(
        self,
        *,
        chunk_hits: List[Dict[str, Any]],
        keypoint_pool: List[Dict[str, Any]],
        direct_scores: Dict[str, float],
        variant_name: str,
    ) -> List[Dict[str, Any]]:
        """Compatibility baseline for internal Route-3 ablation."""
        kp_pool_by_chunk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for kp in keypoint_pool:
            kp_pool_by_chunk[kp.get("chunk_uid", "")].append(kp)
        out: List[Dict[str, Any]] = []
        for chunk in chunk_hits:
            chunk_uid = chunk.get("chunk_uid")
            selected = sorted(
                kp_pool_by_chunk.get(chunk_uid, []),
                key=lambda x: x.get("score", 0),
                reverse=True,
            )[: self.keypoints_per_chunk]
            if not selected:
                for kp in self.keypoints_by_chunk_uid.get(chunk_uid, [])[: self.keypoints_per_chunk]:
                    inherited = dict(kp)
                    inherited["score"] = 0.6 * float(chunk["score"])
                    selected.append(inherited)
            for kp in selected:
                kp_uid = kp.get("keypoint_uid") or kp.get("uid")
                kp_score = float(kp.get("score", chunk["score"]))
                parent_score = 0.45 * float(chunk["score"]) + 0.55 * kp_score
                for ev in self.evidence_by_keypoint_uid.get(kp_uid, []):
                    ev_uid = ev.get("evidence_uid") or ev.get("uid")
                    direct = direct_scores.get(ev_uid)
                    route_score = (
                        0.6 * parent_score + 0.4 * float(direct)
                        if direct is not None else 0.75 * parent_score
                    )
                    out.append(self._candidate_from_evidence(
                        ev, route_score, f"chunk_keypoint_evidence:{variant_name}",
                        (
                            f"legacy chunk_uid={chunk_uid}; keypoint_uid={kp_uid}; "
                            f"query_variant={variant_name}"
                        ),
                    ))
        return out

    def _merge_candidates(
        self,
        candidates: List[Dict[str, Any]],
        top_k: int,
        *,
        return_stats: bool = False,
    ) -> List[Dict[str, Any]] | Tuple[List[Dict[str, Any]], Dict[str, int]]:
        by_uid: Dict[str, Dict[str, Any]] = {}
        for c in candidates:
            uid = c.get("evidence_uid")
            if not uid:
                continue
            b = by_uid.setdefault(uid, {
                "base": c,
                "best_similarity": 0.0,
                "routes": set(),
                "route_families": set(),
                "query_variants": set(),
                "route_scores": {},
                "reasons": [],
            })
            b["best_similarity"] = max(float(b["best_similarity"]), float(c.get("view_score", 0)))
            for r in c.get("matched_routes", []):
                b["routes"].add(r)
                family, _, variant = compact_text(r).partition(":")
                if family:
                    b["route_families"].add(family)
                if variant:
                    b["query_variants"].add(variant)
            for k, v in (c.get("route_scores") or {}).items():
                b["route_scores"][k] = max(float(b["route_scores"].get(k, 0)), float(v))
            b["reasons"].extend(c.get("reasons", []))

        out: List[Dict[str, Any]] = []
        for uid, b in by_uid.items():
            base = dict(b["base"])
            routes = sorted(b["routes"])
            route_families = sorted(b["route_families"])
            consensus_bonus = (
                min(
                    self.consensus_cap,
                    self.consensus_step * max(0, len(route_families) - 1),
                )
                if self.enable_consensus
                else 0.0
            )
            base["view_score"] = round(float(b["best_similarity"]) + consensus_bonus, 6)
            base["best_similarity"] = round(float(b["best_similarity"]), 6)
            base["consensus_bonus"] = round(consensus_bonus, 6)
            base["matched_routes"] = routes
            base["matched_vector_routes"] = routes
            base["matched_vector_route_families"] = route_families
            base["matched_query_variants"] = sorted(b["query_variants"])
            base["route_scores"] = b["route_scores"]
            base["reasons"] = unique_keep_order(
                b["reasons"] + [f"vector_consensus_route_families={len(route_families)}"]
            )
            out.append(base)
        out.sort(key=lambda x: x.get("view_score", 0), reverse=True)
        merged = deduplicate_candidates_by_text(out, top_k=top_k, score_field="view_score")
        if return_stats:
            return merged, {
                "raw_candidate_count": len(candidates),
                "unique_uid_count": len(by_uid),
                "after_text_dedup": len(merged),
                "pool_limit": int(top_k),
            }
        return merged

    def retrieve(self, plan: Dict[str, Any], *, top_k: int = 10) -> List[Dict[str, Any]]:
        log_section(self.verbose, "STEP-03 VECTOR", "层级向量检索")
        log(
            self.verbose, "INFO", "STEP-03 VECTOR", "检索参数",
            top_k=top_k, evidence_top_k=self.evidence_top_k,
            keypoint_top_k=self.keypoint_top_k, chunk_top_k=self.chunk_top_k,
            keypoint_pool_k=self.keypoint_pool_k,
            evidence_per_keypoint=self.evidence_per_keypoint,
            section_keypoint_top_k=self.section_keypoint_top_k,
            section_evidence_top_k=self.section_evidence_top_k,
            enable_keypoint_child_rerank=self.enable_keypoint_child_rerank,
            enable_title_path_route=self.enable_title_path_route,
            section_route_mode=self.section_route_mode,
            section_top_n=self.section_top_n,
            section_weight=self.section_weight,
            section_anchor_k=self.section_anchor_k,
            single_scan=self.single_scan,
            single_scan_top_k=self.single_scan_top_k,
            query_variants=self.query_variants,
            intent=plan.get("intent"),
            target_event_types=plan.get("target_event_types"),
            query_terms_count=len(plan.get("query_terms") or []),
            question=preview(
                plan.get("rewritten_question") or plan.get("original_question"),
                160,
            ),
        )
        self._cache_items()
        candidates: List[Dict[str, Any]] = []
        route_raw_counts = {"direct": 0, "keypoint": 0, "section": 0}
        variants = build_query_variants(plan)
        if self.query_variants != "all":
            # 变体白名单：KG_VECTOR_VARIANTS=full 只保留 full；
            # 逗号分隔可保留任意子集（如 full,metric）。默认 all 走全量，行为不变。
            wanted = {part.strip() for part in self.query_variants.split(",") if part.strip()}
            selected = [v for v in variants if v[0] in wanted]
            variants = selected or variants[:1]
        direct_scores: Dict[str, float] = {}

        for variant_name, question in variants:
            query_vector = self.encoder.encode_query(
                question, lang=profile_for_plan(plan).prompt_lang
            )

            # ------------------------------------------------------------
            # 召回阶段。
            #
            # 默认：3 次带 item_type 过滤的 ANN。
            # KG_VECTOR_SINGLE_SCAN=1：1 次无过滤 ANN + 本地按 item_type 分桶。
            # 桶内顺序与过滤检索一致（ANN 结果本身按分数降序）。
            # ------------------------------------------------------------
            mixed_hits = (
                self._search_mixed(query_vector, self.single_scan_top_k)
                if self.single_scan else []
            )

            if mixed_hits:
                ev_hits = [h for h in mixed_hits if h["type"] == "evidence"][: self.evidence_top_k]
                kp_hits = [h for h in mixed_hits if h["type"] == "keypoint"][: self.keypoint_top_k]
                chunk_hits = [h for h in mixed_hits if h["type"] == "chunk"][: self.chunk_top_k]
                keypoint_pool_hits: Optional[List[Dict[str, Any]]] = [
                    h for h in mixed_hits if h["type"] == "keypoint"
                ][: self.keypoint_pool_k]
            else:
                ev_hits = self._search(query_vector, "evidence", self.evidence_top_k)
                kp_hits = self._search(query_vector, "keypoint", self.keypoint_top_k)
                chunk_hits = self._search(query_vector, "chunk", self.chunk_top_k)
                keypoint_pool_hits = None

            # Route 1: direct Evidence recall.
            if "direct" in self.enabled_routes:
                if self.verbose:
                    print(f"[ROUTE 1][{variant_name}] direct_evidence raw_hits={len(ev_hits)}")
                route_raw_counts["direct"] += len(ev_hits)
                for h in ev_hits:
                    uid = h.get("evidence_uid") or h.get("uid")
                    direct_scores[uid] = max(float(direct_scores.get(uid, 0.0)), float(h["score"]))
                    candidates.append(self._candidate_from_evidence(
                        h, h["score"], f"direct_evidence:{variant_name}",
                        f"vector direct evidence hit; query_variant={variant_name}",
                    ))

            # Route 2: Keypoint recall, then conditional child-Evidence reranking.
            if "keypoint" in self.enabled_routes:
                if self.verbose:
                    print(f"[ROUTE 2][{variant_name}] keypoint_child_rerank keypoint_hits={len(kp_hits)}")
                route2 = self._route2_candidates(
                    query_vector=query_vector,
                    kp_hits=kp_hits,
                    direct_scores=direct_scores,
                    variant_name=variant_name,
                )
                route_raw_counts["keypoint"] += len(route2)
                candidates.extend(route2)
                if self.verbose:
                    print(f"[ROUTE 2][{variant_name}] selected_child_evidence={len(route2)}")

            # Route 3: Chunk recall, then title_path-bounded section retrieval.
            if "section" in self.enabled_routes:
                if self.verbose:
                    print(
                        f"[ROUTE 3][{variant_name}] section_route={self.section_route_mode} "
                        f"chunk_hits={len(chunk_hits)}"
                    )
                if self.enable_title_path_route:
                    route3 = self._route3_section_candidates(
                        query_vector=query_vector,
                        chunk_hits=chunk_hits,
                        direct_scores=direct_scores,
                        variant_name=variant_name,
                    )
                else:
                    keypoint_pool = (
                        keypoint_pool_hits
                        if keypoint_pool_hits is not None
                        else self._search(query_vector, "keypoint", self.keypoint_pool_k)
                    )
                    route3 = self._legacy_route3_candidates(
                        chunk_hits=chunk_hits,
                        keypoint_pool=keypoint_pool,
                        direct_scores=direct_scores,
                        variant_name=variant_name,
                    )
                route_raw_counts["section"] += len(route3)
                candidates.extend(route3)
                if self.verbose:
                    print(f"[ROUTE 3][{variant_name}] section_evidence={len(route3)}")

        pool_k = (
            VECTOR_POOL_K
            if VECTOR_POOL_K > 0
            else max(VECTOR_POOL_MIN, int(top_k * VECTOR_POOL_MULT))
        )
        merged, merge_stats = self._merge_candidates(candidates, top_k=pool_k, return_stats=True)
        if self.condition_mode != "off":
            try:
                merged = apply_condition_aware_rerank(
                    merged,
                    plan,
                    enricher=self.slot_enricher,
                    mode=self.condition_mode,
                    lam=self.condition_lambda,
                    min_coverage=self.condition_min_coverage,
                    verbose=self.verbose,
                )
            except Exception as exc:
                log(
                    self.verbose,
                    "WARN",
                    "STEP-03 VECTOR",
                    "条件感知后处理失败，退回 R13 基础排序",
                    mode=self.condition_mode,
                    error=repr(exc),
                )
        if not self.enable_slot_rerank:
            reranked = merged[:top_k]
            log(self.verbose, "INFO", "STEP-03 VECTOR", "槽位细排已显式关闭，直接使用融合排序", returned=len(reranked))
        else:
            try:
                reranked = rerank_vector_candidates(
                    merged, plan, encoder=self.encoder, enricher=self.slot_enricher,
                    top_k=top_k, verbose=self.verbose,
                )
            except Exception as exc:
                log(self.verbose, "WARN", "STEP-03 VECTOR", "槽位细排失败，退回向量宽召回结果", error=repr(exc))
                reranked = merged[:top_k]
        log(
            self.verbose,
            "OK",
            "STEP-03 VECTOR",
            "向量视图检索完成",
            query_variants=len(variants),
            vector_routes=sorted(self.enabled_routes),
            consensus=self.enable_consensus,
            slot_rerank=self.enable_slot_rerank,
            condition_mode=self.condition_mode,
            condition_lambda=self.condition_lambda,
            condition_min_coverage=self.condition_min_coverage,
            all_candidates=len(candidates),
            recall_pool=len(merged),
            returned=len(reranked),
            top_k=top_k,
            pool_k=pool_k,
            route_raw_counts=route_raw_counts,
        )
        stats = {
            **merge_stats,
            "budget_pre": len(merged),
            "budget_final": int(top_k),
            "pool_k": int(pool_k),
            "route_raw_counts": route_raw_counts,
            "candidate_ids_before_ranking": [c.get("evidence_uid", "") for c in merged],
            "retrieved_ids": [c.get("evidence_uid", "") for c in reranked],
            "returned": len(reranked),
        }
        if reranked:
            reranked[0] = dict(reranked[0])
            reranked[0]["retrieval_stats"] = stats
        return reranked
