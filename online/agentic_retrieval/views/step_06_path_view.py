# -*- coding: utf-8 -*-
"""实体锚定受限多跳路径检索（第三条路线）。

设计要点
--------
1. 完全在 Fact 层做路径，不直接遍历 Entity 图：每个 Fact 自带 s/p/o、
   两端实体名（s_entity/o_entity）以及来源 evidence/chunk。
2. 锚点链接：**确定性通道优先 + 向量 ANN 兜底**。时间/地点这类有标准写法
   的取值走正则倒排与包含匹配（``KG_PATH_ANCHOR_CHANNEL=ann+det``），
   其余实体型取值走向量 ANN，叠加字面命中；锚点得分按实体 idf 折权，
   抑制 ``玉米南方锈病``（度 800）这类 hub 实体对排序的支配。
   治的是「锚点漂移」：``9月12日`` 曾命中裸数字 ``12``（0.901 分）。
3. 受限遍历：锚点 -> 1 跳 Fact -> 桥接实体 -> 2 跳 Fact。
   - **typed bridge eligibility**（``KG_PATH_BRIDGE_ELIGIBLE=1``）：日期、年份、
     数值、百分比、浓度、剂量等字面量只能作约束值或终点，不得做中间桥；
   - **桥接排序**（``KG_PATH_BRIDGE_RANK=relevance``）：候选跳按与问句的
     词面贴合度排序后再截断，不再按邻接表顺序取前 N 条；
   - 桥接实体的度超过 hub 阈值直接跳过（v2 图最大度 800，不设限会组合爆炸）。
   治的是「桥接与问句无关」：曾选出 ``10%`` ``调查`` ``统防统治`` 这类桥。
4. 只输出 2 跳（桥接）路径：1 跳与 E/R 视图高度重合、打分口径更差，
   混进来只会挤掉正确答案（200 题标定：路径权重越大 Hit@10 越高但
   Hit@1/MRR 越差）。``KG_PATH_KEEP_ONE_HOP=1`` 可恢复 1 跳用于消融。
5. 路径打分：
      2 跳 = geomean(rel(f1), rel(f2)) * geomean(slot(f1), slot(f2))
             * idf(bridge) * dir
   ``dir`` 按实体链方向：顺链 1.0 / 逆链 0.85 / 同侧 0.7。
5. 落回 evidence_uid，输出与其它视图同构的候选。
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from kg_clean import config as cfg
from kg_clean.embedding import BGEEncoder

from ..domain_profiles import profile_for_plan
from ..log_utils import log, log_section
from ..step_00_schemas import VIEW_PATH, compact_text, make_candidate, unique_keep_order
from .slot_matching import score_fact_slots

INDEX_DIR_ENV = "KG_PATH_INDEX_DIR"
DEFAULT_INDEX_DIR = Path(__file__).resolve().parents[3] / "cache" / "path_index"

# 路径检索参数（env 可覆盖，便于后续标定）
HUB_MAX_DEGREE = int(os.environ.get("KG_PATH_HUB_MAX_DEGREE", "120"))
BRIDGE_TOP_FACTS = int(os.environ.get("KG_PATH_BRIDGE_TOP_FACTS", "6"))
ANCHOR_TOP_K = int(os.environ.get("KG_PATH_ANCHOR_TOP_K", "8"))
ANCHOR_MIN_SCORE = float(os.environ.get("KG_PATH_ANCHOR_MIN_SCORE", "0.55"))
MAX_ANCHORS = int(os.environ.get("KG_PATH_MAX_ANCHORS", "12"))
MAX_PATHS = int(os.environ.get("KG_PATH_MAX_PATHS", "600"))
DIR_FORWARD = float(os.environ.get("KG_PATH_DIR_FORWARD", "1.0"))
DIR_BACKWARD = float(os.environ.get("KG_PATH_DIR_BACKWARD", "0.85"))
DIR_SAME_SIDE = float(os.environ.get("KG_PATH_DIR_SAME_SIDE", "0.7"))

# 锚点 idf 折扣：score *= (1 - ANCHOR_IDF_DISCOUNT) + ANCHOR_IDF_DISCOUNT * idf(entity)
ANCHOR_IDF_DISCOUNT = float(os.environ.get("KG_PATH_ANCHOR_IDF_DISCOUNT", "0.6"))

# 默认只输出 2 跳（桥接）路径；置 1 恢复 1 跳路径（仅用于消融对照）
EMIT_ONE_HOP_PATHS = os.environ.get("KG_PATH_KEEP_ONE_HOP", "0") == "1"

# ---- Step 1（扩展层）开关：默认全部关闭，保证默认行为与改动前逐位等价 ----
# KG_PATH_BRIDGE_ELIGIBLE=1：启用 typed bridge eligibility，字面量不得做中间桥。
BRIDGE_ELIGIBLE = os.environ.get("KG_PATH_BRIDGE_ELIGIBLE", "0") == "1"
# KG_PATH_BRIDGE_RANK=relevance：桥接候选按与问句的词面贴合度排序后截断（默认 order）。
BRIDGE_RANK = os.environ.get("KG_PATH_BRIDGE_RANK", "order").strip().lower()
if BRIDGE_RANK not in {"order", "relevance"}:
    BRIDGE_RANK = "order"
# KG_PATH_ANCHOR_CHANNEL=ann+det：开启确定性锚点通道（时间倒排 + 地点包含匹配）。
ANCHOR_CHANNEL = os.environ.get("KG_PATH_ANCHOR_CHANNEL", "ann").strip().lower()
if ANCHOR_CHANNEL not in {"ann", "ann+det"}:
    ANCHOR_CHANNEL = "ann"

_YEAR_RE = re.compile(r"(?:19|20)\d{2}")
# 字面量（literal）形态：这些节点只能作约束值或路径终点，不能充当中间桥。
# 只做 fullmatch，避免误伤「5点取样法」这类含数字的合法实体名。
_LITERAL_PATTERNS: Tuple[re.Pattern, ...] = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\d+(?:\.\d+)?",                                                  # 纯数字
    r"\d+(?:\.\d+)?%",                                                 # 百分比
    r"\d+(?:\.\d+)?%[以上下]+",                                        # 30%以上
    r"\d+(?:\.\d+)?倍(?:液)?",                                         # 1000倍液
    r"\d+(?:\.\d+)?/\d+(?:\.\d+)?",                                    # 比值
    r"\d+:\d+",                                                        # 比例
    r"(?:19|20)\d{2}(?:年)?",                                          # 裸年份
    r"\d{1,2}月\d{1,2}日",                                             # 日期
    r"(?:19|20)\d{2}年\d{1,2}月(?:\d{1,2}日)?",                        # 年月日
    r"\d+(?:\.\d+)?(?:ml|mL|g|kg|t|L|亩|公顷|hm2|mm|cm|℃|°C|d|天|次|株|片|叶|粒|克|千克|升|毫升|米|指|级|成|折)",
))

# ---- Path Verifier：第三视图改定位，对已有候选做「路径一致性验证」 ----
# KG_PATH_VERIFY=1：融合后对候选做路径可达性重排（不负责找答案，只负责判断候选是否站得住）。
VERIFY_ENABLED = os.environ.get("KG_PATH_VERIFY", "0") == "1"
VERIFY_ALPHA = max(0.0, min(1.0, float(os.environ.get("KG_PATH_VERIFY_ALPHA", "0.3"))))
VERIFY_POOL = int(os.environ.get("KG_PATH_VERIFY_POOL", "50"))
# 重排模式：
#   blend —— 先对融合原分做 min-max 归一，再按 (1-α)·归一原分 + α·路径分 混合（会改变量纲，实验证明负收益）；
#   mul   —— 保序乘法式微调 orig × (1 + β·(path_score − neutral))，只轻推、不重排量纲。
#   bonus —— 只给「1 跳可达」加正分，2 跳与不可达一律不动（既不奖也不罚）。
#            依据：实测 top10 候选的 gold 率 1 跳 0.233 / 2 跳 0.090 / None 0.099，
#            即只有 1 跳是正信号，2 跳与 None 与随机无异，惩罚它们等于误杀。
VERIFY_MODE = os.environ.get("KG_PATH_VERIFY_MODE", "blend").strip().lower()
VERIFY_BETA = float(os.environ.get("KG_PATH_VERIFY_BETA", "0.5"))
VERIFY_NEUTRAL = float(os.environ.get("KG_PATH_VERIFY_NEUTRAL", "0.5"))
# 可达跳数 → 基础分（1 跳：候选 fact 直接挂在锚点上；2 跳：经一个合法桥接实体）
_VERIFY_HOP_SCORE = {1: 0.85, 2: 0.60}


def _geomean(a: float, b: float) -> float:
    return math.sqrt(max(0.0, a) * max(0.0, b))


def _candidate_evidence_uids(candidate: Dict[str, Any]) -> List[str]:
    """融合候选上的证据 UID 列表。

    融合输出用的是 ``all_evidence_uids`` / ``evidence_uid``，而评测行才叫
    ``source_evidence_uids``；这里把两套命名都兜住，避免验证器空转。
    """
    values: List[Any] = [
        candidate.get("source_evidence_uids") or [],
        candidate.get("all_evidence_uids") or [],
        candidate.get("merged_evidence_uids") or [],
        candidate.get("evidence_uid"),
        candidate.get("primary_evidence_uid"),
        candidate.get("source_evidence_uid"),
    ]
    out: List[str] = []
    for value in values:
        if isinstance(value, (list, tuple, set)):
            out.extend(str(v) for v in value)
        elif value:
            out.append(str(value))
    return unique_keep_order([v for v in (compact_text(x) for x in out) if v])


def runtime_params() -> Dict[str, Any]:
    """当前生效的路径检索超参，用于磁盘缓存 key（改参数即自动失效）。"""
    return {
        "emit_one_hop": EMIT_ONE_HOP_PATHS,
        "hub_max_degree": HUB_MAX_DEGREE,
        "bridge_top_facts": BRIDGE_TOP_FACTS,
        "anchor_top_k": ANCHOR_TOP_K,
        "anchor_min_score": ANCHOR_MIN_SCORE,
        "max_anchors": MAX_ANCHORS,
        "max_paths": MAX_PATHS,
        "dir_forward": DIR_FORWARD,
        "dir_backward": DIR_BACKWARD,
        "dir_same_side": DIR_SAME_SIDE,
        "anchor_idf_discount": ANCHOR_IDF_DISCOUNT,
        "bridge_eligible": BRIDGE_ELIGIBLE,
        "bridge_rank": BRIDGE_RANK,
        "anchor_channel": ANCHOR_CHANNEL,
    }


def _relation_match(predicate: str, relation_terms: Sequence[str]) -> float:
    """谓词与关系提示词的匹配度（字面包含，命中记 1.0，否则最小 0.1）。"""
    pred = compact_text(predicate).lower()
    if not pred:
        return 0.0
    if not relation_terms:
        return 0.5
    for term in relation_terms:
        t = compact_text(term).lower()
        if t and (t in pred or pred in t):
            return 1.0
    return 0.1


def _direction(side1: str, side2: str) -> float:
    """side 表示桥接实体在该 Fact 里是 subject 还是 object。"""
    if side1 == "subj" and side2 == "subj":
        return DIR_FORWARD          # X -> a -> Y
    if side1 == "subj" and side2 == "obj":
        return DIR_BACKWARD         # X -> a <- Y
    return DIR_SAME_SIDE            # a -> X / a -> Y  （同侧）


def _is_bridge_eligible(entity: str) -> bool:
    """typed bridge eligibility：日期/数值/百分比等字面量不得作为中间桥接节点。"""
    text = compact_text(entity).replace(" ", "")
    if not text:
        return False
    for pattern in _LITERAL_PATTERNS:
        if pattern.fullmatch(text):
            return False
    return True


def _fact_query_fit(fact: Dict[str, Any], terms: Sequence[str]) -> float:
    """候选跳与问句提示词的词面贴合度（用于桥接候选排序，非最终打分）。"""
    if not terms:
        return 0.0
    text = compact_text(" ".join([
        str(fact.get("s") or ""), str(fact.get("p") or ""), str(fact.get("o") or ""),
    ])).lower()
    if not text:
        return 0.0
    hit = sum(1 for term in terms if term and term in text)
    return hit / float(min(len(terms), 3))


class PathIndex:
    """离线索引的内存视图。"""

    def __init__(self, index_dir: Optional[str] = None):
        root = Path(index_dir or os.environ.get(INDEX_DIR_ENV) or DEFAULT_INDEX_DIR)
        self.root = root
        self.facts: Dict[int, Dict[str, Any]] = {
            int(k): v for k, v in json.loads((root / "facts.json").read_text(encoding="utf-8")).items()
        }
        self.adjacency: Dict[str, Dict[str, List[int]]] = json.loads(
            (root / "adjacency.json").read_text(encoding="utf-8")
        )
        self.stats: Dict[str, Dict[str, float]] = json.loads(
            (root / "entity_stats.json").read_text(encoding="utf-8")
        )
        blob = np.load(root / "entity_vectors.npz", allow_pickle=True)
        self.entities: List[str] = [str(x) for x in blob["entities"]]
        self.vectors = np.asarray(blob["vectors"], dtype="float32")

        # 确定性锚点通道用的倒排索引（3,438 条，秒级；仅 ann+det 模式会用到）。
        self.time_index: Dict[str, List[int]] = defaultdict(list)
        self.location_index: Dict[str, List[int]] = defaultdict(list)
        for fact_id, fact in self.facts.items():
            qualifiers = fact.get("qualifiers") or {}
            for year in _YEAR_RE.findall(str(qualifiers.get("time") or "")):
                self.time_index[year].append(int(fact_id))
            location = compact_text(qualifiers.get("location"))
            if len(location) >= 2:
                self.location_index[location].append(int(fact_id))

    def one_hop(self, entity: str) -> List[Tuple[int, str]]:
        bucket = self.adjacency.get(entity)
        if not bucket:
            return []
        out: List[Tuple[int, str]] = [(fid, "subj") for fid in bucket.get("subj", [])]
        out.extend((fid, "obj") for fid in bucket.get("obj", []))
        return out

    def other_entity(self, fact: Dict[str, Any], side: str) -> str:
        return compact_text(fact.get("o_entity")) if side == "subj" else compact_text(fact.get("s_entity"))

    def degree(self, entity: str) -> int:
        return int(self.stats.get(entity, {}).get("degree", 0))

    def idf(self, entity: str) -> float:
        return float(self.stats.get(entity, {}).get("idf", 0.0))


def _anchor_texts(plan: Dict[str, Any], profile) -> List[str]:
    slots = plan.get("slots") or {}
    texts: List[str] = []
    for name in profile.slot_weights:
        value = compact_text(slots.get(name))
        if 2 <= len(value) <= 40:
            texts.append(value)
    for value in list(plan.get("relation_hints") or []):
        text = compact_text(value)
        if 2 <= len(text) <= 40:
            texts.append(text)
    for value in list(plan.get("query_terms") or []):
        text = compact_text(value)
        if 2 <= len(text) <= 40:
            texts.append(text)
    return unique_keep_order(texts)


class PathViewRetriever:
    """锚点链接 -> 受限 2 跳 -> 路径打分 -> 落回 evidence。"""

    source_view = VIEW_PATH

    def __init__(
        self,
        *,
        index_dir: Optional[str] = None,
        encoder: Optional[BGEEncoder] = None,
        max_hops: int = 2,
        verbose: bool = True,
    ):
        self.index = PathIndex(index_dir)
        self.encoder = encoder or BGEEncoder(verbose=False)
        self.max_hops = max(1, int(max_hops))
        self.verbose = verbose
        # 供 retrieve() 记录/排查：每个锚点的来源，以及被资格规则拒掉的桥接数。
        self.last_anchor_sources: Dict[str, str] = {}
        self.last_bridge_rejected = 0
        log(
            self.verbose, "INIT", "STEP-06 PATH", "PathViewRetriever 初始化",
            index_dir=str(self.index.root), facts=len(self.index.facts),
            entities=len(self.index.entities), max_hops=self.max_hops,
        )

    # ------------------------------------------------------------------
    def _deterministic_fact_hits(self, plan: Dict[str, Any]) -> List[Tuple[int, str]]:
        """确定性锚点通道：时间倒排 + 地点包含匹配，产出 (fact_id, anchor_source)。"""
        slots = plan.get("slots") or {}
        hits: List[Tuple[int, str]] = []
        seen: set = set()

        def add(fact_id: int, source: str) -> None:
            key = (fact_id, source)
            if key not in seen:
                seen.add(key)
                hits.append((fact_id, source))

        time_text = compact_text(slots.get("time"))
        if time_text:
            for year in _YEAR_RE.findall(time_text):
                for fact_id in self.index.time_index.get(year, ()):
                    add(int(fact_id), "time_regex")

        location_text = compact_text(slots.get("location"))
        if len(location_text) >= 2:
            for location, fact_ids in self.index.location_index.items():
                if len(location) >= 2 and (location_text in location or location in location_text):
                    for fact_id in fact_ids:
                        add(int(fact_id), "location_exact")
        return hits

    # ------------------------------------------------------------------
    def _link_anchors(self, plan: Dict[str, Any], profile) -> Dict[str, float]:
        texts = _anchor_texts(plan, profile)
        scores: Dict[str, float] = {}
        sources: Dict[str, str] = {}

        def bump(name: str, value: float, source: str) -> None:
            if name and value > scores.get(name, 0.0):
                scores[name] = float(value)
                sources[name] = source

        def idf_factor(entity: str) -> float:
            idf = float(self.index.stats.get(entity, {}).get("idf", 0.0))
            return (1.0 - ANCHOR_IDF_DISCOUNT) + ANCHOR_IDF_DISCOUNT * idf

        if texts:
            # 锚点文本一次性批量编码：编码器内部按 (query_prefix + text) 命中磁盘缓存，
            # 与逐条 encode_query 的键完全一致，只是把 N 次 HTTP/前向压成 1 批。
            dim = self.index.vectors.shape[1]
            query_prefix = cfg.query_prefix_for_lang(profile.prompt_lang)
            vectors = np.asarray(
                self.encoder.encode_texts(list(texts), batch_size=max(1, len(texts)), prefix=query_prefix),
                dtype="float32",
            )
            for text, vector in zip(texts, vectors):
                if vector.size != dim:
                    continue
                sims = self.index.vectors @ vector
                top = np.argsort(-sims)[:ANCHOR_TOP_K]
                for idx in top:
                    if float(sims[idx]) >= ANCHOR_MIN_SCORE:
                        name = self.index.entities[int(idx)]
                        bump(name, float(sims[idx]) * idf_factor(name), "ann")
                lowered = text.lower()
                for name in self.index.entities:
                    if 2 <= len(name) <= len(text) and name.lower() in lowered:
                        bump(name, 0.95 * idf_factor(name), "literal")

        if ANCHOR_CHANNEL == "ann+det":
            # 确定性命中的是 fact，取其两端实体注入锚点，权重 1.0（不经 ANN）。
            for fact_id, anchor_source in self._deterministic_fact_hits(plan):
                fact = self.index.facts.get(fact_id) or {}
                for name in (compact_text(fact.get("s_entity")), compact_text(fact.get("o_entity"))):
                    bump(name, 1.0, anchor_source)

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:MAX_ANCHORS]
        self.last_anchor_sources = {name: sources.get(name, "ann") for name, _ in ranked}
        return dict(ranked)

    # ------------------------------------------------------------------
    def _enumerate_paths(self, anchors: Dict[str, float], plan: Optional[Dict[str, Any]] = None):
        """产出 (fid1, fid2 | None, bridge, side1, side2, anchor_score, hop)。"""
        paths: List[Tuple[int, Optional[int], str, str, str, float, int]] = []
        seen_one: set = set()
        terms: List[str] = []
        if plan is not None and BRIDGE_RANK == "relevance":
            raw_terms = list(plan.get("relation_hints") or []) + list(plan.get("query_terms") or [])
            terms = [compact_text(x).lower() for x in raw_terms if compact_text(x)]
        bridge_rejected = 0
        for anchor, anchor_score in anchors.items():
            for fid1, side1 in self.index.one_hop(anchor):
                fact1 = self.index.facts.get(fid1)
                if fact1 is None:
                    continue
                if EMIT_ONE_HOP_PATHS and (fid1, anchor) not in seen_one:
                    seen_one.add((fid1, anchor))
                    paths.append((fid1, None, anchor, side1, "", anchor_score, 1))
                if self.max_hops < 2:
                    continue
                bridge = self.index.other_entity(fact1, side1)
                if not bridge or bridge == anchor:
                    continue
                if BRIDGE_ELIGIBLE and not _is_bridge_eligible(bridge):
                    bridge_rejected += 1
                    continue
                if self.index.degree(bridge) > HUB_MAX_DEGREE:
                    continue
                hop2 = self.index.one_hop(bridge)
                if terms:
                    hop2 = sorted(
                        hop2,
                        key=lambda item: -_fact_query_fit(self.index.facts.get(item[0]) or {}, terms),
                    )
                for fid2, side2 in hop2[:BRIDGE_TOP_FACTS]:
                    if fid2 == fid1 or self.index.facts.get(fid2) is None:
                        continue
                    paths.append((fid1, fid2, bridge, side1, side2, anchor_score, 2))
                    if len(paths) >= MAX_PATHS:
                        self.last_bridge_rejected = bridge_rejected
                        return paths
        self.last_bridge_rejected = bridge_rejected
        return paths

    # ------------------------------------------------------------------
    def _fact_row(self, fact: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "s": fact.get("s", ""),
            "p": fact.get("p", ""),
            "o": fact.get("o", ""),
            "qualifiers": fact.get("qualifiers") or {},
            "evidence_text": " ".join((fact.get("evidence_texts") or [])[:2]),
        }

    def retrieve(self, plan: Dict[str, Any], *, top_k: int = 10) -> List[Dict[str, Any]]:
        log_section(self.verbose, "STEP-06 PATH", "实体锚定受限多跳路径检索")
        profile = profile_for_plan(plan)
        anchors = self._link_anchors(plan, profile)
        log(
            self.verbose, "INFO", "STEP-06 PATH", "锚点链接完成",
            anchors=len(anchors), top=list(anchors)[:6],
            sources=self.last_anchor_sources,
        )
        if not anchors:
            return []

        paths = self._enumerate_paths(anchors, plan)
        log(
            self.verbose, "INFO", "STEP-06 PATH", "路径枚举完成",
            paths=len(paths), bridge_rejected=self.last_bridge_rejected,
        )

        relation_terms = [compact_text(x) for x in (plan.get("relation_hints") or []) if compact_text(x)]
        slot_cache: Dict[int, float] = {}

        def slot_score(fid: int) -> float:
            if fid not in slot_cache:
                fact = self.index.facts[fid]
                slot_cache[fid] = float(score_fact_slots(self._fact_row(fact), plan)["slot_score"])
            return slot_cache[fid]

        scored: Dict[str, Tuple[float, Dict[str, Any], List[int], List[str]]] = {}
        for fid1, fid2, bridge, side1, side2, anchor_score, hop in paths:
            fact1 = self.index.facts[fid1]
            rel1 = _relation_match(fact1.get("p", ""), relation_terms)
            s1 = slot_score(fid1)
            if fid2 is None:
                score = rel1 * s1
                used_facts = [fid1]
                used_entities = [bridge]
            else:
                fact2 = self.index.facts[fid2]
                rel2 = _relation_match(fact2.get("p", ""), relation_terms)
                s2 = slot_score(fid2)
                score = (
                    _geomean(rel1, rel2)
                    * _geomean(s1, s2)
                    * max(0.05, self.index.idf(bridge))
                    * _direction(side1, side2)
                )
                used_facts = [fid1, fid2]
                used_entities = [bridge]
            score *= (0.5 + 0.5 * float(anchor_score))

            for fid in used_facts:
                source = self.index.facts[fid]
                for ev_uid in source.get("evidence_uids") or []:
                    current = scored.get(ev_uid)
                    if current is None or score > current[0]:
                        scored[ev_uid] = (score, source, used_facts, used_entities)

        candidates: List[Dict[str, Any]] = []
        for ev_uid, (score, source, used_facts, used_entities) in scored.items():
            evidence_texts = source.get("evidence_texts") or []
            chunk_uids = source.get("chunk_uids") or []
            candidates.append(make_candidate(
                evidence_uid=ev_uid,
                evidence_text=evidence_texts[0] if evidence_texts else "",
                source_view=VIEW_PATH,
                view_score=round(min(1.0, max(0.0, score)), 6),
                doc_id=None,
                chunk_uid=chunk_uids[0] if chunk_uids else "",
                matched_facts=[{
                    "fact_id": fid,
                    "s": self.index.facts[fid].get("s"),
                    "p": self.index.facts[fid].get("p"),
                    "o": self.index.facts[fid].get("o"),
                    "qualifiers": self.index.facts[fid].get("qualifiers") or {},
                } for fid in used_facts],
                matched_routes=["entity_anchored_path"],
                reasons=[f"path_score={score:.4f}", f"bridge={used_entities[0] if used_entities else ''}"],
                extra={
                    "matched_fact_ids": used_facts,
                    "path_entities": used_entities,
                    "path_hops": len(used_facts),
                },
            ))
        candidates.sort(key=lambda item: float(item.get("view_score", 0.0)), reverse=True)
        log(self.verbose, "OK", "STEP-06 PATH", "路径视图检索完成", anchors=len(anchors), paths=len(paths), evidences=len(candidates), returned=min(len(candidates), top_k))
        return candidates[:top_k]


class PathVerifier:
    """路径一致性验证器（第三视图的新定位）。

    与 :class:`PathViewRetriever` 的区别：它**不负责找答案**，只回答
    「这条已检出的证据，能否由问句锚点经 ≤2 跳合法路径到达」。
    因此不受 P 视图候选池偏小（天花板 ~0.60）的限制，也不会与 K 争抢召回。

    打分：``path_score = 0.6 × 跳数分 + 0.4 × 槽位匹配分``，其中
    1 跳（候选 fact 直接挂在锚点上）0.85、2 跳（经一个合法桥接实体）0.60、
    不可达 0.0。最终按 ``(1-α)·原分归一 + α·path_score`` 重排。
    """

    def __init__(self, retriever: Optional[PathViewRetriever] = None, *, verbose: bool = False):
        self.retriever = retriever if retriever is not None else PathViewRetriever(verbose=verbose)
        self.index = self.retriever.index
        self._evidence_to_facts: Dict[str, List[int]] = defaultdict(list)
        for fact_id, fact in self.index.facts.items():
            for ev in (fact.get("evidence_uids") or []):
                self._evidence_to_facts[str(ev)].append(int(fact_id))

    # ------------------------------------------------------------------
    def _anchor_neighbourhood(self, plan: Dict[str, Any]) -> Tuple[Set[str], Set[str]]:
        """返回（锚点实体集合, 锚点 1 跳可达的桥接实体集合）。"""
        profile = profile_for_plan(plan)
        anchors = self.retriever._link_anchors(plan, profile)
        anchor_set = set(anchors)
        bridges: Set[str] = set()
        for name in anchor_set:
            for fact_id, side in self.index.one_hop(name):
                fact = self.index.facts.get(fact_id) or {}
                other = self.index.other_entity(fact, side)
                if other:
                    bridges.add(other)
        return anchor_set, bridges

    def _hop_of_fact(self, fact: Dict[str, Any], anchor_set: Set[str], bridges: Set[str]) -> Optional[int]:
        entities = {
            compact_text(fact.get("s_entity")),
            compact_text(fact.get("o_entity")),
        } - {""}
        if not entities:
            return None
        if entities & anchor_set:
            return 1
        crossing = entities & bridges
        if not crossing:
            return None
        if BRIDGE_ELIGIBLE and not any(_is_bridge_eligible(name) for name in crossing):
            return None
        return 2

    def _path_score(self, fact: Dict[str, Any], hop: int, plan: Dict[str, Any]) -> float:
        try:
            slot = float(score_fact_slots(self.retriever._fact_row(fact), plan)["slot_score"])
        except Exception:
            slot = 0.0
        return 0.6 * _VERIFY_HOP_SCORE.get(hop, 0.0) + 0.4 * slot

    # ------------------------------------------------------------------
    def verify(self, plan: Dict[str, Any], candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """对融合后的候选做路径一致性重排；候选为空或无可达路径时原样返回。"""
        if not candidates or VERIFY_POOL <= 0:
            return candidates
        anchor_set, bridges = self._anchor_neighbourhood(plan)
        if not anchor_set:
            return candidates

        pool = [dict(item) for item in candidates[:VERIFY_POOL]]
        tail = list(candidates[VERIFY_POOL:])

        for item in pool:
            fact_ids: List[int] = []
            for fid in (item.get("matched_fact_ids") or []):
                try:
                    fact_ids.append(int(fid))
                except (TypeError, ValueError):
                    continue
            if not fact_ids:
                for ev in _candidate_evidence_uids(item):
                    fact_ids.extend(self._evidence_to_facts.get(str(ev), ())[:4])
            best_hop: Optional[int] = None
            best_score = 0.0
            for fact_id in fact_ids[:8]:
                fact = self.index.facts.get(int(fact_id))
                if not fact:
                    continue
                hop = self._hop_of_fact(fact, anchor_set, bridges)
                if hop is None:
                    continue
                score = self._path_score(fact, hop, plan)
                if best_hop is None or hop < best_hop or score > best_score:
                    best_hop = hop if best_hop is None else min(best_hop, hop)
                    best_score = max(best_score, score)
            item["path_verify_hop"] = best_hop
            item["path_verify_score"] = round(best_score, 6)

        if VERIFY_MODE == "bonus":
            for item in pool:
                base = float(item.get("final_score") or 0.0)
                hop = item.get("path_verify_hop")
                bonus = 1.0 if hop == 1 else 0.0
                item["final_score"] = round(base * (1.0 + VERIFY_BETA * bonus), 6)
            merged = pool + tail
            merged.sort(key=lambda x: x.get("final_score", 0.0), reverse=True)
        elif VERIFY_MODE == "mul":
            # 保序乘法式微调：不改变原始分数的量纲，只用路径分做小幅乘性修正，
            # 避免 min-max 归一把一个弱信号放大成主排序键。
            for item in pool:
                base = float(item.get("final_score") or 0.0)
                path_score = float(item.get("path_verify_score") or 0.0)
                item["final_score"] = round(
                    base * (1.0 + VERIFY_BETA * (path_score - VERIFY_NEUTRAL)), 6)
            merged = pool + tail
            merged.sort(key=lambda x: x.get("final_score", 0.0), reverse=True)
        else:
            raw = [float(item.get("final_score") or 0.0) for item in pool]
            low, high = min(raw), max(raw)
            span = (high - low) or 1.0
            for item, value in zip(pool, raw):
                normalized = (value - low) / span
                item["final_score"] = round(
                    (1.0 - VERIFY_ALPHA) * normalized + VERIFY_ALPHA * float(item["path_verify_score"]), 6)
            merged = pool + tail
            merged.sort(key=lambda x: x.get("final_score", 0.0), reverse=True)

        for rank, item in enumerate(merged, 1):
            item["rank"] = rank
        return merged


__all__ = ["PathIndex", "PathViewRetriever", "PathVerifier", "runtime_params"]
