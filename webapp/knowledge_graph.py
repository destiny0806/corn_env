#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only, evidence-linked knowledge graph access for the web demo.

The graph is built from the versioned v30 facts and evidence files.  It does
not write to Neo4j or any source file.  Large collections are indexed lazily
and every public query is bounded so a browser never receives the full graph.
"""
from __future__ import annotations

import json
import re
import threading
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


class GraphUnavailable(RuntimeError):
    """Raised when the configured graph files are unavailable."""


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _norm(value: Any) -> str:
    return re.sub(r"\s+", "", _clean_text(value)).casefold()


def _clip(value: Any, limit: int = 360) -> str:
    text = _clean_text(value)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _page_label(start: Any, end: Any) -> str:
    start_value = _as_int(start)
    end_value = _as_int(end)
    if start_value <= 0 or end_value < start_value:
        return ""
    if start_value == end_value:
        return f"第 {start_value} 页"
    return f"第 {start_value}–{end_value} 页"


def _entity_type(entity: str) -> str:
    value = _clean_text(entity)
    if not value:
        return "实体"
    if any(token in value for token in ("锈菌", "柄锈", "病原", "真菌", "细菌", "病毒")):
        return "病原"
    if "病" in value or "锈" in value:
        return "病害"
    if any(token in value for token in ("药剂", "唑", "醇", "霉素", "菌灵", "乳油", "悬浮剂", "可湿性粉")):
        return "药剂"
    if any(token in value for token in ("省", "市", "县", "区", "镇", "村", "地区", "国家")):
        return "地区"
    if any(token in value for token in ("品种", "自交系", "杂交种", "杂交组合", "品系")):
        return "品种"
    if any(token in value for token in ("期", "生育阶段", "叶龄")):
        return "时期"
    if any(token in value for token in ("产量", "抗性", "病级", "病情", "指数", "率", "含量", "品质")):
        return "性状"
    return "实体"


@dataclass(slots=True)
class _Fact:
    fact_id: int
    subject: str
    predicate: str
    object: str
    qualifiers: Dict[str, str]
    evidence_uids: Tuple[str, ...]
    doc_ids: Tuple[int, ...]
    evidence_texts: Tuple[str, ...]
    source_count: int


class KnowledgeGraphStore:
    """Lazy, thread-safe graph index over ``11_facts.jsonl``."""

    def __init__(self, dataset_dir: Path | str):
        self.dataset_dir = Path(dataset_dir).expanduser()
        self._lock = threading.RLock()
        self._ready = False
        self._documents: Dict[int, Dict[str, Any]] = {}
        self._evidence: Dict[str, Dict[str, Any]] = {}
        self._facts: List[_Fact] = []
        self._adjacency: Dict[str, List[int]] = defaultdict(list)
        self._nodes: Dict[str, Dict[str, Any]] = {}
        self._predicates: Counter[str] = Counter()
        self._summary: Dict[str, Any] = {}

    def _path(self, name: str) -> Path:
        return self.dataset_dir / name

    def _ensure_files(self) -> None:
        required = ("01_documents.json", "06_evidence.jsonl", "11_facts.jsonl")
        if not self.dataset_dir.is_dir():
            raise GraphUnavailable("图谱数据目录未配置")
        missing = [name for name in required if not self._path(name).is_file()]
        if missing:
            raise GraphUnavailable("图谱数据文件不完整：" + "、".join(missing))

    def _iter_jsonl(self, path: Path) -> Iterable[Dict[str, Any]]:
        with path.open("rb") as handle:
            while True:
                raw = handle.readline()
                if not raw:
                    break
                if not raw.strip():
                    continue
                try:
                    row = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if isinstance(row, dict):
                    yield row

    def _load_documents(self) -> None:
        rows = json.loads(self._path("01_documents.json").read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise GraphUnavailable("文献登记文件格式不正确")
        for raw in rows:
            if not isinstance(raw, dict):
                continue
            doc_id = _as_int(raw.get("doc_id"), -1)
            if doc_id < 0:
                continue
            title = _clean_text(raw.get("doc_title"))
            source_name = _clean_text(raw.get("source_name"))
            source_stem = re.sub(r"\.[A-Za-z0-9]{1,8}$", "", source_name)
            if len(re.sub(r"\s+", "", title)) < 4:
                title = source_stem or title or f"文献 {doc_id}"
            self._documents[doc_id] = {
                "doc_id": doc_id,
                "title": title,
                "source_name": source_name,
            }

    def _load_evidence(self) -> None:
        fields = (
            "doc_id",
            "chunk_uid",
            "keypoint_uid",
            "text",
            "pdf_page_start",
            "pdf_page_end",
            "pdf_pages",
            "pdf_page_exact",
        )
        for row in self._iter_jsonl(self._path("06_evidence.jsonl")):
            evidence_uid = _clean_text(row.get("evidence_uid"))
            if not evidence_uid:
                continue
            self._evidence[evidence_uid] = {field: row.get(field) for field in fields}

    @staticmethod
    def _qualifiers(raw: Any) -> Dict[str, str]:
        if not isinstance(raw, dict):
            return {}
        result: Dict[str, str] = {}
        for key, value in raw.items():
            text = _clean_text(value)
            if text:
                result[_clean_text(key)] = text
        return result

    @staticmethod
    def _string_tuple(value: Any) -> Tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            return ()
        return tuple(text for text in (_clean_text(item) for item in value) if text)

    @staticmethod
    def _int_tuple(value: Any) -> Tuple[int, ...]:
        if not isinstance(value, (list, tuple)):
            return ()
        result: List[int] = []
        seen = set()
        for item in value:
            number = _as_int(item, -1)
            if number >= 0 and number not in seen:
                seen.add(number)
                result.append(number)
        return tuple(result)

    def _touch_node(self, entity: str, fact: _Fact) -> str:
        key = _norm(entity)
        node = self._nodes.get(key)
        if node is None:
            node = {
                "name": entity,
                "degree": 0,
                "predicates": set(),
                "doc_ids": set(),
            }
            self._nodes[key] = node
        elif len(entity) < len(node["name"]):
            node["name"] = entity
        node["degree"] += 1
        node["predicates"].add(fact.predicate)
        node["doc_ids"].update(fact.doc_ids)
        return key

    def _load_facts(self) -> None:
        for ordinal, row in enumerate(self._iter_jsonl(self._path("11_facts.jsonl")), start=1):
            subject = _clean_text(row.get("s"))
            predicate = _clean_text(row.get("p"))
            obj = _clean_text(row.get("o"))
            if not subject or not predicate or not obj:
                continue
            fact = _Fact(
                fact_id=_as_int(row.get("fact_id"), ordinal),
                subject=subject,
                predicate=predicate,
                object=obj,
                qualifiers=self._qualifiers(row.get("qualifiers")),
                evidence_uids=self._string_tuple(row.get("source_evidence_uids")),
                doc_ids=self._int_tuple(row.get("source_doc_ids")),
                evidence_texts=self._string_tuple(row.get("evidence_texts")),
                source_count=max(1, _as_int(row.get("source_count"), 1)),
            )
            index = len(self._facts)
            self._facts.append(fact)
            subject_key = self._touch_node(subject, fact)
            object_key = self._touch_node(obj, fact)
            self._adjacency[subject_key].append(index)
            if object_key != subject_key:
                self._adjacency[object_key].append(index)
            self._predicates[predicate] += 1

    def _ensure_index(self) -> None:
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            self._ensure_files()
            self._documents.clear()
            self._evidence.clear()
            self._facts.clear()
            self._adjacency.clear()
            self._nodes.clear()
            self._predicates.clear()
            self._load_documents()
            self._load_evidence()
            self._load_facts()
            preferred = "玉米南方锈病"
            default_key = _norm(preferred)
            if default_key not in self._nodes:
                default_key = next(iter(self._nodes), "")
            self._summary = {
                "ok": True,
                "dataset": self.dataset_dir.name,
                "documents": len(self._documents),
                "entities": len(self._nodes),
                "predicates": len(self._predicates),
                "facts": len(self._facts),
                "evidence": len(self._evidence),
                "default_entity": self._nodes.get(default_key, {}).get("name", ""),
                "top_entities": [
                    {
                        "entity": self._nodes[key]["name"],
                        "type": _entity_type(self._nodes[key]["name"]),
                        "degree": self._nodes[key]["degree"],
                        "predicate_count": len(self._nodes[key]["predicates"]),
                        "doc_count": len(self._nodes[key]["doc_ids"]),
                    }
                    for key, _degree in Counter(
                        {key: node["degree"] for key, node in self._nodes.items()}
                    ).most_common(8)
                ],
                "top_predicates": [
                    {"predicate": predicate, "count": count}
                    for predicate, count in self._predicates.most_common(8)
                ],
            }
            self._ready = True

    def summary(self) -> Dict[str, Any]:
        self._ensure_index()
        return dict(self._summary)

    def overview(
        self,
        *,
        max_edges: int = 320,
        include_internal: bool = False,
    ) -> Dict[str, Any]:
        """Return a bounded multi-hub thumbnail of the whole graph."""
        self._ensure_index()
        max_edges = max(40, min(int(max_edges), 420))

        quotas = {
            "病害": 8,
            "病原": 5,
            "药剂": 7,
            "地区": 7,
            "品种": 5,
            "时期": 4,
            "性状": 5,
            "实体": 6,
        }
        by_type: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
        for key, node in self._nodes.items():
            by_type[_entity_type(node["name"])].append((node["degree"], key))

        seeds: List[str] = []
        seeded = set()
        for entity_type, quota in quotas.items():
            for _degree, key in sorted(by_type.get(entity_type, []), reverse=True)[:quota]:
                if key not in seeded:
                    seeded.add(key)
                    seeds.append(key)

        selected: List[Dict[str, Any]] = []
        selected_keys = set()
        node_keys = set(seeds)
        for seed_key in seeds:
            for group in self._relation_groups(self._fact_indices(seed_key))[:10]:
                group_key = (
                    group["subject_id"],
                    _norm(group["predicate"]),
                    group["object_id"],
                )
                if group_key in selected_keys:
                    continue
                selected_keys.add(group_key)
                selected.append(group)
                node_keys.add(group["subject_id"])
                node_keys.add(group["object_id"])
                if len(selected) >= max_edges:
                    break
            if len(selected) >= max_edges:
                break

        ordered_node_keys = sorted(
            node_keys,
            key=lambda key: (-self._nodes[key]["degree"], self._nodes[key]["name"]),
        )
        nodes = [
            self._public_node(key, hop=1, center=False)
            for key in ordered_node_keys
        ]

        edges = []
        for position, group in enumerate(selected):
            payload = self._relation_payload(
                group,
                center_key=group["subject_id"],
                include_internal=include_internal,
            )
            payload["id"] = f"overview-edge-{position + 1}"
            payload["source"] = group["subject_id"]
            payload["target"] = group["object_id"]
            edges.append(payload)

        return {
            "ok": True,
            "overview": True,
            "depth": 0,
            "entity": {
                "id": "__overview__",
                "label": "全库知识图谱",
                "type": "图谱",
                "degree": len(self._facts),
                "predicate_count": len(self._predicates),
                "doc_count": len(self._documents),
                "hop": 0,
                "center": False,
            },
            "graph": {
                "nodes": nodes,
                "edges": edges,
                "truncated": len(edges) < len(self._facts),
            },
            "stats": {
                "overview_nodes": len(nodes),
                "overview_edges": len(edges),
                "total_entities": len(self._nodes),
                "total_facts": len(self._facts),
                "total_documents": len(self._documents),
                "total_evidence": len(self._evidence),
            },
        }

    def _public_node(self, key: str, *, hop: int = 0, center: bool = False) -> Dict[str, Any]:
        node = self._nodes.get(key) or {
            "name": key,
            "degree": 0,
            "predicates": set(),
            "doc_ids": set(),
        }
        return {
            "id": key,
            "label": node["name"],
            "type": _entity_type(node["name"]),
            "degree": node["degree"],
            "predicate_count": len(node["predicates"]),
            "doc_count": len(node["doc_ids"]),
            "hop": hop,
            "center": center,
        }

    def _evidence_sources(
        self,
        fact: _Fact,
        evidence_uids: Sequence[str],
        *,
        include_internal: bool,
    ) -> List[Dict[str, Any]]:
        sources: List[Dict[str, Any]] = []
        used_texts = set()
        for evidence_uid in evidence_uids[:3]:
            evidence = self._evidence.get(evidence_uid)
            if not evidence:
                continue
            text = _clip(evidence.get("text"))
            if not text:
                continue
            doc_id = _as_int(evidence.get("doc_id"), -1)
            document = self._documents.get(doc_id) or {}
            source = {
                "text": text,
                "doc_title": document.get("title") or f"文献 {doc_id}",
                "page_label": _page_label(
                    evidence.get("pdf_page_start"), evidence.get("pdf_page_end")
                ),
                "pdf_page_start": _as_int(evidence.get("pdf_page_start")),
                "pdf_page_end": _as_int(evidence.get("pdf_page_end")),
            }
            if include_internal:
                source.update(
                    {
                        "evidence_uid": evidence_uid,
                        "chunk_uid": _clean_text(evidence.get("chunk_uid")),
                        "keypoint_uid": _clean_text(evidence.get("keypoint_uid")),
                        "doc_id": doc_id,
                    }
                )
            sources.append(source)
            used_texts.add(text)
        if not sources:
            doc_id = fact.doc_ids[0] if fact.doc_ids else -1
            document = self._documents.get(doc_id) or {}
            for text in fact.evidence_texts[:2]:
                clipped = _clip(text)
                if not clipped or clipped in used_texts:
                    continue
                source = {
                    "text": clipped,
                    "doc_title": document.get("title") or f"文献 {doc_id}",
                    "page_label": "",
                    "pdf_page_start": 0,
                    "pdf_page_end": 0,
                }
                if include_internal:
                    source["doc_id"] = doc_id
                sources.append(source)
                used_texts.add(clipped)
        return sources[:2]

    @staticmethod
    def _merge_unique(values: Iterable[str]) -> Tuple[str, ...]:
        seen = set()
        result: List[str] = []
        for value in values:
            if value and value not in seen:
                seen.add(value)
                result.append(value)
        return tuple(result)

    def _relation_groups(
        self,
        indices: Iterable[int],
        *,
        predicate: str = "",
    ) -> List[Dict[str, Any]]:
        predicate_key = _norm(predicate)
        groups: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for index in indices:
            fact = self._facts[index]
            if predicate_key and predicate_key not in _norm(fact.predicate):
                continue
            key = (_norm(fact.subject), _norm(fact.predicate), _norm(fact.object))
            group = groups.get(key)
            if group is None:
                group = {
                    "subject": fact.subject,
                    "predicate": fact.predicate,
                    "object": fact.object,
                    "subject_id": key[0],
                    "object_id": key[2],
                    "facts": [],
                }
                groups[key] = group
            group["facts"].append(fact)
        result = list(groups.values())
        for group in result:
            facts: List[_Fact] = group["facts"]
            group["source_count"] = max((fact.source_count for fact in facts), default=1)
            group["evidence_uids"] = self._merge_unique(
                uid for fact in facts for uid in fact.evidence_uids
            )
            group["evidence_count"] = len(group["evidence_uids"])
        result.sort(
            key=lambda item: (
                -int(item["evidence_count"]),
                -int(item["source_count"]),
                len(str(item["predicate"])),
                str(item["subject"]),
                str(item["object"]),
            )
        )
        return result

    def _relation_payload(
        self,
        group: Dict[str, Any],
        *,
        center_key: str,
        include_internal: bool,
    ) -> Dict[str, Any]:
        facts: List[_Fact] = group["facts"]
        primary = facts[0]
        payload: Dict[str, Any] = {
            "subject": group["subject"],
            "subject_id": group["subject_id"],
            "predicate": group["predicate"],
            "object": group["object"],
            "object_id": group["object_id"],
            "direction": "outgoing" if group["subject_id"] == center_key else "incoming",
            "evidence_count": group["evidence_count"],
            "source_count": group["source_count"],
            "sources": self._evidence_sources(
                primary,
                group["evidence_uids"],
                include_internal=include_internal,
            ),
        }
        if primary.qualifiers:
            payload["qualifiers"] = primary.qualifiers
        if include_internal:
            payload["fact_id"] = primary.fact_id
            payload["fact_ids"] = [fact.fact_id for fact in facts]
        return payload

    def _resolve_key(self, entity: str) -> str:
        key = _norm(entity)
        if key in self._nodes:
            return key
        needle = key
        candidates = [
            (node_key, node)
            for node_key, node in self._nodes.items()
            if needle and (needle in node_key or node_key in needle)
        ]
        if not candidates:
            raise KeyError(entity)
        candidates.sort(key=lambda item: (len(item[0]), -item[1]["degree"]))
        return candidates[0][0]

    def _fact_indices(self, key: str) -> List[int]:
        return self._adjacency.get(key, [])

    def search(self, query: str, *, limit: int = 12) -> Dict[str, Any]:
        self._ensure_index()
        needle = _norm(query)
        limit = max(1, min(int(limit), 30))
        ranked: List[Tuple[int, int, str, Dict[str, Any]]] = []
        matched = 0
        for key, node in self._nodes.items():
            label = _norm(node["name"])
            if not needle:
                score = 3
            elif label == needle or key == needle:
                score = 0
            elif label.startswith(needle) or key.startswith(needle):
                score = 1
            elif needle in label or needle in key:
                score = 2
            else:
                continue
            matched += 1
            ranked.append((score, -node["degree"], key, node))
        ranked.sort(key=lambda item: item[:3])
        items = []
        for _score, _degree, key, node in ranked[:limit]:
            items.append(
                {
                    "entity": node["name"],
                    "type": _entity_type(node["name"]),
                    "degree": node["degree"],
                    "predicate_count": len(node["predicates"]),
                    "doc_count": len(node["doc_ids"]),
                }
            )
        return {
            "ok": True,
            "query": _clean_text(query),
            "items": items,
            "total": matched,
            "truncated": matched > limit,
        }

    def node(self, entity: str, *, include_internal: bool = False) -> Dict[str, Any]:
        self._ensure_index()
        key = self._resolve_key(entity)
        node = self._public_node(key, center=True)
        groups = self._relation_groups(self._fact_indices(key))
        relations = [
            self._relation_payload(group, center_key=key, include_internal=include_internal)
            for group in groups[:5]
        ]
        node["relations_total"] = len(groups)
        node["relations"] = relations
        return {"ok": True, "entity": node}

    def neighbors(
        self,
        entity: str,
        *,
        depth: int = 1,
        predicate: str = "",
        limit: int = 72,
        include_internal: bool = False,
    ) -> Dict[str, Any]:
        self._ensure_index()
        key = self._resolve_key(entity)
        center = self._nodes[key]
        depth = 1 if int(depth) <= 1 else 2
        limit = max(6, min(int(limit), 160))
        center_groups = self._relation_groups(
            self._fact_indices(key), predicate=predicate
        )
        selected = list(center_groups[:limit])
        selected_keys = {
            (
                group["subject_id"],
                _norm(group["predicate"]),
                group["object_id"],
            )
            for group in selected
        }
        hop_by_node: Dict[str, int] = {key: 0}
        frontier: List[str] = []
        for group in center_groups[:limit]:
            for endpoint in (group["subject_id"], group["object_id"]):
                if endpoint != key and endpoint not in hop_by_node:
                    hop_by_node[endpoint] = 1
                    frontier.append(endpoint)
        truncated = len(center_groups) > len(selected)
        if depth == 2:
            for frontier_key in frontier:
                if len(selected) >= limit:
                    truncated = True
                    break
                for group in self._relation_groups(
                    self._fact_indices(frontier_key), predicate=predicate
                ):
                    group_key = (
                        group["subject_id"],
                        _norm(group["predicate"]),
                        group["object_id"],
                    )
                    if group_key in selected_keys:
                        continue
                    selected_keys.add(group_key)
                    selected.append(group)
                    for endpoint in (group["subject_id"], group["object_id"]):
                        if endpoint not in hop_by_node:
                            hop_by_node[endpoint] = 2
                    if len(selected) >= limit:
                        truncated = True
                        break

        node_keys: List[str] = [key]
        for group in selected:
            for endpoint in (group["subject_id"], group["object_id"]):
                if endpoint not in hop_by_node:
                    hop_by_node[endpoint] = 1 if endpoint in frontier else 2
                if endpoint not in node_keys:
                    node_keys.append(endpoint)
        nodes = [
            self._public_node(
                node_key,
                hop=hop_by_node.get(node_key, 1),
                center=node_key == key,
            )
            for node_key in node_keys[:limit + 1]
        ]
        edges = []
        for position, group in enumerate(selected):
            payload = self._relation_payload(
                group, center_key=key, include_internal=include_internal
            )
            payload["id"] = f"edge-{position + 1}"
            payload["source"] = group["subject_id"]
            payload["target"] = group["object_id"]
            edges.append(payload)
        relations = [
            self._relation_payload(
                group, center_key=key, include_internal=include_internal
            )
            for group in center_groups[: min(8, limit)]
        ]
        return {
            "ok": True,
            "entity": self._public_node(key, center=True),
            "depth": depth,
            "predicate": _clean_text(predicate),
            "graph": {
                "nodes": nodes,
                "edges": edges,
                "truncated": truncated or len(center_groups) > len(relations),
            },
            "relations": relations,
            "stats": {
                "center_degree": center["degree"],
                "center_predicates": len(center["predicates"]),
                "center_documents": len(center["doc_ids"]),
                "relations_total": len(center_groups),
                "edges_returned": len(edges),
            },
        }

    def query_relations(
        self,
        *,
        subject: str = "",
        predicate: str = "",
        object_name: str = "",
        limit: int = 20,
        include_internal: bool = True,
    ) -> Dict[str, Any]:
        self._ensure_index()
        subject_key = _norm(subject)
        predicate_key = _norm(predicate)
        object_key = _norm(object_name)
        if not (subject_key or predicate_key or object_key):
            raise ValueError("至少提供一个关系查询条件")
        limit = max(1, min(int(limit), 50))
        groups: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for fact in self._facts:
            candidate_subject = _norm(fact.subject)
            candidate_predicate = _norm(fact.predicate)
            candidate_object = _norm(fact.object)
            if subject_key and subject_key not in candidate_subject:
                continue
            if predicate_key and predicate_key not in candidate_predicate:
                continue
            if object_key and object_key not in candidate_object:
                continue
            group_key = (candidate_subject, candidate_predicate, candidate_object)
            group = groups.get(group_key)
            if group is None:
                group = {
                    "subject": fact.subject,
                    "predicate": fact.predicate,
                    "object": fact.object,
                    "subject_id": candidate_subject,
                    "object_id": candidate_object,
                    "facts": [],
                    "match_score": 0,
                }
                if subject_key:
                    group["match_score"] += (
                        0 if candidate_subject == subject_key
                        else 1 if candidate_subject.startswith(subject_key)
                        else 2
                    )
                if predicate_key:
                    group["match_score"] += (
                        0 if candidate_predicate == predicate_key
                        else 1 if candidate_predicate.startswith(predicate_key)
                        else 2
                    )
                if object_key:
                    group["match_score"] += (
                        0 if candidate_object == object_key
                        else 1 if candidate_object.startswith(object_key)
                        else 2
                    )
                groups[group_key] = group
            group["facts"].append(fact)
        total_groups = len(groups)
        ordered_groups = list(groups.values())
        for group in ordered_groups:
            facts: List[_Fact] = group["facts"]
            group["evidence_uids"] = self._merge_unique(
                uid for fact in facts for uid in fact.evidence_uids
            )
            group["evidence_count"] = len(group["evidence_uids"])
            group["source_count"] = max((fact.source_count for fact in facts), default=1)
        ordered_groups.sort(
            key=lambda item: (
                int(item["match_score"]),
                -int(item["evidence_count"]),
                -int(item["source_count"]),
                str(item["predicate"]),
                str(item["subject"]),
                str(item["object"]),
            )
        )
        results = []
        for group in ordered_groups[:limit]:
            results.append(
                self._relation_payload(
                    group,
                    center_key=group["subject_id"],
                    include_internal=include_internal,
                )
            )
        return {
            "ok": True,
            "query": {
                "subject": _clean_text(subject),
                "predicate": _clean_text(predicate),
                "object": _clean_text(object_name),
            },
            "relations": results,
            "total": total_groups,
            "truncated": total_groups > limit,
        }

    def path(
        self,
        source: str,
        target: str,
        *,
        max_hops: int = 3,
        include_internal: bool = True,
    ) -> Dict[str, Any]:
        self._ensure_index()
        source_key = self._resolve_key(source)
        target_key = self._resolve_key(target)
        max_hops = max(1, min(int(max_hops), 4))
        if source_key == target_key:
            return {
                "ok": True,
                "found": True,
                "hops": 0,
                "nodes": [self._public_node(source_key, center=True)],
                "edges": [],
                "truncated": False,
            }
        queue = deque([source_key])
        parent: Dict[str, Tuple[str, int]] = {}
        depth_by_key: Dict[str, int] = {source_key: 0}
        visited_cap = 20000
        per_node_expansions = 240
        truncated = False
        found = False
        while queue and not found:
            current = queue.popleft()
            current_depth = depth_by_key[current]
            if current_depth >= max_hops:
                continue
            expansions = 0
            for index in self._fact_indices(current):
                fact = self._facts[index]
                current_norm = _norm(fact.subject)
                next_key = _norm(fact.object) if current_norm == current else _norm(fact.subject)
                if not next_key or next_key == current or next_key in depth_by_key:
                    continue
                parent[next_key] = (current, index)
                depth_by_key[next_key] = current_depth + 1
                if next_key == target_key:
                    found = True
                    break
                if len(depth_by_key) >= visited_cap:
                    truncated = True
                    break
                expansions += 1
                if expansions >= per_node_expansions:
                    truncated = True
                    break
                queue.append(next_key)
            if len(depth_by_key) >= visited_cap:
                truncated = True
                break
        if not found:
            return {
                "ok": True,
                "found": False,
                "hops": None,
                "nodes": [],
                "edges": [],
                "truncated": truncated,
            }
        chain: List[Tuple[str, int]] = []
        cursor = target_key
        while cursor != source_key:
            previous, fact_index = parent[cursor]
            chain.append((cursor, fact_index))
            cursor = previous
        chain.reverse()
        node_keys = [source_key]
        edges = []
        for position, (node_key, fact_index) in enumerate(chain, start=1):
            node_keys.append(node_key)
            fact = self._facts[fact_index]
            group = {
                "subject": fact.subject,
                "predicate": fact.predicate,
                "object": fact.object,
                "subject_id": _norm(fact.subject),
                "object_id": _norm(fact.object),
                "facts": [fact],
                "source_count": fact.source_count,
                "evidence_uids": fact.evidence_uids,
                "evidence_count": len(fact.evidence_uids),
            }
            payload = self._relation_payload(
                group, center_key=_norm(fact.subject), include_internal=include_internal
            )
            payload["id"] = f"path-edge-{position}"
            payload["source"] = _norm(fact.subject)
            payload["target"] = _norm(fact.object)
            edges.append(payload)
        return {
            "ok": True,
            "found": True,
            "hops": len(edges),
            "nodes": [self._public_node(key) for key in node_keys],
            "edges": edges,
            "truncated": truncated,
        }
