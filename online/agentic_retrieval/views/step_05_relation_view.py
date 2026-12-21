from __future__ import annotations

import re
import time
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from kg_clean import config as cfg
from kg_clean.embedding import BGEEncoder

from ..candidate_merging import deduplicate_candidates_by_text
from ..domain_profiles import profile_for_plan
from ..log_utils import log, log_section, preview
from ..step_00_schemas import (
    loose_contains,
    VIEW_RELATION,
    compact_text,
    make_candidate,
    norm_for_match,
    unique_keep_order,
)
from .slot_matching import high_value_query_terms, score_fact_slots


# 关系族词表已迁至领域 profile（domain_profiles.AGRI_PROFILE.relation_families）。


def _contains_either(left: Any, right: Any) -> bool:
    """宽松包含判定（委托 step_00_schemas.loose_contains）。"""
    return loose_contains(left, right)


# 英文谓词的书写形态：图里存的是自然语言（"directed by"），LLM 常给 snake_case
# （"directed_by"）。Cypher 侧用的是原样 CONTAINS，不做空白归一，所以必须把两种形态
# 都交给它。中文词既无下划线也无空格，展开后原样返回，农业路径不受影响。
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")


def ascii_form_variants(term: Any) -> List[str]:
    """展开英文词的书写形态：``directed_by`` <-> ``directed by``。"""
    text = compact_text(term)
    if not text:
        return []
    if not _ASCII_LETTER_RE.search(text):
        return [text]
    candidates = [text]
    if "_" in text:
        candidates.append(text.replace("_", " "))
    elif " " in text:
        candidates.append(text.replace(" ", "_"))
    out: List[str] = []
    for value in candidates:
        value = compact_text(value)
        if value and value not in out:
            out.append(value)
    return out


# relation_view 候选门控子句。strict 与改造前逐字一致（农业路径不变）；
# recall 面向公共多跳：锚点/谓词/关系词命中任一即入选，精度交给 coarse_score 与细排。
_RELATION_GATE_CLAUSES = {
    "strict": (
        "($anchor_count = 0 OR anchor_hits > 0)\n"
        "      AND (\n"
        "        ($relation_count > 0 AND (predicate_hits > 0 OR relation_hits > 0))\n"
        "        OR ($relation_count = 0 AND query_hits > 0)\n"
        "      )"
    ),
    "recall": (
        "anchor_hits > 0 OR predicate_hits > 0 OR relation_hits > 0\n"
        "      OR ($anchor_count = 0 AND $relation_count = 0 AND query_hits > 0)"
    ),
}


# Fact 中心关系视图的精排权重。写成具名常量，归一化因子由权重和推出，
# 避免出现"改了权重、忘了改除数"的不一致（原先硬编码 /0.90）。
RELATION_SCORE_WEIGHTS = {
    "anchor": 0.20,
    "relation": 0.25,
    "slot": 0.25,
    "evidence": 0.20,
}
RELATION_SCORE_NORMALIZER = round(sum(RELATION_SCORE_WEIGHTS.values()), 10) or 1.0


def relation_intent_terms(plan: Dict[str, Any]) -> List[str]:
    """Map free-form relation intent onto a small, auditable relation vocabulary."""
    profile = profile_for_plan(plan)
    question = compact_text(plan.get("rewritten_question") or plan.get("original_question"))
    hints = [compact_text(value) for value in (plan.get("relation_hints") or []) if compact_text(value)]
    intent_text = " ".join([question, *hints])
    raw_terms: List[str] = list(hints)
    for family, values in profile.relation_families.items():
        if any(_contains_either(intent_text, value) for value in values):
            raw_terms.extend([family, *values])
    terms: List[str] = []
    for term in raw_terms:
        terms.extend(ascii_form_variants(term))
    return unique_keep_order([term for term in terms if len(compact_text(term)) >= 2])[:48]


def relation_anchor_terms(plan: Dict[str, Any]) -> List[str]:
    """Use domain entities as anchors; location/time remain Fact constraints."""
    profile = profile_for_plan(plan)
    slots = plan.get("slots") or {}
    values = [slots.get(key) for key in profile.relation_anchor_slots]
    return unique_keep_order([compact_text(value) for value in values if compact_text(value)])[:8]


def _fetch_fact_evidence_rows(
    plan: Dict[str, Any],
    *,
    candidate_limit: int,
    verbose: bool,
) -> List[Dict[str, Any]]:
    try:
        from neo4j import GraphDatabase
    except Exception as exc:
        raise RuntimeError("请先安装 neo4j：pip install neo4j") from exc

    profile = profile_for_plan(plan)
    relation_terms = relation_intent_terms(plan)
    anchor_terms = relation_anchor_terms(plan)
    query_terms = high_value_query_terms(plan)
    cypher = """
    MATCH (f:Fact)
    WITH f,
         toLower(coalesce(f.s,'') + ' ' + coalesce(f.p,'') + ' ' + coalesce(f.o,'') + ' ' +
                 coalesce(f.crop,'') + ' ' + coalesce(f.disease,'') + ' ' +
                 coalesce(f.location,'') + ' ' + coalesce(f.time,'') + ' ' +
                 reduce(acc = '', value IN coalesce(f.evidence_texts, []) |
                        acc + ' ' + coalesce(value, ''))) AS hay,
         toLower(coalesce(f.p,'')) AS predicate
    WITH f, hay,
         size([term IN $relation_terms
               WHERE predicate CONTAINS toLower(term)]) AS predicate_hits,
         size([term IN $relation_terms
               WHERE hay CONTAINS toLower(term)]) AS relation_hits,
         size([term IN $anchor_terms
               WHERE hay CONTAINS toLower(term)]) AS anchor_hits,
         size([term IN $query_terms
               WHERE hay CONTAINS toLower(term)]) AS query_hits
    WITH f, predicate_hits, relation_hits, anchor_hits, query_hits,
         5 * predicate_hits + 2 * relation_hits + 4 * anchor_hits + query_hits AS coarse_score
    WHERE
      __RELATION_GATE__
    WITH f, coarse_score, predicate_hits, relation_hits, anchor_hits, query_hits
    ORDER BY coarse_score DESC, f.fact_id
    LIMIT $fact_limit
    MATCH (e:Evidence)-[:SUPPORTS_FACT]->(f)
    OPTIONAL MATCH (k:Keypoint)-[:HAS_EVIDENCE]->(e)
    RETURN
      f.fact_id AS fact_id, f.fact_key AS fact_key,
      f.s AS s, f.p AS p, f.o AS o,
      f.crop AS crop, f.disease AS disease,
      f.location AS location, f.time AS time,
      f.source_evidence_uids AS source_evidence_uids,
      e.uid AS evidence_uid, e.text AS evidence_text,
      e.doc_id AS doc_id, e.chunk_id AS chunk_id,
      head(collect(DISTINCT k.uid)) AS keypoint_uid,
      e.event_type_name AS event_type_name,
      coarse_score, predicate_hits, relation_hits, anchor_hits, query_hits
    ORDER BY coarse_score DESC, fact_id, evidence_uid
    """.replace("__RELATION_GATE__", _RELATION_GATE_CLAUSES[profile.relation_gate_mode])
    params = {
        "relation_terms": relation_terms,
        "anchor_terms": anchor_terms,
        "query_terms": query_terms,
        "relation_count": len(relation_terms),
        "anchor_count": len(anchor_terms),
        "fact_limit": max(1, int(candidate_limit)),
    }
    log(
        verbose, "START", "STEP-05 RELATION", "Fact 中心宽召回",
        candidate_limit=candidate_limit, relation_terms=relation_terms[:12],
        anchor_terms=anchor_terms, query_terms_count=len(query_terms),
    )
    started = time.time()
    driver = GraphDatabase.driver(cfg.NEO4J_URI, auth=(cfg.NEO4J_USER, cfg.NEO4J_PASSWORD))
    rows: List[Dict[str, Any]] = []
    try:
        with driver.session(database=cfg.NEO4J_DATABASE) as session:
            session.run("RETURN 1").single()
            for record in session.run(cypher, params):
                row = dict(record)
                row["evidence_uid"] = compact_text(row.get("evidence_uid"))
                row["evidence_text"] = compact_text(row.get("evidence_text"))
                row["keypoint_uid"] = compact_text(row.get("keypoint_uid"))
                row["event_type_name"] = compact_text(row.get("event_type_name"))
                row["s"] = compact_text(row.get("s"))
                row["p"] = compact_text(row.get("p"))
                row["o"] = compact_text(row.get("o"))
                row["qualifiers"] = {
                    "crop": compact_text(row.get("crop")),
                    "disease": compact_text(row.get("disease")),
                    "location": compact_text(row.get("location")),
                    "time": compact_text(row.get("time")),
                }
                doc_id, chunk_id = row.get("doc_id"), row.get("chunk_id")
                row["chunk_uid"] = f"{doc_id}_{chunk_id}" if doc_id is not None and chunk_id is not None else ""
                rows.append(row)
    finally:
        driver.close()
    log(verbose, "OK", "STEP-05 RELATION", "Fact 中心宽召回完成", rows=len(rows), elapsed=f"{time.time() - started:.3f}s")
    return rows


def _lexical_anchor_score(row: Dict[str, Any], anchors: Iterable[str]) -> float:
    anchors = [value for value in anchors if compact_text(value)]
    if not anchors:
        return 1.0
    text = " ".join([
        row.get("s", ""), row.get("o", ""),
        *(row.get("qualifiers") or {}).values(),
    ])
    return sum(1 for anchor in anchors if _contains_either(text, anchor)) / len(anchors)


def _lexical_relation_score(row: Dict[str, Any], terms: Iterable[str]) -> float:
    terms = [value for value in terms if compact_text(value)]
    if not terms:
        return 0.5
    predicate = row.get("p", "")
    spo = " ".join([row.get("s", ""), predicate, row.get("o", "")])
    if any(_contains_either(predicate, term) for term in terms):
        return 1.0
    if any(_contains_either(spo, term) for term in terms):
        return 0.75
    return 0.0


def _score_rows(
    rows: List[Dict[str, Any]],
    plan: Dict[str, Any],
    *,
    encoder: BGEEncoder,
    top_k: int,
    verbose: bool,
) -> List[Dict[str, Any]]:
    if not rows:
        return []
    question = compact_text(plan.get("rewritten_question") or plan.get("original_question"))
    relation_terms = relation_intent_terms(plan)
    anchors = relation_anchor_terms(plan)

    query_vec = np.asarray(
        encoder.encode_query(question, lang=profile_for_plan(plan).prompt_lang), dtype="float32"
    )
    predicate_texts = [" ".join([row.get("s", ""), row.get("p", ""), row.get("o", "")]) for row in rows]
    evidence_texts = [row.get("evidence_text", "") for row in rows]
    # A Fact may support several Evidence nodes and equal-text Evidence may use
    # different UIDs.  Encode each distinct text only once per query.
    unique_texts: List[str] = []
    text_index: Dict[str, int] = {}
    lookup: List[int] = []
    for text in [*predicate_texts, *evidence_texts]:
        key = norm_for_match(text)
        if key not in text_index:
            text_index[key] = len(unique_texts)
            unique_texts.append(text)
        lookup.append(text_index[key])
    unique_vectors = encoder.encode_texts(unique_texts, batch_size=32, show_progress=False)
    unique_scores = np.clip(np.dot(unique_vectors, query_vec), 0.0, 1.0)
    predicate_semantic = np.asarray([unique_scores[i] for i in lookup[: len(rows)]], dtype="float32")
    evidence_semantic = np.asarray([unique_scores[i] for i in lookup[len(rows):]], dtype="float32")

    candidates: List[Dict[str, Any]] = []
    for index, row in enumerate(rows):
        slot_detail = score_fact_slots(row, plan)
        anchor_score = _lexical_anchor_score(row, anchors)
        lexical_relation = _lexical_relation_score(row, relation_terms)
        relation_score = max(lexical_relation, float(predicate_semantic[index]))
        evidence_score = float(evidence_semantic[index])
        # 当前默认入口是一跳 Fact 检索，固定 path_score=1 对所有候选没有
        # 排序信息，因此仅保留该字段用于兼容，不再把常数项加入排序分。
        path_score = 1.0
        relation_total = (
            RELATION_SCORE_WEIGHTS["anchor"] * anchor_score
            + RELATION_SCORE_WEIGHTS["relation"] * relation_score
            + RELATION_SCORE_WEIGHTS["slot"] * float(slot_detail["slot_score"])
            + RELATION_SCORE_WEIGHTS["evidence"] * evidence_score
        )
        final = relation_total / RELATION_SCORE_NORMALIZER - float(slot_detail["conflict_penalty"])
        if slot_detail["has_hard_conflict"]:
            final = 0.0
        final = max(0.0, min(1.0, final))
        fact = {
            "fact_id": row.get("fact_id"),
            "fact_key": compact_text(row.get("fact_key")),
            "s": row.get("s"), "p": row.get("p"), "o": row.get("o"),
            "qualifiers": row.get("qualifiers") or {},
            "score": round(final, 6),
        }
        candidates.append(make_candidate(
            evidence_uid=row.get("evidence_uid", ""),
            evidence_text=row.get("evidence_text", ""),
            source_view=VIEW_RELATION,
            view_score=round(final, 6),
            doc_id=row.get("doc_id"), chunk_id=row.get("chunk_id"),
            chunk_uid=row.get("chunk_uid", ""), keypoint_uid=row.get("keypoint_uid", ""),
            event_type_name=row.get("event_type_name", ""),
            matched_facts=[fact], matched_routes=["fact_centered_relation"],
            reasons=[
                f"anchor={anchor_score:.3f}", f"relation={relation_score:.3f}",
                f"slots={slot_detail['slot_score']:.3f}", f"evidence={evidence_score:.3f}",
                f"conflict_penalty={slot_detail['conflict_penalty']:.3f}",
            ],
            extra={
                "matched_fact_ids": [row.get("fact_id")],
                "matched_relations": [row.get("p")] if row.get("p") else [],
                "relation_family_terms": relation_terms,
                "anchor_score": round(anchor_score, 6),
                "relation_score": round(relation_score, 6),
                "relation_lexical_score": round(lexical_relation, 6),
                "relation_semantic_score": round(float(predicate_semantic[index]), 6),
                "evidence_semantic_score": round(evidence_score, 6),
                "path_score": path_score,
                **slot_detail,
            },
        ))

    candidates.sort(key=lambda item: float(item.get("view_score", 0.0)), reverse=True)
    deduped = deduplicate_candidates_by_text(candidates, top_k=top_k, score_field="view_score")
    log(
        verbose, "OK", "STEP-05 RELATION", "Fact 中心关系重排完成",
        fact_evidence_rows=len(rows), unique_evidence_texts=len(deduplicate_candidates_by_text(candidates)),
        returned=len(deduped), hard_conflicts=sum(bool(item.get("has_hard_conflict")) for item in candidates),
    )
    return deduped


class RelationViewRetriever:
    """Fact-centered one-hop relation retrieval with Evidence-only provenance tracing."""

    source_view = VIEW_RELATION

    def __init__(
        self,
        *,
        candidate_limit: Optional[int] = 1200,
        encoder: Optional[BGEEncoder] = None,
        verbose: bool = True,
        **_: Any,
    ):
        self.candidate_limit = max(1, int(candidate_limit or 1200))
        self.verbose = verbose
        self.encoder = encoder or BGEEncoder(cfg.BGE_MODEL_PATH, verbose=verbose)
        log(
            self.verbose, "INIT", "STEP-05 RELATION", "RelationViewRetriever(Fact中心版) 初始化",
            candidate_limit=self.candidate_limit,
        )

    def retrieve(
        self,
        plan: Dict[str, Any],
        *,
        top_k: int = 10,
        max_level: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        # max_level is retained for pipeline/API compatibility.  This version
        # deliberately stays one-hop; multi-hop KG traversal is a later,
        # separately measurable experiment.
        log_section(self.verbose, "STEP-05 RELATION", "Fact 中心关系视图检索")
        log(
            self.verbose, "INFO", "STEP-05 RELATION", "检索参数",
            top_k=top_k, candidate_limit=self.candidate_limit,
            requested_max_level=max_level, effective_max_level=1,
            relation_hints_count=len(plan.get("relation_hints") or []),
            question=preview(plan.get("rewritten_question") or plan.get("original_question"), 160),
        )
        rows = _fetch_fact_evidence_rows(
            plan, candidate_limit=self.candidate_limit, verbose=self.verbose,
        )
        results = _score_rows(
            rows, plan, encoder=self.encoder, top_k=top_k, verbose=self.verbose,
        )
        log(
            self.verbose, "OK", "STEP-05 RELATION", "关系视图检索完成",
            raw_rows=len(rows), candidates=len(results), top_k=top_k,
        )
        return results
