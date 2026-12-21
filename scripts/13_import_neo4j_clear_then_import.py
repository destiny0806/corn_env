#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""
13 清空 Neo4j 后重新入库。

默认读取新命名输出：
    01_documents.json
    04_chunks.jsonl
    05_keypoints.jsonl
    06_evidence.jsonl
    07_triple_mentions.jsonl
    11_facts.jsonl

设计原则：
1. Neo4j 保留完整溯源链：
   Document -> Chunk -> Keypoint -> Evidence -> TripleMention
                                      -> Fact -> Entity

2. Entity 之间的 KG_REL 边保持轻量：
   只保留 relation / fact_id / evidence_uids / primary_evidence_uid。
   不在边上重复保存 evidence_texts、doc_ids、chunk_uids 等大字段。

3. 详细来源信息保存在 Fact 节点和 Evidence / TripleMention 节点中。
"""

from kg_clean import config as cfg
from kg_clean.checkpoint import CHECKPOINT_DIR, BatchCheckpoint
from kg_clean.io_utils import jsonl_exists, read_json, read_jsonl
from kg_clean.output_paths import (
    CHUNKS,
    DOCUMENTS,
    EVIDENCE,
    FACTS,
    KEYPOINTS,
    TRIPLE_MENTIONS,
    compat_path,
    first_existing,
)


def jd(value: Any) -> str:
    """把 list/dict 安全转为 JSON 字符串，便于 Neo4j 属性保存。"""
    return json.dumps(value if value is not None else [], ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def run_write(session, query: str, params: Dict[str, Any] | None = None) -> None:
    session.execute_write(lambda tx: tx.run(query, params or {}).consume())


def chunks_of(rows: List[Dict[str, Any]], batch_size: int):
    for i in range(0, len(rows), batch_size):
        yield rows[i:i + batch_size]


# 批次级断点：由 main 注入。中断后重跑时跳过已提交的批次。
# 注意：执行 clear（清空 Neo4j）后必须重置断点，否则会跳过本该重新导入的数据。
_NEO4J_CKPT: "BatchCheckpoint | None" = None


def run_batched(session, query: str, rows: List[Dict[str, Any]], batch_size: int, name: str) -> None:
    total = len(rows)
    if total == 0:
        print(f"[SKIP] {name}: 0 rows")
        return

    done = 0
    skipped_batches = 0
    for batch_index, batch in enumerate(chunks_of(rows, batch_size), start=1):
        if _NEO4J_CKPT is not None and _NEO4J_CKPT.is_done(name, batch_index):
            done += len(batch)
            skipped_batches += 1
            continue
        run_write(session, query, {"rows": batch})
        if _NEO4J_CKPT is not None:
            _NEO4J_CKPT.mark_done(name, batch_index)
        done += len(batch)
        print(f"[OK] {name}: {done}/{total}")
    if skipped_batches:
        print(f"[RESUME] {name}: 跳过已完成批次 {skipped_batches} 个，累计 {done}/{total}")


def import_documents(session, docs: List[Dict[str, Any]], batch_size: int) -> None:
    query = """
    UNWIND $rows AS row
    MERGE (d:Document {doc_id: row.doc_id})
    SET d.doc_title = row.doc_title,
        d.source_name = row.source_name,
        d.source_dir = row.source_dir,
        d.source_layout_path = row.source_layout_path
    """
    rows = []
    for d in docs:
        rows.append({
            "doc_id": int(d.get("doc_id")),
            "doc_title": d.get("doc_title", ""),
            "source_name": d.get("source_name", ""),
            "source_dir": d.get("source_dir", ""),
            "source_layout_path": d.get("source_layout_path", ""),
        })
    run_batched(session, query, rows, batch_size, "Document")


def import_chunks(session, chunks: List[Dict[str, Any]], batch_size: int) -> None:
    query = """
    UNWIND $rows AS row
    MATCH (d:Document {doc_id: row.doc_id})
    MERGE (c:Chunk {uid: row.chunk_uid})
    SET c.doc_id = row.doc_id,
        c.chunk_id = row.chunk_id,
        c.title = row.title,
        c.title_path_json = row.title_path_json,
        c.content = row.content,
        c.char_count = row.char_count,
        c.pdf_page_start = row.pdf_page_start,
        c.pdf_page_end = row.pdf_page_end,
        c.pdf_pages = row.pdf_pages,
        c.pdf_page_exact = row.pdf_page_exact,
        c.page_status = row.page_status
    MERGE (d)-[:HAS_CHUNK]->(c)
    """
    rows = []
    for c in chunks:
        rows.append({
            "doc_id": int(c.get("doc_id")),
            "chunk_id": int(c.get("chunk_id")),
            "chunk_uid": str(c.get("chunk_uid")),
            "title": c.get("title", ""),
            "title_path_json": jd(c.get("title_path", [])),
            "content": c.get("content", ""),
            "char_count": int(c.get("char_count") or len(str(c.get("content", "")))),
            "pdf_page_start": c.get("pdf_page_start"),
            "pdf_page_end": c.get("pdf_page_end"),
            "pdf_pages": list(c.get("pdf_pages") or []),
            "pdf_page_exact": bool(c.get("pdf_page_exact")),
            "page_status": c.get("page_status", ""),
        })
    run_batched(session, query, rows, batch_size, "Chunk")


def import_keypoints(session, keypoints: List[Dict[str, Any]], batch_size: int) -> None:
    query = """
    UNWIND $rows AS row
    MATCH (c:Chunk {uid: row.chunk_uid})
    MERGE (k:Keypoint {uid: row.keypoint_uid})
    SET k.doc_id = row.doc_id,
        k.chunk_id = row.chunk_id,
        k.keypoint_id = row.keypoint_id,
        k.summary = row.summary,
        k.event_type_id = row.event_type_id,
        k.event_type_name = row.event_type_name,
        k.pdf_page_start = row.pdf_page_start,
        k.pdf_page_end = row.pdf_page_end,
        k.pdf_pages = row.pdf_pages,
        k.pdf_page_exact = row.pdf_page_exact,
        k.page_status = row.page_status
    MERGE (c)-[:HAS_KEYPOINT]->(k)
    """
    rows = []
    for k in keypoints:
        rows.append({
            "doc_id": int(k.get("doc_id")),
            "chunk_id": int(k.get("chunk_id")),
            "chunk_uid": str(k.get("chunk_uid")),
            "keypoint_id": int(k.get("keypoint_id")),
            "keypoint_uid": str(k.get("keypoint_uid")),
            "summary": k.get("summary", ""),
            "event_type_id": int(k.get("event_type_id") or 7),
            "event_type_name": k.get("event_type_name", "其他"),
            "pdf_page_start": k.get("pdf_page_start"),
            "pdf_page_end": k.get("pdf_page_end"),
            "pdf_pages": list(k.get("pdf_pages") or []),
            "pdf_page_exact": bool(k.get("pdf_page_exact")),
            "page_status": k.get("page_status", ""),
        })
    run_batched(session, query, rows, batch_size, "Keypoint")


def import_evidence(session, evidence: List[Dict[str, Any]], batch_size: int) -> None:
    query = """
    UNWIND $rows AS row
    MATCH (k:Keypoint {uid: row.keypoint_uid})
    MERGE (e:Evidence {uid: row.evidence_uid})
    SET e.doc_id = row.doc_id,
        e.chunk_id = row.chunk_id,
        e.keypoint_id = row.keypoint_id,
        e.evidence_id = row.evidence_id,
        e.sentence_index_in_chunk = row.sentence_index_in_chunk,
        e.text = row.text,
        e.keypoint_summary = row.keypoint_summary,
        e.event_type_id = row.event_type_id,
        e.event_type_name = row.event_type_name,
        e.pdf_page_start = row.pdf_page_start,
        e.pdf_page_end = row.pdf_page_end,
        e.pdf_pages = row.pdf_pages,
        e.pdf_page_exact = row.pdf_page_exact,
        e.page_status = row.page_status
    MERGE (k)-[:HAS_EVIDENCE]->(e)
    """
    rows = []
    for e in evidence:
        rows.append({
            "doc_id": int(e.get("doc_id")),
            "chunk_id": int(e.get("chunk_id")),
            "chunk_uid": str(e.get("chunk_uid")),
            "keypoint_id": int(e.get("keypoint_id")),
            "keypoint_uid": str(e.get("keypoint_uid")),
            "evidence_id": int(e.get("evidence_id")),
            "evidence_uid": str(e.get("evidence_uid")),
            "sentence_index_in_chunk": int(e.get("sentence_index_in_chunk") or 0),
            "text": e.get("text", ""),
            "keypoint_summary": e.get("keypoint_summary", ""),
            "event_type_id": int(e.get("event_type_id") or 7),
            "event_type_name": e.get("event_type_name", "其他"),
            "pdf_page_start": e.get("pdf_page_start"),
            "pdf_page_end": e.get("pdf_page_end"),
            "pdf_pages": list(e.get("pdf_pages") or []),
            "pdf_page_exact": bool(e.get("pdf_page_exact")),
            "page_status": e.get("page_status", ""),
        })
    run_batched(session, query, rows, batch_size, "Evidence")


def import_triple_mentions(session, triples: List[Dict[str, Any]], batch_size: int) -> None:
    """
    导入原始三元组 mention。

    这一步不是最终 KG_REL 边，而是保留 LLM 原始抽取结果：
        Evidence -> TripleMention

    好处：
    1. 后续可以排查某个 Fact 是由哪些原始 mention 归一化来的。
    2. 可以对比 raw triple 和 normalized fact。
    3. 不需要把三元组原始信息重复塞到 KG_REL 边上。
    """
    query = """
    UNWIND $rows AS row
    MATCH (e:Evidence {uid: row.evidence_uid})
    MERGE (t:TripleMention {uid: row.triple_uid})
    SET t.doc_id = row.doc_id,
        t.chunk_id = row.chunk_id,
        t.keypoint_id = row.keypoint_id,
        t.evidence_id = row.evidence_id,
        t.triple_id = row.triple_id,
        t.s = row.s,
        t.p = row.p,
        t.o = row.o,
        t.location = row.location,
        t.time = row.time,
        t.crop = row.crop,
        t.disease = row.disease,
        t.raw_fact_key = row.raw_fact_key
    MERGE (e)-[:HAS_TRIPLE_MENTION]->(t)
    """
    rows = []
    for t in triples:
        q = t.get("qualifiers") or {}
        if not isinstance(q, dict):
            q = {}

        rows.append({
            "doc_id": int(t.get("doc_id")),
            "chunk_id": int(t.get("chunk_id")),
            "keypoint_id": int(t.get("keypoint_id")),
            "evidence_id": int(t.get("evidence_id")),
            "triple_id": int(t.get("triple_id") or 0),
            "evidence_uid": str(t.get("evidence_uid")),
            "triple_uid": str(t.get("triple_uid")),
            "s": t.get("s", ""),
            "p": t.get("p", ""),
            "o": t.get("o", ""),
            "location": q.get("location", ""),
            "time": q.get("time", ""),
            "crop": q.get("crop", ""),
            "disease": q.get("disease", ""),
            "raw_fact_key": t.get("raw_fact_key", ""),
        })
    run_batched(session, query, rows, batch_size, "TripleMention")


def import_facts(session, facts: List[Dict[str, Any]], batch_size: int) -> None:
    """
    导入归一化 Fact，并建立轻量 KG_REL。

    注意：
    KG_REL 边只保留：
        relation
        fact_id
        evidence_uids
        primary_evidence_uid

    详细溯源信息保留在 Fact 节点：
        source_doc_ids
        source_chunk_uids
        source_keypoint_uids
        source_evidence_uids
        source_triple_uids
        evidence_texts

    查询时：
    - 快速关系查询：Entity -[:KG_REL]-> Entity
    - 详细证据查询：通过 fact_id 找 Fact，再查 Evidence
    """
    query = """
    UNWIND $rows AS row

    MERGE (s:Entity {name: row.s})
    MERGE (o:Entity {name: row.o})

    MERGE (f:Fact {fact_id: row.fact_id})
    SET f.fact_key = row.fact_key,
        f.s = row.s,
        f.p = row.p,
        f.o = row.o,
        f.location = row.location,
        f.time = row.time,
        f.crop = row.crop,
        f.disease = row.disease,
        f.source_count = row.source_count,
        f.source_doc_ids = row.source_doc_ids,
        f.source_chunk_uids = row.source_chunk_uids,
        f.source_keypoint_uids = row.source_keypoint_uids,
        f.source_evidence_uids = row.source_evidence_uids,
        f.source_triple_uids = row.source_triple_uids,
        f.evidence_texts = row.evidence_texts

    MERGE (f)-[:SUBJECT_ENTITY]->(s)
    MERGE (f)-[:OBJECT_ENTITY]->(o)

    MERGE (s)-[r:KG_REL {fact_id: row.fact_id}]->(o)
    SET r.relation = row.p,
        r.evidence_uids = row.source_evidence_uids,
        r.primary_evidence_uid = row.primary_evidence_uid

    WITH row, f
    UNWIND row.source_evidence_uids AS ev_uid
    MATCH (e:Evidence {uid: ev_uid})
    MERGE (e)-[:SUPPORTS_FACT]->(f)

    WITH row, f
    UNWIND row.source_triple_uids AS tri_uid
    MATCH (t:TripleMention {uid: tri_uid})
    MERGE (t)-[:NORMALIZED_TO]->(f)
    """
    rows = []
    for f in facts:
        q = f.get("qualifiers") or {}
        if not isinstance(q, dict):
            q = {}

        evidence_uids = f.get("source_evidence_uids", [])
        if not isinstance(evidence_uids, list):
            evidence_uids = []

        triple_uids = f.get("source_triple_uids", [])
        if not isinstance(triple_uids, list):
            triple_uids = []

        rows.append({
            "fact_id": int(f["fact_id"]),
            "fact_key": f.get("fact_key", ""),
            "s": f.get("s", ""),
            "p": f.get("p", ""),
            "o": f.get("o", ""),
            "location": q.get("location", ""),
            "time": q.get("time", ""),
            "crop": q.get("crop", ""),
            "disease": q.get("disease", ""),
            "source_count": int(f.get("source_count") or 1),
            "source_doc_ids": f.get("source_doc_ids", []),
            "source_chunk_uids": f.get("source_chunk_uids", []),
            "source_keypoint_uids": f.get("source_keypoint_uids", []),
            "source_evidence_uids": evidence_uids,
            "source_triple_uids": triple_uids,
            "primary_evidence_uid": evidence_uids[0] if evidence_uids else "",
            "evidence_texts": f.get("evidence_texts", []),
        })

    run_batched(session, query, rows, batch_size, "Fact + KG_REL")


def create_constraints(session) -> None:
    queries = [
        "CREATE CONSTRAINT document_doc_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.doc_id IS UNIQUE",
        "CREATE CONSTRAINT chunk_uid_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.uid IS UNIQUE",
        "CREATE CONSTRAINT keypoint_uid_unique IF NOT EXISTS FOR (k:Keypoint) REQUIRE k.uid IS UNIQUE",
        "CREATE CONSTRAINT evidence_uid_unique IF NOT EXISTS FOR (e:Evidence) REQUIRE e.uid IS UNIQUE",
        "CREATE CONSTRAINT triple_mention_uid_unique IF NOT EXISTS FOR (t:TripleMention) REQUIRE t.uid IS UNIQUE",
        "CREATE CONSTRAINT fact_id_unique IF NOT EXISTS FOR (f:Fact) REQUIRE f.fact_id IS UNIQUE",
        "CREATE CONSTRAINT entity_name_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
    ]
    for q in queries:
        run_write(session, q)


def create_indexes(session) -> None:
    """
    索引不是必须，但两三百篇文章后建议加上。
    这些索引用于常见过滤查询。
    """
    queries = [
        "CREATE INDEX fact_p_index IF NOT EXISTS FOR (f:Fact) ON (f.p)",
        "CREATE INDEX fact_crop_index IF NOT EXISTS FOR (f:Fact) ON (f.crop)",
        "CREATE INDEX fact_disease_index IF NOT EXISTS FOR (f:Fact) ON (f.disease)",
        "CREATE INDEX fact_location_index IF NOT EXISTS FOR (f:Fact) ON (f.location)",
        "CREATE INDEX fact_time_index IF NOT EXISTS FOR (f:Fact) ON (f.time)",
        "CREATE INDEX evidence_event_type_index IF NOT EXISTS FOR (e:Evidence) ON (e.event_type_name)",
        "CREATE INDEX keypoint_event_type_index IF NOT EXISTS FOR (k:Keypoint) ON (k.event_type_name)",
        "CREATE INDEX kg_rel_relation_index IF NOT EXISTS FOR ()-[r:KG_REL]-() ON (r.relation)",
    ]
    for q in queries:
        try:
            run_write(session, q)
        except Exception as exc:
            print(f"[WARN] 创建索引失败，可忽略或检查 Neo4j 版本：{q}\n  {exc}")


def print_stats(session) -> None:
    queries = {
        "Document": "MATCH (n:Document) RETURN count(n) AS c",
        "Chunk": "MATCH (n:Chunk) RETURN count(n) AS c",
        "Keypoint": "MATCH (n:Keypoint) RETURN count(n) AS c",
        "Evidence": "MATCH (n:Evidence) RETURN count(n) AS c",
        "TripleMention": "MATCH (n:TripleMention) RETURN count(n) AS c",
        "Fact": "MATCH (n:Fact) RETURN count(n) AS c",
        "Entity": "MATCH (n:Entity) RETURN count(n) AS c",
        "KG_REL": "MATCH ()-[r:KG_REL]->() RETURN count(r) AS c",
        "HAS_CHUNK": "MATCH ()-[r:HAS_CHUNK]->() RETURN count(r) AS c",
        "HAS_KEYPOINT": "MATCH ()-[r:HAS_KEYPOINT]->() RETURN count(r) AS c",
        "HAS_EVIDENCE": "MATCH ()-[r:HAS_EVIDENCE]->() RETURN count(r) AS c",
        "HAS_TRIPLE_MENTION": "MATCH ()-[r:HAS_TRIPLE_MENTION]->() RETURN count(r) AS c",
        "SUPPORTS_FACT": "MATCH ()-[r:SUPPORTS_FACT]->() RETURN count(r) AS c",
        "NORMALIZED_TO": "MATCH ()-[r:NORMALIZED_TO]->() RETURN count(r) AS c",
    }
    for name, q in queries.items():
        result = session.run(q)
        row = result.single()
        print(f"{name}: {row['c'] if row else 0}")


def validate_inputs_before_clear(
    *,
    documents_path: Path,
    documents: List[Dict[str, Any]],
    jsonl_inputs: List[tuple[str, Path, List[Dict[str, Any]]]],
) -> List[str]:
    """Return preflight errors that should block destructive clearing.

    The import script may be run with CLEAR_NEO4J_BEFORE_IMPORT=True during
    testing.  Before executing MATCH (n) DETACH DELETE n, make sure the current
    import artifacts exist and contain data.  This prevents an upstream failure
    from silently clearing Neo4j and then importing an empty graph.
    """
    errors: List[str] = []

    if not documents_path.is_file():
        errors.append(f"缺少 documents 文件：{documents_path}")
    elif not documents:
        errors.append(f"documents 文件为空或无有效记录：{documents_path}")

    for label, path, rows in jsonl_inputs:
        if not jsonl_exists(path):
            errors.append(f"缺少 {label} JSONL 文件或分片目录：{path}")
        elif not rows:
            errors.append(f"{label} JSONL 为空或无有效记录：{path}")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=str(cfg.OUTPUT_ROOT))
    parser.add_argument("--no-clear", action="store_true", help="不清空 Neo4j")
    parser.add_argument("--batch-size", type=int, default=int(getattr(cfg, "NEO4J_BATCH_SIZE", 500)))
    parser.add_argument("--no-index", action="store_true", help="不创建辅助索引")
    args = parser.parse_args()

    try:
        from neo4j import GraphDatabase
    except Exception as exc:
        raise RuntimeError("请先安装 neo4j：pip install neo4j") from exc

    output_root = Path(args.output).expanduser().resolve()

    documents_path = first_existing(output_root / DOCUMENTS, output_root / "documents.json")
    chunks_path = first_existing(output_root / CHUNKS, output_root / "all_chunks.jsonl")
    keypoints_path = first_existing(output_root / KEYPOINTS, output_root / "all_keypoints.jsonl")
    evidence_path = first_existing(output_root / EVIDENCE, compat_path(output_root, "all_evidence.jsonl"), output_root / "all_evidence.jsonl")
    triples_path = first_existing(output_root / TRIPLE_MENTIONS, compat_path(output_root, "all_triple_mentions.jsonl"), output_root / "all_triple_mentions.jsonl")
    facts_path = first_existing(output_root / FACTS, compat_path(output_root, "all_facts.jsonl"), output_root / "all_facts.jsonl")

    documents = read_json(documents_path, default=[])
    chunks = read_jsonl(chunks_path)
    keypoints = read_jsonl(keypoints_path)
    evidence = read_jsonl(evidence_path)
    triples = read_jsonl(triples_path)
    facts = read_jsonl(facts_path)

    print("=" * 80)
    print("Neo4j 导入任务")
    print(f"output_root: {output_root}")
    print(f"documents: {documents_path} rows={len(documents)}")
    print(f"chunks: {chunks_path} rows={len(chunks)}")
    print(f"keypoints: {keypoints_path} rows={len(keypoints)}")
    print(f"evidence: {evidence_path} rows={len(evidence)}")
    print(f"triple_mentions: {triples_path} rows={len(triples)}")
    print(f"facts: {facts_path} rows={len(facts)}")
    print(f"batch_size: {args.batch_size}")
    print("=" * 80)

    clear = cfg.CLEAR_NEO4J_BEFORE_IMPORT and not args.no_clear

    # 断点初始化：clear 会清空 Neo4j，因此断点必须一并重置；
    # --no-clear（增量导入）时复用已有断点，跳过已提交批次。
    global _NEO4J_CKPT
    _NEO4J_CKPT = BatchCheckpoint(output_root / CHECKPOINT_DIR / "13_import_neo4j.jsonl")
    if clear:
        _NEO4J_CKPT.clear()
        print("[CKPT] 本次执行 clear，13 断点已重置")
    else:
        print(f"[CKPT] 13 断点载入：已完成批次 {_NEO4J_CKPT.done_count()} 个（增量导入模式）")

    preflight_errors = validate_inputs_before_clear(
        documents_path=documents_path,
        documents=documents,
        jsonl_inputs=[
            ("chunks", chunks_path, chunks),
            ("keypoints", keypoints_path, keypoints),
            ("evidence", evidence_path, evidence),
            ("triple_mentions", triples_path, triples),
            ("facts", facts_path, facts),
        ],
    )
    if clear and preflight_errors:
        print("\n[ABORT] 已开启清空旧图谱，但导入前检查未通过。")
        print("[ABORT] 为避免清空 Neo4j 后导入空图谱，本次不会连接/清空/导入。")
        for err in preflight_errors:
            print(f"  - {err}")
        print("\n处理建议：先重新生成缺失步骤输出，或确认无须清空时加 --no-clear。")
        return

    if preflight_errors:
        print("\n[WARN] 导入输入检查发现问题；由于本次未启用清空，将继续按 MERGE 方式尝试导入：")
        for err in preflight_errors:
            print(f"  - {err}")

    driver = GraphDatabase.driver(cfg.NEO4J_URI, auth=(cfg.NEO4J_USER, cfg.NEO4J_PASSWORD))
    try:
        with driver.session(database=cfg.NEO4J_DATABASE) as session:
            session.run("RETURN 1 AS ok").single()
            print("Neo4j 连接成功")

            if clear:
                print("正在清空旧图谱：MATCH (n) DETACH DELETE n")
                run_write(session, "MATCH (n) DETACH DELETE n")
                print("旧图谱已清空")
            else:
                print("未清空旧图谱，将执行 MERGE 导入")

            print("\n创建约束...")
            create_constraints(session)

            if not args.no_index:
                print("创建索引...")
                create_indexes(session)

            print("\n开始导入...")
            import_documents(session, documents, args.batch_size)
            import_chunks(session, chunks, args.batch_size)
            import_keypoints(session, keypoints, args.batch_size)
            import_evidence(session, evidence, args.batch_size)
            import_triple_mentions(session, triples, args.batch_size)
            import_facts(session, facts, args.batch_size)

            print("\n导入后统计：")
            print_stats(session)

            print("\n完成。")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
