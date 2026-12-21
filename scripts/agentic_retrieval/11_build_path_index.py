#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建图路径检索（step_06_path_view）所需的离线索引。

从 Neo4j 导出 Fact / Entity，构建：

  facts.json         fact_id -> 事实记录（两端实体名、证据、chunk、qualifiers）
  adjacency.json     实体名 -> {"subj": [fact_id...], "obj": [fact_id...]}
  entity_stats.json  实体名 -> {"degree": d, "idf": x}
  entity_vectors.npz 实体名列表 + 归一化向量（bge-m3，1024 维）
  meta.json          构建元信息与统计

用法：
  KG_NEO4J_URI=bolt://localhost:7690 python scripts/agentic_retrieval/11_build_path_index.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("KG_NEO4J_URI", "bolt://localhost:7690")

from kg_clean import config as cfg
from kg_clean.embedding import BGEEncoder
from online.agentic_retrieval.step_00_schemas import compact_text

FACT_QUERY = """
MATCH (f:Fact)
OPTIONAL MATCH (f)-[:SUBJECT_ENTITY]->(se:Entity)
OPTIONAL MATCH (f)-[:OBJECT_ENTITY]->(oe:Entity)
RETURN f.fact_id AS fact_id, f.fact_key AS fact_key,
       f.s AS s, f.p AS p, f.o AS o,
       f.crop AS crop, f.disease AS disease, f.location AS location, f.time AS time,
       f.source_evidence_uids AS evidence_uids,
       f.source_chunk_uids AS chunk_uids,
       f.evidence_texts AS evidence_texts,
       se.name AS s_entity, oe.name AS o_entity
ORDER BY fact_id
"""

ENTITY_QUERY = "MATCH (e:Entity) RETURN e.name AS name ORDER BY name"


def fetch_facts(session):
    facts = {}
    for record in session.run(FACT_QUERY):
        fact_id = record["fact_id"]
        if fact_id is None:
            continue
        facts[int(fact_id)] = {
            "fact_id": int(fact_id),
            "fact_key": compact_text(record["fact_key"]),
            "s": compact_text(record["s"]),
            "p": compact_text(record["p"]),
            "o": compact_text(record["o"]),
            "qualifiers": {
                "crop": compact_text(record["crop"]),
                "disease": compact_text(record["disease"]),
                "location": compact_text(record["location"]),
                "time": compact_text(record["time"]),
            },
            "s_entity": compact_text(record["s_entity"]),
            "o_entity": compact_text(record["o_entity"]),
            "evidence_uids": [compact_text(x) for x in (record["evidence_uids"] or []) if compact_text(x)],
            "chunk_uids": [compact_text(x) for x in (record["chunk_uids"] or []) if compact_text(x)],
            "evidence_texts": [compact_text(x) for x in (record["evidence_texts"] or []) if compact_text(x)],
        }
    return facts


def build_adjacency(facts):
    adjacency = {}
    for fact in facts.values():
        for key, entity in (("subj", fact["s_entity"]), ("obj", fact["o_entity"])):
            if not entity:
                continue
            bucket = adjacency.setdefault(entity, {"subj": [], "obj": []})
            bucket[key].append(fact["fact_id"])
    for bucket in adjacency.values():
        bucket["subj"].sort()
        bucket["obj"].sort()
    return adjacency


def build_stats(facts, adjacency):
    total = len(facts)
    denom = math.log(total + 1) if total > 0 else 1.0
    stats = {}
    for entity, bucket in adjacency.items():
        degree = len(bucket["subj"]) + len(bucket["obj"])
        idf = math.log((total + 1) / (degree + 1)) / denom if denom > 0 else 0.0
        stats[entity] = {"degree": degree, "idf": round(idf, 6)}
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="构建图路径检索离线索引")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "cache" / "path_index"))
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from neo4j import GraphDatabase

    started = time.time()
    driver = GraphDatabase.driver(cfg.NEO4J_URI, auth=(cfg.NEO4J_USER, cfg.NEO4J_PASSWORD))
    try:
        with driver.session(database=cfg.NEO4J_DATABASE) as session:
            session.run("RETURN 1").single()
            facts = fetch_facts(session)
            entities = [compact_text(r["name"]) for r in session.run(ENTITY_QUERY) if compact_text(r["name"])]
    finally:
        driver.close()
    print(f"[1/4] Neo4j 导出完成 facts={len(facts)} entities={len(entities)} elapsed={time.time()-started:.1f}s")

    adjacency = build_adjacency(facts)
    stats = build_stats(facts, adjacency)
    degrees = [v["degree"] for v in stats.values()]
    print(f"[2/4] 邻接表完成 实体={len(adjacency)} 度中位={np.median(degrees) if degrees else 0} 最大={max(degrees) if degrees else 0}")

    encoder = BGEEncoder(verbose=False)
    vectors = encoder.encode_texts(entities, batch_size=args.batch_size, show_progress=True)
    vectors = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.clip(norms, 1e-9, None)
    print(f"[3/4] 实体向量完成 shape={vectors.shape}")

    (out_dir / "facts.json").write_text(json.dumps(facts, ensure_ascii=False), encoding="utf-8")
    (out_dir / "adjacency.json").write_text(json.dumps(adjacency, ensure_ascii=False), encoding="utf-8")
    (out_dir / "entity_stats.json").write_text(json.dumps(stats, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(out_dir / "entity_vectors.npz", entities=np.array(entities, dtype=object), vectors=vectors)
    meta = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "neo4j_uri": cfg.NEO4J_URI,
        "database": cfg.NEO4J_DATABASE,
        "facts": len(facts),
        "entities": len(entities),
        "entities_with_facts": len(adjacency),
        "embed_backend": cfg.EMBED_BACKEND,
        "embed_dim": int(vectors.shape[1]),
        "degree_buckets": {
            "1": sum(1 for d in degrees if d == 1),
            "2": sum(1 for d in degrees if d == 2),
            "3-5": sum(1 for d in degrees if 3 <= d <= 5),
            "6-20": sum(1 for d in degrees if 6 <= d <= 20),
            "21-100": sum(1 for d in degrees if 21 <= d <= 100),
            ">100": sum(1 for d in degrees if d > 100),
        },
        "elapsed_seconds": round(time.time() - started, 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[4/4] 落盘完成 -> {out_dir}")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
