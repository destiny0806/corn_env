#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train and persist the production QCR-3 ranking ensemble.

The frozen SCRQA-v1.2 manifest and cached BGE-M3 CE scores are used to build
the exact three-feature QCR-3 training matrix.  Before saving the production
models, the script reproduces the frozen document-grouped five-fold OOF
protocol and reports its verification metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from online.agentic_retrieval.qcr3 import (  # noqa: E402
    QCR3_FEATURES,
    QCR3ContextStore,
    minmax,
)


DEFAULT_MANIFEST = Path(
    os.getenv(
        "QCR3_MANIFEST_PATH",
        str(ROOT / "data" / "qcr3" / "rerank_manifest.jsonl"),
    )
)
DEFAULT_DATASET_DIR = Path(
    os.getenv(
        "QCR3_DATASET_DIR",
        str(ROOT / "data" / "knowledge_base"),
    )
)
DEFAULT_CE_SCORES = Path(
    os.getenv(
        "QCR3_CE_SCORES_PATH",
        str(ROOT / "data" / "qcr3" / "ce_scores.jsonl"),
    )
)
DEFAULT_OUTPUT_DIR = ROOT / "runtime" / "models" / "qcr3_v1_2_m3"
DEFAULT_CACHE_DIR = ROOT / "runtime" / "cache" / "qcr3"

MODEL_SEEDS = (1, 2, 3, 4, 5)
OOF_FOLDS = 5
METRIC_KEYS = (
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
    "hit_at_10",
    "mrr_at_10",
    "recall_at_5",
    "recall_at_10",
    "ndcg_at_5",
    "ndcg_at_10",
)
XGB_PARAMS: Dict[str, Any] = {
    "objective": "rank:ndcg",
    "n_estimators": 200,
    "learning_rate": 0.03,
    "max_depth": 4,
    "min_child_weight": 30,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 3.0,
    "n_jobs": 4,
}
EXPECTED_FROZEN_OOF = {
    "hit_at_1": 0.851,
    "hit_at_5": 0.918,
    "hit_at_10": 0.922,
    "mrr_at_10": 0.8811678571428571,
    "recall_at_10": 0.8907666666666667,
    "ndcg_at_10": 0.8640076589392192,
}


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def doc_fold(document_id: str, folds: int) -> int:
    digest = hashlib.sha256(str(document_id).encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % int(folds)


def ranking_from_scores(
    candidates: Sequence[Mapping[str, Any]],
    scores: Sequence[float],
) -> List[str]:
    indexed = list(zip(candidates, scores))
    indexed.sort(
        key=lambda item: (
            -float(item[1]),
            int(item[0].get("r13_rank") or 10**9),
            str(item[0].get("uid") or item[0].get("candidate_uid") or ""),
        )
    )
    return [str(candidate.get("uid") or candidate.get("candidate_uid")) for candidate, _ in indexed]


def ranking_metrics(ranking: Sequence[str], gold: Sequence[str]) -> Dict[str, float]:
    gold_set = {str(uid) for uid in gold}
    ranked = [str(uid) for uid in ranking[:10]]
    first_rank = next((rank for rank, uid in enumerate(ranked, 1) if uid in gold_set), None)

    def dcg(k: int) -> float:
        return sum(
            1.0 / math.log2(position + 1)
            for position, uid in enumerate(ranked[:k], start=1)
            if uid in gold_set
        )

    def idcg(k: int) -> float:
        return sum(
            1.0 / math.log2(position + 1)
            for position in range(1, min(len(gold_set), k) + 1)
        )

    return {
        "hit_at_1": float(first_rank == 1),
        "hit_at_3": float(first_rank is not None and first_rank <= 3),
        "hit_at_5": float(first_rank is not None and first_rank <= 5),
        "hit_at_10": float(first_rank is not None and first_rank <= 10),
        "mrr_at_10": 1.0 / first_rank if first_rank is not None and first_rank <= 10 else 0.0,
        "recall_at_5": len(set(ranked[:5]) & gold_set) / len(gold_set) if gold_set else 0.0,
        "recall_at_10": len(set(ranked) & gold_set) / len(gold_set) if gold_set else 0.0,
        "ndcg_at_5": dcg(5) / idcg(5) if idcg(5) else 0.0,
        "ndcg_at_10": dcg(10) / idcg(10) if idcg(10) else 0.0,
    }


def aggregate_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    return {
        key: float(np.mean([float(row["metrics"][key]) for row in rows]))
        for key in METRIC_KEYS
    }


def build_records(
    *,
    manifest: Sequence[Mapping[str, Any]],
    ce_scores: Mapping[tuple[str, str], float],
    store: QCR3ContextStore,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for source in manifest:
        qa_id = str(source["qa_id"])
        question = str(source["question"])
        candidates_source = sorted(
            source.get("candidates") or [],
            key=lambda item: int(item["r13_rank"]),
        )
        if not candidates_source:
            continue
        uids = [str(candidate["candidate_uid"]) for candidate in candidates_source]
        missing_chunks = [uid for uid in uids if not store.chunk(uid)]
        if missing_chunks:
            raise KeyError(f"{qa_id} 存在未映射到 Chunk 的候选：{missing_chunks[:5]}")
        r13_values = [float(candidate["r13_score"]) for candidate in candidates_source]
        missing_ce = [(qa_id, uid) for uid in uids if (qa_id, uid) not in ce_scores]
        if missing_ce:
            raise KeyError(f"缺少 CE 分数：{missing_ce[:5]}")
        ce_values = [float(ce_scores[(qa_id, uid)]) for uid in uids]
        r13_norm = minmax(r13_values)
        ce_norm = minmax(ce_values)
        f3_scores = store.index.score_f3(question, uids) if store.index is not None else {}

        candidates: List[Dict[str, Any]] = []
        for position, source_candidate in enumerate(candidates_source):
            uid = uids[position]
            candidates.append(
                {
                    "uid": uid,
                    "r13_rank": int(source_candidate["r13_rank"]),
                    "r13_score": float(source_candidate["r13_score"]),
                    "features": [
                        float(r13_norm[position]),
                        float(ce_norm[position]),
                        float(f3_scores.get(uid, 0.5)),
                    ],
                }
            )

        document_ids = source.get("source_document_ids") or []
        document_id = str(document_ids[0]) if document_ids else "unknown"
        records.append(
            {
                "qa_id": qa_id,
                "question": question,
                "document_id": document_id,
                "fold": doc_fold(document_id, OOF_FOLDS),
                "gold_uids": [str(uid) for uid in source.get("gold_uids") or []],
                "candidates": candidates,
            }
        )
    return records


def fit_models(
    records: Sequence[Mapping[str, Any]],
    *,
    seeds: Sequence[int],
) -> List[Any]:
    from xgboost import XGBRanker

    matrix = np.asarray(
        [
            [float(value) for value in candidate["features"]]
            for record in records
            for candidate in record["candidates"]
        ],
        dtype=np.float32,
    )
    labels = np.asarray(
        [
            int(str(candidate["uid"]) in {str(uid) for uid in record["gold_uids"]})
            for record in records
            for candidate in record["candidates"]
        ],
        dtype=np.int32,
    )
    qids = np.repeat(
        np.arange(len(records), dtype=np.int32),
        [len(record["candidates"]) for record in records],
    )
    models = []
    for seed in seeds:
        model = XGBRanker(**XGB_PARAMS, random_state=int(seed))
        model.fit(matrix, labels, qid=qids, verbose=False)
        models.append(model)
    return models


def predict_ensemble(models: Sequence[Any], features: Sequence[Sequence[float]]) -> List[float]:
    if not features:
        return []
    matrix = np.asarray(features, dtype=np.float32)
    predictions = np.vstack(
        [np.asarray(model.predict(matrix), dtype=np.float64) for model in models]
    )
    return [float(value) for value in np.mean(predictions, axis=0).tolist()]


def evaluate_oof(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for fold in range(OOF_FOLDS):
        train = [record for record in records if int(record["fold"]) != fold]
        test = [record for record in records if int(record["fold"]) == fold]
        if not train or not test:
            continue
        models = fit_models(train, seeds=MODEL_SEEDS)
        for record in test:
            features = [candidate["features"] for candidate in record["candidates"]]
            scores = predict_ensemble(models, features)
            ranking = ranking_from_scores(record["candidates"], scores)
            rows.append(
                {
                    "qa_id": record["qa_id"],
                    "metrics": ranking_metrics(ranking, record["gold_uids"]),
                }
            )
        print(f"[OOF] fold {fold + 1}/{OOF_FOLDS} completed", flush=True)
    metrics = aggregate_metrics(rows)
    deltas = {
        key: abs(metrics[key] - expected)
        for key, expected in EXPECTED_FROZEN_OOF.items()
    }
    return {
        "protocol": "document-grouped 5-fold OOF",
        "questions": len(rows),
        "metrics": metrics,
        "expected_frozen_metrics": EXPECTED_FROZEN_OOF,
        "max_abs_delta_vs_frozen_report": max(deltas.values()) if deltas else 0.0,
        "matches_frozen_report": all(delta <= 1e-9 for delta in deltas.values()),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--ce-scores", type=Path, default=DEFAULT_CE_SCORES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--skip-oof", action="store_true")
    args = parser.parse_args()

    started = time.time()
    manifest = load_jsonl(args.manifest)
    ce_rows = load_jsonl(args.ce_scores)
    ce_scores = {
        (str(row["qa_id"]), str(row["candidate_uid"])): float(row["score"])
        for row in ce_rows
    }
    print(
        f"[LOAD] questions={len(manifest)} ce_scores={len(ce_scores)}",
        flush=True,
    )
    store = QCR3ContextStore(args.dataset_dir, args.cache_dir).ensure_loaded()
    records = build_records(
        manifest=manifest,
        ce_scores=ce_scores,
        store=store,
    )
    candidate_instances = sum(len(record["candidates"]) for record in records)
    gold_in_pool = sum(
        bool(set(record["gold_uids"]) & {candidate["uid"] for candidate in record["candidates"]})
        for record in records
    )
    print(
        f"[FEATURES] questions={len(records)} candidates={candidate_instances} "
        f"gold_in_pool={gold_in_pool} features={list(QCR3_FEATURES)}",
        flush=True,
    )
    if len(records) != 1000:
        raise RuntimeError(f"期望 1000 道 SCRQA 问题，实际 {len(records)}")

    oof_report: Dict[str, Any] | None = None
    if not args.skip_oof:
        oof_report = evaluate_oof(records)
        print(
            "[OOF] "
            + " ".join(
                f"{key}={value * 100:.2f}"
                for key, value in oof_report["metrics"].items()
                if key in {"hit_at_1", "hit_at_5", "hit_at_10", "mrr_at_10", "ndcg_at_10"}
            ),
            flush=True,
        )
        print(
            f"[OOF] max_abs_delta={oof_report['max_abs_delta_vs_frozen_report']:.12f} "
            f"matches={oof_report['matches_frozen_report']}",
            flush=True,
        )
        if oof_report["max_abs_delta_vs_frozen_report"] > 1e-6:
            raise RuntimeError(
                "QCR-3 特征未能复现冻结 OOF 结果，请检查上下文与特征实现。"
            )

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob("seed_*.json"):
        stale.unlink()

    models = fit_models(records, seeds=MODEL_SEEDS)
    model_files: List[str] = []
    for seed, model in zip(MODEL_SEEDS, models):
        path = output_dir / f"seed_{seed}.json"
        model.save_model(str(path))
        model_files.append(path.name)
        print(f"[SAVE] {path}", flush=True)

    metadata = {
        "model": "QCR-3",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "features": list(QCR3_FEATURES),
        "candidate_unit": "chunk_uid",
        "context": "Fact/Evidence -> doc_title -> title -> title_path -> content",
        "normalization": {
            "r13_ce_minmax_epsilon": 1e-12,
            "constant_feature_value": 1.0,
            "f3_percentile": "average_rank / (n - 1); n=1 -> 0.5; no active component -> 0.5",
        },
        "training_data": {
            "dataset": "SCRQA-v1.2",
            "questions": len(records),
            "candidate_instances": candidate_instances,
            "gold_in_pool_questions": gold_in_pool,
            "manifest": str(args.manifest.expanduser().resolve()),
            "manifest_sha256": sha256_file(args.manifest),
            "chunks": str((args.dataset_dir / "04_chunks.jsonl").expanduser().resolve()),
            "facts": str((args.dataset_dir / "11_facts.jsonl").expanduser().resolve()),
            "ce_scores": str(args.ce_scores.expanduser().resolve()),
            "ce_scores_sha256": sha256_file(args.ce_scores),
        },
        "model_config": {**XGB_PARAMS, "type": "xgboost.XGBRanker"},
        "seeds": list(MODEL_SEEDS),
        "ensemble": "arithmetic mean of five seed predictions",
        "tie_break": ["-score", "r13_rank", "candidate_uid"],
        "model_files": model_files,
        "oof_verification": oof_report,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    metadata_path = output_dir / "training_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"[DONE] models={len(model_files)} metadata={metadata_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
