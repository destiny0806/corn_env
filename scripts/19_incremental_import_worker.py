#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build one isolated knowledge-base release from a staged PDF job."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kg_clean import config as cfg
from kg_clean.io_utils import read_jsonl
from webapp.kb_ingestion import DocumentIngestionRegistry
from webapp.kb_release import (
    DATASET_DIRNAME,
    MANIFEST_FILE,
    ReleaseError,
    build_layout_manifest,
    create_release_workspace,
    new_release_id,
    safe_release_id,
    target_documents,
    update_release_meta,
    validate_release,
)
from webapp.kb_fact_review import FactReviewStore, build_fact_candidates
from webapp.kb_incremental import (
    merge_incremental_artifacts,
    write_new_document_manifest,
)
from webapp.kb_normalization_review import NormalizationReviewStore


def now_text() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def start_lease_heartbeat(
    registry: DocumentIngestionRegistry,
    *,
    doc_id: int,
    worker_id: str,
    lease_token: str,
) -> tuple[threading.Event, threading.Thread]:
    stop_event = threading.Event()
    interval = max(1, int(registry.lease_seconds) // 3)

    def renew() -> None:
        while not stop_event.wait(interval):
            try:
                registry.heartbeat(
                    doc_id,
                    worker_id=worker_id,
                    lease_token=lease_token,
                )
            except Exception as exc:
                print(
                    f"[LEASE][WARN] doc_id={doc_id} 心跳续租失败：{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

    thread = threading.Thread(target=renew, name=f"lease-{doc_id}", daemon=True)
    thread.start()
    return stop_event, thread


def stop_lease_heartbeat(stop_event: threading.Event, thread: threading.Thread) -> None:
    stop_event.set()
    thread.join(timeout=3)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def valid_layout(path: Path) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(payload.get("pdf_info"), list) and bool(payload["pdf_info"])


def find_middle_layout(raw_root: Path, pdf_stem: str) -> Path | None:
    candidates = sorted(
        raw_root.rglob(f"{pdf_stem}_middle.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for path in candidates:
        if valid_layout(path):
            return path
    return None


def copy_layout(source: Path, target: Path) -> None:
    if not valid_layout(source):
        raise ReleaseError(f"layout.json 无效：{source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    shutil.copy2(source, tmp)
    tmp.replace(target)


def run_mineru(
    *,
    job: Dict[str, Any],
    release_path: Path,
    mineru_bin: str,
    backend: str,
    method: str,
    lang: str,
    timeout: int,
    supplied_layout: str,
    skip_mineru: bool,
) -> Path:
    doc_id = int(job["doc_id"])
    layout_path = release_path / "02_layout" / f"doc_{doc_id:06d}" / "layout.json"
    if supplied_layout:
        source = Path(supplied_layout).expanduser().resolve()
        copy_layout(source, layout_path)
        return layout_path
    if skip_mineru:
        if layout_path.is_file() and valid_layout(layout_path):
            return layout_path
        raise ReleaseError("--skip-mineru 需要已有 release layout 或 --layout")

    pdf = Path(str(job.get("staged_path") or job.get("source_path") or "")).expanduser().resolve()
    if not pdf.is_file():
        raise ReleaseError(f"找不到暂存 PDF：{pdf}")
    batch_dir = release_path / "_mineru_input"
    raw_root = release_path / "01_mineru_raw"
    log_path = release_path / "_logs" / "19_mineru.log"
    batch_dir.mkdir(parents=True, exist_ok=True)
    raw_root.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    staged_pdf = batch_dir / pdf.name
    if staged_pdf.exists():
        staged_pdf.unlink()
    try:
        staged_pdf.hardlink_to(pdf)
    except OSError:
        shutil.copy2(pdf, staged_pdf)

    cmd = [
        mineru_bin,
        "-p", str(batch_dir),
        "-o", str(raw_root),
        "-b", backend,
        "-m", method,
        "-l", lang,
        "-f", "false",
        "-t", "false",
    ]
    print(f"[MINERU] {' '.join(cmd)}", flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n===== {now_text()} =====\n")
        log.write("[CMD] " + " ".join(cmd) + "\n")
        log.flush()
        try:
            process = subprocess.run(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=max(1, timeout),
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        except subprocess.TimeoutExpired as exc:
            raise ReleaseError(f"MinerU 超时，日志：{log_path}") from exc
    if process.returncode != 0:
        raise ReleaseError(f"MinerU 退出码 {process.returncode}，日志：{log_path}")
    middle = find_middle_layout(raw_root, pdf.stem)
    if middle is None:
        raise ReleaseError(f"MinerU 未生成有效 middle.json，日志：{log_path}")
    copy_layout(middle, layout_path)
    return layout_path


def run_command(stage: str, cmd: List[str], *, log_dir: Path, env: Dict[str, str]) -> None:
    log_path = log_dir / f"19_{stage}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[STAGE {stage}] {' '.join(cmd)}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(
            cmd,
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )
    if process.returncode != 0:
        raise ReleaseError(f"阶段 {stage} 失败，退出码 {process.returncode}，日志：{log_path}")


def run_pipeline(
    *,
    release_path: Path,
    manifest_path: Path,
    base_dataset_dir: Path,
    target_doc_ids: List[int],
    job_doc_id: int,
    through_step: int,
    mock: bool,
    rule_only: bool,
    llm_workers: int,
    reuse_normalization: bool,
    full_renormalization: bool,
) -> Dict[str, Any]:
    dataset = release_path / DATASET_DIRNAME
    logs = release_path / "_logs"
    staged_dataset = release_path / "_incremental" / "new_documents"
    staged_manifest = release_path / "_incremental" / "pdf_manifest.new.jsonl"
    if staged_dataset.exists():
        shutil.rmtree(staged_dataset)
    staged_dataset.mkdir(parents=True, exist_ok=True)
    write_new_document_manifest(
        read_jsonl(manifest_path),
        job_doc_id=job_doc_id,
        output_path=staged_manifest,
    )

    stage_env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "KG_OUTPUT_ROOT": str(staged_dataset),
        "KG_MINERU_ROOT_DIR": str(release_path / "02_layout"),
    }
    release_env = {
        **stage_env,
        "KG_OUTPUT_ROOT": str(dataset),
    }

    def script(name: str) -> str:
        return str(ROOT / "scripts" / name)

    run_command(
        "01",
        [sys.executable, script("01_register_documents.py"), "--input", str(release_path / "02_layout"),
         "--output", str(staged_dataset), "--manifest", str(staged_manifest), "--doc-id-start", "1", "--force"],
        log_dir=logs,
        env=stage_env,
    )
    stage02 = [sys.executable, script("02_judge_title_levels.py"), "--output", str(staged_dataset)]
    if rule_only:
        stage02.append("--rule-only")
    run_command("02", stage02, log_dir=logs, env=stage_env)
    run_command("03", [sys.executable, script("03_build_structure.py"), "--output", str(staged_dataset)], log_dir=logs, env=stage_env)
    run_command("04", [sys.executable, script("04_build_chunks.py"), "--output", str(staged_dataset)], log_dir=logs, env=stage_env)

    stage05 = [sys.executable, script("05_extract_keypoints.py"), "--output", str(staged_dataset), "--workers", str(llm_workers)]
    if mock:
        stage05.append("--mock")
    run_command("05", stage05, log_dir=logs, env=stage_env)

    stage06 = [sys.executable, script("06_extract_evidence.py"), "--output", str(staged_dataset), "--workers", str(llm_workers)]
    if mock:
        stage06.append("--mock")
    run_command("06", stage06, log_dir=logs, env=stage_env)

    stage07 = [sys.executable, script("07_extract_triples.py"), "--output", str(staged_dataset), "--workers", str(llm_workers), "--resume"]
    if mock:
        stage07.append("--mock")
    run_command("07", stage07, log_dir=logs, env=stage_env)

    keep_doc_ids = sorted({int(value) for value in target_doc_ids if int(value) != int(job_doc_id)})
    merge_summary = merge_incremental_artifacts(
        base_dataset=base_dataset_dir,
        staged_dataset=staged_dataset,
        release_dataset=dataset,
        keep_doc_ids=keep_doc_ids,
        new_doc_ids=[int(job_doc_id)],
    )
    print(
        "[INCREMENTAL] "
        f"reused_docs={merge_summary['reused_document_count']} "
        f"extracted_docs={merge_summary['extracted_doc_ids']} "
        "old_artifacts_unchanged=true",
        flush=True,
    )

    if through_step < 8:
        return merge_summary
    base_normalization = base_dataset_dir / "10_normalization_result"
    if not full_renormalization and base_normalization.is_dir():
        run_command(
            "20",
            [
                sys.executable,
                script("20_incremental_normalize.py"),
                "--output",
                str(dataset),
                "--base-output",
                str(base_dataset_dir),
            ],
            log_dir=logs,
            env=release_env,
        )
    else:
        run_command("08", [sys.executable, script("08_prepare_normalization_inputs.py"), "--output", str(dataset)], log_dir=logs, env=release_env)
        run_command("09", [sys.executable, script("09_hac_cluster.py"), "--output-root", str(dataset), "--names", "all"], log_dir=logs, env=release_env)
        stage10 = [sys.executable, script("10_llm_normalize_clusters.py"), "--output", str(dataset), "--workers", str(llm_workers)]
        if not reuse_normalization:
            stage10.append("--overwrite")
        if mock:
            stage10.append("--mock")
        run_command("10", stage10, log_dir=logs, env=release_env)
    run_command("11", [sys.executable, script("11_build_facts.py"), "--output", str(dataset)], log_dir=logs, env=release_env)
    run_command("12", [sys.executable, script("12_build_vector_inputs.py"), "--output", str(dataset)], log_dir=logs, env=release_env)
    return merge_summary


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    dataset = Path(args.dataset_dir or os.getenv("WEB_KB_DATASET_DIR") or cfg.OUTPUT_ROOT).expanduser().resolve()
    import_dir = Path(args.import_dir or os.getenv("WEB_KB_IMPORT_DIR") or dataset.parent / "05_ingest").expanduser().resolve()
    manifest = Path(args.manifest_path or os.getenv("WEB_KB_MANIFEST_PATH") or dataset.parent / "00_manifest" / "pdf_manifest.jsonl").expanduser().resolve()
    return dataset, import_dir, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="消费 staged 文献并构建隔离发布目录")
    parser.add_argument("--dataset-dir", default="")
    parser.add_argument("--import-dir", default="")
    parser.add_argument("--manifest-path", default="")
    parser.add_argument("--release-root", default="")
    parser.add_argument("--release-id", default="")
    parser.add_argument("--doc-id", type=int, default=0)
    parser.add_argument("--worker-id", default="", help="可选；默认自动生成，续跑时沿用原 worker")
    parser.add_argument("--lease-token", default="", help="--doc-id 续跑 processing 任务时必须提供")
    parser.add_argument("--layout", default="", help="跳过 MinerU，使用指定 layout.json")
    parser.add_argument("--skip-mineru", action="store_true")
    parser.add_argument("--mineru-bin", default=os.getenv("KG_MINERU_BIN", "mineru"))
    parser.add_argument("--mineru-backend", default="pipeline")
    parser.add_argument("--mineru-method", default="txt", choices=["auto", "txt", "ocr"])
    parser.add_argument("--mineru-lang", default="ch")
    parser.add_argument("--mineru-timeout", type=int, default=7200)
    parser.add_argument("--through", type=int, default=12, choices=[7, 12], help="构建到 07 或完整构建到 12")
    parser.add_argument("--mock", action="store_true", help="05/06/07/10 使用 mock，不调用 LLM")
    parser.add_argument("--rule-only", action="store_true", help="02 只使用规则标题层级")
    parser.add_argument(
        "--reuse-normalization",
        action="store_true",
        help="复用旧 10 步 cluster_id 断点；仅当聚类结果未重排时使用，默认全量重算 10",
    )
    parser.add_argument(
        "--full-renormalization",
        action="store_true",
        help="忽略旧词表，执行完整的 08/09/10 重聚类；默认对已有活动库执行 20 增量归一化",
    )
    parser.add_argument("--llm-workers", type=int, default=int(os.getenv("KG_LLM_WORKERS", "6")))
    parser.add_argument("--execute", action="store_true", help="实际领取任务并执行；默认只展示计划")
    args = parser.parse_args()

    dataset_dir, import_dir, manifest_path = resolve_paths(args)
    registry = DocumentIngestionRegistry(dataset_dir, import_dir=import_dir, manifest_path=manifest_path)
    release_root_value = args.release_root or os.getenv("WEB_KB_RELEASE_ROOT", "").strip()
    release_root = Path(release_root_value).expanduser().resolve() if release_root_value else import_dir / "releases"
    release_id = safe_release_id(args.release_id) if args.release_id else new_release_id()

    if not args.execute:
        staged = registry.list_jobs(status="staged", limit=1)["items"]
        if args.doc_id:
            job = registry.get_job(args.doc_id)["document"]
        else:
            job = staged[0] if staged else None
        print(json.dumps(
            {
                "execute": False,
                "dataset_dir": str(dataset_dir),
                "import_dir": str(import_dir),
                "release_root": str(release_root),
                "release_id": release_id,
                "job": job,
                "note": "加 --execute 才会领取任务并写入 release workspace",
            },
            ensure_ascii=False,
            indent=2,
        ))
        return 0

    worker_id = str(args.worker_id or f"worker-{uuid.uuid4().hex[:8]}").strip()
    lease_token = str(args.lease_token or "").strip()
    if args.doc_id:
        job = registry.get_job(args.doc_id)["document"]
        if job.get("status") != "processing":
            raise ReleaseError(f"doc_id={args.doc_id} 当前为 {job.get('status')}，只有 processing 可续跑")
        if not lease_token:
            raise ReleaseError(
                "续跑 processing 任务必须提供原任务的 --lease-token；"
                "若令牌已丢失，请先回收超时任务，再重新领取"
            )
        worker_id = str(args.worker_id or job.get("worker_id") or "").strip()
        if not worker_id:
            raise ReleaseError("续跑 processing 任务需要 --worker-id 或原任务 worker_id")
    else:
        claimed_payload = registry.claim_next_job(worker_id=worker_id)
        claimed = claimed_payload["claimed"]
        if claimed is None:
            print(json.dumps({"ok": True, "claimed": None, "message": "没有 staged 任务"}, ensure_ascii=False))
            return 0
        job = claimed
        lease_token = str(claimed_payload["lease_token"] or "")
        if not lease_token:
            raise ReleaseError("领取任务后未获得租约令牌，已中止构建")

    release_path = release_root / release_id
    heartbeat_stop, heartbeat_thread = start_lease_heartbeat(
        registry,
        doc_id=int(job["doc_id"]),
        worker_id=worker_id,
        lease_token=lease_token,
    )
    try:
        target_rows = target_documents(registry.snapshot(), job)
        layout_path = release_path / "02_layout" / f"doc_{int(job['doc_id']):06d}" / "layout.json"
        manifest_rows = build_layout_manifest(dataset_dir, target_rows, job, layout_path)
        release_path = create_release_workspace(
            dataset_dir,
            release_root,
            release_id,
            target_rows=target_rows,
            manifest_rows=manifest_rows,
            job_doc=job,
        )
        update_release_meta(
            release_path,
            state="building",
            job_doc_id=int(job["doc_id"]),
            target_doc_ids=[int(row["doc_id"]) for row in target_rows],
        )
        layout_path = run_mineru(
            job=job,
            release_path=release_path,
            mineru_bin=args.mineru_bin,
            backend=args.mineru_backend,
            method=args.mineru_method,
            lang=args.mineru_lang,
            timeout=args.mineru_timeout,
            supplied_layout=args.layout,
            skip_mineru=args.skip_mineru,
        )
        update_release_meta(release_path, mineru_layout=str(layout_path))
        incremental_summary = run_pipeline(
            release_path=release_path,
            manifest_path=release_path / MANIFEST_FILE,
            base_dataset_dir=dataset_dir,
            target_doc_ids=[int(row["doc_id"]) for row in target_rows],
            job_doc_id=int(job["doc_id"]),
            through_step=args.through,
            mock=args.mock,
            rule_only=args.rule_only,
            llm_workers=max(1, args.llm_workers),
            reuse_normalization=args.reuse_normalization,
            full_renormalization=args.full_renormalization,
        )
        update_release_meta(release_path, incremental_reuse=incremental_summary)
        validation = validate_release(
            release_path,
            expected_doc_ids=[int(row["doc_id"]) for row in target_rows],
            through_step=args.through,
        )
        if not validation["ok"]:
            raise ReleaseError("release 完整性校验失败：" + "；".join(validation["errors"][:5]))
        normalization_summary = (
            NormalizationReviewStore(release_root).summary(release_id)
            if args.through >= 11
            else {"ok": True, "total": 0, "pending": 0, "applied": False}
        )
        normalization_pending = int(normalization_summary.get("pending") or 0)
        if args.through >= 11 and not normalization_pending:
            candidate_result = build_fact_candidates(release_path, base_dataset_dir=dataset_dir)
            review_summary = FactReviewStore(release_root).summary(release_id)
        elif normalization_pending:
            candidate_result = {
                "ok": True,
                "candidate_count": 0,
                "skipped": "normalization_review_required",
            }
            review_summary = {"ok": True, "total": 0, "pending": 0}
        else:
            candidate_result = {"ok": True, "candidate_count": 0, "skipped": "through_step_before_11"}
            review_summary = {"ok": True, "total": 0, "pending": 0}
        if normalization_pending:
            update_release_meta(
                release_path,
                state="review_required",
                prepared_at=None,
                review_required_at=now_text(),
                review_stage="normalization",
                validation=validation,
                dataset_dir=str(release_path / DATASET_DIRNAME),
                normalization_review=normalization_summary,
                review_candidate_count=normalization_pending,
                review_pending=normalization_pending,
            )
            prepared = registry.mark_review_required(
                int(job["doc_id"]),
                release_id=release_id,
                artifacts_dir=str(release_path),
                candidate_count=normalization_pending,
                review_kind="normalization",
                worker_id=worker_id,
                lease_token=lease_token,
            )
        elif review_summary.get("total"):
            update_release_meta(
                release_path,
                state="review_required",
                prepared_at=None,
                review_required_at=now_text(),
                review_stage="facts",
                validation=validation,
                dataset_dir=str(release_path / DATASET_DIRNAME),
                normalization_review=normalization_summary,
                review_candidate_count=int(review_summary.get("total") or 0),
                review_pending=int(review_summary.get("pending") or 0),
            )
            prepared = registry.mark_review_required(
                int(job["doc_id"]),
                release_id=release_id,
                artifacts_dir=str(release_path),
                candidate_count=int(review_summary.get("total") or 0),
                review_kind="facts",
                worker_id=worker_id,
                lease_token=lease_token,
            )
        else:
            update_release_meta(
                release_path,
                state="prepared",
                prepared_at=now_text(),
                validation=validation,
                dataset_dir=str(release_path / DATASET_DIRNAME),
                review_state="not_required",
                review_stage="none",
                normalization_review=normalization_summary,
                review_candidate_count=0,
            )
            prepared = registry.mark_prepared(
                int(job["doc_id"]),
                release_id=release_id,
                artifacts_dir=str(release_path),
                worker_id=worker_id,
                lease_token=lease_token,
            )
        print(json.dumps(
            {
                "ok": True,
                "release_id": release_id,
                "release_path": str(release_path),
                "job": prepared["document"],
                "validation": validation,
                "review": review_summary,
                "normalization_review": normalization_summary,
                "review_generation": candidate_result,
            },
            ensure_ascii=False,
            indent=2,
        ))
        return 0
    except Exception as exc:
        if release_path.is_dir():
            try:
                update_release_meta(release_path, state="failed", failed_at=now_text(), error=str(exc))
            except Exception:
                pass
        try:
            registry.mark_failed(
                int(job["doc_id"]),
                str(exc),
                worker_id=worker_id,
                lease_token=lease_token,
            )
        except Exception as lease_exc:
            print(
                f"[LEASE][WARN] doc_id={job['doc_id']} 未能标记失败：{type(lease_exc).__name__}: {lease_exc}",
                file=sys.stderr,
            )
        print(f"[FAILED] {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1
    finally:
        stop_lease_heartbeat(heartbeat_stop, heartbeat_thread)


if __name__ == "__main__":
    raise SystemExit(main())
