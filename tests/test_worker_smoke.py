from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
import importlib.util
import io
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from kg_clean.io_utils import read_json, read_jsonl
from webapp.kb_ingestion import DocumentIngestionRegistry
from webapp.kb_release import read_release, release_dir


ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def seed_existing_document(dataset: Path, layout_path: Path) -> None:
    write_json(
        dataset / "01_documents.json",
        [{
            "doc_id": 1,
            "doc_title": "既有文献",
            "source_name": "existing.pdf",
            "source_layout_path": str(layout_path),
        }],
    )
    write_jsonl(dataset / "01_blocks.jsonl", [])
    write_jsonl(dataset / "02_title_levels.jsonl", [])
    write_json(
        dataset / "03_structure.json",
        {"documents": [{"doc_id": 1, "doc_title": "既有文献", "paragraphs": [], "tree": {}}]},
    )
    write_jsonl(
        dataset / "04_chunks.jsonl",
        [{"doc_id": 1, "chunk_id": 1, "chunk_uid": "1_1", "content": "旧文献冻结块"}],
    )
    write_jsonl(
        dataset / "05_keypoints.jsonl",
        [{"doc_id": 1, "chunk_id": 1, "keypoint_id": 1, "chunk_uid": "1_1", "keypoint_uid": "1_1_1", "summary": "旧知识点"}],
    )
    write_jsonl(
        dataset / "06_evidence.jsonl",
        [{
            "doc_id": 1,
            "chunk_id": 1,
            "keypoint_id": 1,
            "evidence_id": 1,
            "chunk_uid": "1_1",
            "keypoint_uid": "1_1_1",
            "evidence_uid": "1_1_1_1",
            "text": "旧证据句",
        }],
    )
    write_jsonl(
        dataset / "07_triple_mentions.jsonl",
        [{
            "doc_id": 1,
            "chunk_id": 1,
            "keypoint_id": 1,
            "evidence_id": 1,
            "triple_id": 1,
            "chunk_uid": "1_1",
            "keypoint_uid": "1_1_1",
            "evidence_uid": "1_1_1_1",
            "triple_uid": "1_1_1_1_1",
        }],
    )


class WorkerSmokeTest(unittest.TestCase):
    def test_worker_stops_for_normalization_review_before_fact_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "03_dataset"
            dataset.mkdir()
            write_json(dataset / "01_documents.json", [])
            layout_path = root / "layout.json"
            layout_path.write_text(
                json.dumps({
                    "pdf_info": [{
                        "para_blocks": [
                            {"type": "title", "content": "归一化测试文献"},
                            {"type": "text", "content": "玉米南方锈病在高温高湿条件下容易流行。" * 30},
                        ]
                    }]
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            registry = DocumentIngestionRegistry(
                dataset,
                import_dir=root / "05_ingest",
                manifest_path=root / "manifest.jsonl",
            )
            job = registry.stage_upload("归一化测试.pdf", b"%PDF-1.4\nnormalization worker")
            doc_id = int(job["document"]["doc_id"])

            spec = importlib.util.spec_from_file_location(
                "incremental_import_worker_test",
                ROOT / "scripts" / "19_incremental_import_worker.py",
            )
            worker = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(worker)

            def fake_pipeline(**kwargs):
                release_path = Path(kwargs["release_path"])
                result_dir = release_path / "03_dataset" / "10_normalization_result"
                result_dir.mkdir(parents=True, exist_ok=True)
                write_jsonl(
                    result_dir / "10_normalization_review.jsonl",
                    [{
                        "category": "diseases",
                        "term": "南方玉米锈病",
                        "normalized_term": "南方玉米锈病",
                        "canonical": "玉米南方锈病",
                        "reason": "数值签名不一致",
                        "numeric_signature": [],
                    }],
                )
                return {
                    "ok": True,
                    "reused_document_count": 0,
                    "extracted_document_count": 1,
                    "reused_doc_ids": [],
                    "extracted_doc_ids": [doc_id],
                }

            argv = [
                "19_incremental_import_worker.py",
                "--dataset-dir", str(dataset),
                "--import-dir", str(root / "05_ingest"),
                "--manifest-path", str(root / "manifest.jsonl"),
                "--release-root", str(root / "releases"),
                "--layout", str(layout_path),
                "--through", "12",
                "--mock",
                "--rule-only",
                "--execute",
            ]
            with (
                patch.object(worker, "run_pipeline", side_effect=fake_pipeline),
                patch.object(
                    worker,
                    "validate_release",
                    return_value={"ok": True, "errors": [], "counts": {"documents": 1}},
                ),
                patch.object(sys, "argv", argv),
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(worker.main(), 0)

            reviewed = registry.get_job(doc_id)["document"]
            self.assertEqual(reviewed["status"], "review_required")
            self.assertEqual(reviewed["review_kind"], "normalization")
            self.assertEqual(reviewed["review_candidate_count"], 1)
            release_path = release_dir(root / "releases", reviewed["release_id"])
            self.assertEqual(read_release(release_path)["review_stage"], "normalization")
            self.assertFalse((release_path / "review" / "fact_candidates.jsonl").exists())

            switched = registry.update_review_stage(
                doc_id,
                release_id=reviewed["release_id"],
                review_kind="facts",
                candidate_count=2,
            )["document"]
            self.assertEqual(switched["review_kind"], "facts")
            self.assertEqual(switched["review_candidate_count"], 2)

    def test_worker_reextracts_only_the_new_document(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "03_dataset"
            dataset.mkdir()
            old_layout = root / "old_layout.json"
            old_layout.write_text(json.dumps({"pdf_info": []}), encoding="utf-8")
            seed_existing_document(dataset, old_layout)
            manifest = root / "manifest.jsonl"
            write_jsonl(
                manifest,
                [{
                    "doc_id": 1,
                    "pdf_name": "existing.pdf",
                    "source_name": "existing.pdf",
                    "layout_path": str(old_layout),
                    "source_layout_path": str(old_layout),
                }],
            )
            layout = {
                "pdf_info": [{
                    "para_blocks": [
                        {"type": "title", "content": "新增文献"},
                        {"type": "text", "content": "玉米南方锈病在高温高湿条件下容易流行。" * 30},
                    ]
                }]
            }
            layout_path = root / "layout.json"
            layout_path.write_text(json.dumps(layout, ensure_ascii=False), encoding="utf-8")
            registry = DocumentIngestionRegistry(
                dataset,
                import_dir=root / "05_ingest",
                manifest_path=manifest,
            )
            job = registry.stage_upload("新增文献.pdf", b"%PDF-1.4\nincremental worker")
            new_doc_id = int(job["document"]["doc_id"])
            self.assertEqual(new_doc_id, 2)
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "19_incremental_import_worker.py"),
                    "--dataset-dir", str(dataset),
                    "--import-dir", str(root / "05_ingest"),
                    "--manifest-path", str(manifest),
                    "--release-root", str(root / "releases"),
                    "--layout", str(layout_path),
                    "--through", "7",
                    "--mock",
                    "--rule-only",
                    "--execute",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            prepared = registry.get_job(new_doc_id)["document"]
            self.assertEqual(prepared["status"], "prepared")
            release_path = release_dir(root / "releases", prepared["release_id"])
            release_dataset = release_path / "03_dataset"
            meta = read_release(release_path)
            self.assertEqual(meta["incremental_reuse"]["reused_doc_ids"], [1])
            self.assertEqual(meta["incremental_reuse"]["extracted_doc_ids"], [2])
            for name in [
                "01_blocks.jsonl",
                "02_title_levels.jsonl",
                "04_chunks.jsonl",
                "05_keypoints.jsonl",
                "06_evidence.jsonl",
                "07_triple_mentions.jsonl",
            ]:
                base_old = [row for row in read_jsonl(dataset / name) if int(row["doc_id"]) == 1]
                release_old = [row for row in read_jsonl(release_dataset / name) if int(row["doc_id"]) == 1]
                self.assertEqual(base_old, release_old, name)
            chunks = read_jsonl(release_dataset / "04_chunks.jsonl")
            self.assertEqual({int(row["doc_id"]) for row in chunks}, {1, 2})
            self.assertEqual(read_json(release_dataset / "01_documents.json")[1]["doc_id"], 2)

    def test_worker_builds_prepared_release_without_external_models(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "03_dataset"
            dataset.mkdir()
            (dataset / "01_documents.json").write_text("[]", encoding="utf-8")
            layout = {
                "pdf_info": [{
                    "para_blocks": [
                        {"type": "title", "content": "测试文献"},
                        {"type": "text", "content": "玉米南方锈病在高温高湿条件下容易流行。" * 30},
                    ]
                }]
            }
            layout_path = root / "layout.json"
            layout_path.write_text(json.dumps(layout, ensure_ascii=False), encoding="utf-8")
            registry = DocumentIngestionRegistry(
                dataset,
                import_dir=root / "05_ingest",
                manifest_path=root / "missing_manifest.jsonl",
            )
            job = registry.stage_upload("测试文献.pdf", b"%PDF-1.4\nworker smoke")
            doc_id = job["document"]["doc_id"]
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "19_incremental_import_worker.py"),
                    "--dataset-dir", str(dataset),
                    "--import-dir", str(root / "05_ingest"),
                    "--manifest-path", str(root / "missing_manifest.jsonl"),
                    "--release-root", str(root / "releases"),
                    "--layout", str(layout_path),
                    "--through", "7",
                    "--mock",
                    "--rule-only",
                    "--execute",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            prepared = registry.get_job(doc_id)["document"]
            self.assertEqual(prepared["status"], "prepared")
            meta = read_release(release_dir(root / "releases", prepared["release_id"]))
            self.assertEqual(meta["state"], "prepared")
            self.assertTrue(meta["validation"]["ok"])


if __name__ == "__main__":
    unittest.main()
