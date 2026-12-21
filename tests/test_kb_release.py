from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from webapp.kb_release import (
    ReleaseError,
    create_release_workspace,
    list_releases,
    target_documents,
    validate_release,
)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class ReleaseWorkspaceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dataset = self.root / "03_dataset"
        self.dataset.mkdir()
        write_json(
            self.dataset / "01_documents.json",
            [{"doc_id": 1, "source_name": "old.pdf", "doc_title": "old"}],
        )
        write_jsonl(
            self.dataset / "02_title_levels.jsonl",
            [{"doc_id": 1, "block_id": 1, "is_title": True, "title_level": 1}],
        )
        write_json(self.dataset / "03_structure.json", {"documents": []})
        write_jsonl(
            self.dataset / "04_chunks.jsonl",
            [{"doc_id": 1, "chunk_uid": "1_1"}],
        )
        write_jsonl(
            self.dataset / "05_keypoints.jsonl",
            [{"doc_id": 1, "chunk_uid": "1_1", "keypoint_uid": "1_1_1"}],
        )
        write_jsonl(
            self.dataset / "06_evidence.jsonl",
            [{
                "doc_id": 1,
                "chunk_uid": "1_1",
                "keypoint_uid": "1_1_1",
                "evidence_uid": "1_1_1_1",
            }],
        )
        write_jsonl(
            self.dataset / "07_triple_mentions.jsonl",
            [{
                "doc_id": 1,
                "evidence_uid": "1_1_1_1",
                "triple_uid": "1_1_1_1_1",
            }],
        )
        write_jsonl(
            self.dataset / "11_facts.jsonl",
            [{
                "fact_id": 1,
                "source_doc_ids": [1],
                "source_evidence_uids": ["1_1_1_1"],
                "source_chunk_uids": ["1_1"],
                "source_triple_uids": ["1_1_1_1_1"],
            }],
        )
        self.job = {
            "doc_id": 2,
            "file_name": "old.pdf",
            "sha256": "b" * 64,
            "size": 10,
            "status": "processing",
            "revision_of": 1,
            "staged_path": str(self.root / "new.pdf"),
        }

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_revision_excludes_old_document(self) -> None:
        rows = [
            {"doc_id": 1, "file_name": "old.pdf", "status": "active", "revision_of": None},
            self.job,
        ]
        target = target_documents(rows, self.job)
        self.assertEqual([row["doc_id"] for row in target], [2])

    def test_newer_active_blocks_restoring_old_document(self) -> None:
        old_job = dict(self.job, doc_id=1, revision_of=None)
        rows = [
            old_job,
            {"doc_id": 2, "file_name": "old.pdf", "status": "active", "revision_of": 1},
        ]
        with self.assertRaises(ReleaseError):
            target_documents(rows, old_job)

    def test_create_and_validate_release(self) -> None:
        for dirname in ("_logs", "_debug", "_checkpoints", "_compat", "_quarantine_old"):
            (self.dataset / dirname).mkdir()
            (self.dataset / dirname / "ignored.txt").write_text("ignored", encoding="utf-8")
        (self.dataset / "_audit").mkdir()
        (self.dataset / "_audit" / "quality.jsonl").write_text("", encoding="utf-8")
        manifest = [{
            "doc_id": 1,
            "pdf_name": "old.pdf",
            "layout_path": str(self.root / "layout.json"),
        }]
        release_path = create_release_workspace(
            self.dataset,
            self.root / "releases",
            "release_test_001",
            target_rows=[{"doc_id": 1}],
            manifest_rows=manifest,
            job_doc={"doc_id": 1},
        )
        result = validate_release(release_path, expected_doc_ids=[1], through_step=12)
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["counts"]["facts"], 1)
        for dirname in ("_logs", "_debug", "_checkpoints", "_compat", "_quarantine_old"):
            self.assertFalse((release_path / "03_dataset" / dirname).exists(), dirname)
        self.assertTrue((release_path / "03_dataset" / "_audit" / "quality.jsonl").is_file())
        self.assertEqual(list_releases(self.root / "releases")[0]["release_id"], "release_test_001")


if __name__ == "__main__":
    unittest.main()
