from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from webapp.kb_incremental import (
    IncrementalMergeError,
    assert_reused_documents_unchanged,
    merge_incremental_artifacts,
    write_new_document_manifest,
)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def seed_dataset(dataset: Path, doc_id: int, *, marker: str = "") -> None:
    uid = f"{doc_id}_{marker or doc_id}"
    write_json(
        dataset / "01_documents.json",
        [{"doc_id": doc_id, "doc_title": f"doc-{doc_id}", "num_blocks": 1}],
    )
    write_jsonl(
        dataset / "01_blocks.jsonl",
        [{"doc_id": doc_id, "block_id": 1, "page_idx": 1, "order": 1, "text": f"block-{uid}"}],
    )
    write_jsonl(
        dataset / "02_title_levels.jsonl",
        [{"doc_id": doc_id, "block_id": 1, "is_title": True, "title_level": 1}],
    )
    write_json(
        dataset / "03_structure.json",
        {"documents": [{"doc_id": doc_id, "doc_title": f"doc-{doc_id}", "paragraphs": [uid]}]},
    )
    write_jsonl(
        dataset / "04_chunks.jsonl",
        [{"doc_id": doc_id, "chunk_id": 1, "chunk_uid": uid, "content": f"chunk-{uid}"}],
    )
    write_jsonl(
        dataset / "05_keypoints.jsonl",
        [{"doc_id": doc_id, "chunk_id": 1, "keypoint_id": 1, "chunk_uid": uid, "keypoint_uid": uid + "_1"}],
    )
    write_jsonl(
        dataset / "06_evidence.jsonl",
        [{
            "doc_id": doc_id,
            "chunk_id": 1,
            "keypoint_id": 1,
            "evidence_id": 1,
            "chunk_uid": uid,
            "keypoint_uid": uid + "_1",
            "evidence_uid": uid + "_1_1",
        }],
    )
    write_jsonl(
        dataset / "07_triple_mentions.jsonl",
        [{
            "doc_id": doc_id,
            "chunk_id": 1,
            "keypoint_id": 1,
            "evidence_id": 1,
            "triple_id": 1,
            "chunk_uid": uid,
            "keypoint_uid": uid + "_1",
            "evidence_uid": uid + "_1_1",
            "triple_uid": uid + "_1_1_1",
        }],
    )


class IncrementalReuseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.base = self.root / "base"
        self.staged = self.root / "staged"
        self.release = self.root / "release"
        self.base.mkdir()
        self.staged.mkdir()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _copy_base_to_release(self) -> None:
        shutil.copytree(self.base, self.release)

    def test_new_document_is_merged_without_touching_old_artifacts(self) -> None:
        seed_dataset(self.base, 1, marker="old-sentinel")
        seed_dataset(self.staged, 2, marker="new")
        self._copy_base_to_release()
        before_evidence = [
            row for row in map(json.loads, (self.base / "06_evidence.jsonl").read_text(encoding="utf-8").splitlines()) if row
        ]

        summary = merge_incremental_artifacts(
            base_dataset=self.base,
            staged_dataset=self.staged,
            release_dataset=self.release,
            keep_doc_ids=[1],
            new_doc_ids=[2],
        )

        self.assertTrue(summary["ok"])
        self.assertEqual(summary["reused_doc_ids"], [1])
        self.assertEqual(summary["extracted_doc_ids"], [2])
        documents = json.loads((self.release / "01_documents.json").read_text(encoding="utf-8"))
        self.assertEqual([row["doc_id"] for row in documents], [1, 2])
        after_evidence = [
            row for row in map(json.loads, (self.release / "06_evidence.jsonl").read_text(encoding="utf-8").splitlines()) if row
        ]
        old_after = [row for row in after_evidence if row["doc_id"] == 1]
        self.assertEqual(old_after, before_evidence)
        self.assertEqual({row["doc_id"] for row in after_evidence}, {1, 2})

        assert_reused_documents_unchanged(
            base_dataset=self.base,
            merged_dataset=self.release,
            keep_doc_ids=[1],
        )

    def test_replaced_document_is_removed_while_other_old_documents_are_reused(self) -> None:
        seed_dataset(self.base, 1)
        seed_dataset(self.staged, 2)
        # Build a two-document base through a throwaway merge.
        two_docs = self.root / "two-docs"
        shutil.copytree(self.base, two_docs)
        merge_incremental_artifacts(
            base_dataset=self.base,
            staged_dataset=self.staged,
            release_dataset=two_docs,
            keep_doc_ids=[1],
            new_doc_ids=[2],
        )
        # Staging a revision only extracts doc 3 when doc 2 is replaced.
        revision_stage = self.root / "revision-stage"
        revision_stage.mkdir()
        seed_dataset(revision_stage, 3, marker="revision")

        release = self.root / "revision-release"
        shutil.copytree(two_docs, release)
        summary = merge_incremental_artifacts(
            base_dataset=two_docs,
            staged_dataset=revision_stage,
            release_dataset=release,
            keep_doc_ids=[1],
            new_doc_ids=[3],
        )

        self.assertEqual(summary["reused_doc_ids"], [1])
        documents = json.loads((release / "01_documents.json").read_text(encoding="utf-8"))
        self.assertEqual([row["doc_id"] for row in documents], [1, 3])
        triples = [
            json.loads(line)
            for line in (release / "07_triple_mentions.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        self.assertEqual({row["doc_id"] for row in triples}, {1, 3})

    def test_manifest_contains_only_the_staged_job(self) -> None:
        output = self.root / "new-manifest.jsonl"
        selected = write_new_document_manifest(
            [{"doc_id": 1}, {"doc_id": 2}, {"doc_id": 3}],
            job_doc_id=2,
            output_path=output,
        )
        self.assertEqual([row["doc_id"] for row in selected], [2])
        self.assertEqual(len(output.read_text(encoding="utf-8").splitlines()), 1)
        with self.assertRaises(IncrementalMergeError):
            write_new_document_manifest([{"doc_id": 1}], job_doc_id=2, output_path=output)


if __name__ == "__main__":
    unittest.main()
