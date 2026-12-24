from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from kg_clean.io_utils import read_jsonl
from webapp import server
from webapp.kb_fact_review import (
    FactReviewError,
    FactReviewStore,
    assert_release_review_ready,
    build_fact_candidates,
)
from webapp.kb_release import ReleaseError


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def fact(
    fact_id: int,
    s: str,
    p: str,
    o: str,
    *,
    evidence: str,
    triple: str,
    chunk: str,
    doc_id: int,
    qualifiers: dict | None = None,
) -> dict:
    qualifiers = qualifiers or {"location": "", "time": "", "crop": "", "disease": ""}
    key = f"{s}||{p}||{o}||location={qualifiers.get('location', '')}||time={qualifiers.get('time', '')}||crop={qualifiers.get('crop', '')}||disease={qualifiers.get('disease', '')}"
    return {
        "fact_id": fact_id,
        "fact_key": key,
        "s": s,
        "p": p,
        "o": o,
        "qualifiers": qualifiers,
        "source_triple_uids": [triple],
        "source_evidence_uids": [evidence],
        "source_keypoint_uids": [],
        "source_chunk_uids": [chunk],
        "source_doc_ids": [doc_id],
        "evidence_texts": [f"{s}{p}{o}的证据"],
        "source_count": 1,
    }


class FactReviewTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.base = self.root / "base"
        self.release_root = self.root / "releases"
        self.release = self.release_root / "release_review_001"
        self.dataset = self.release / "03_dataset"
        for path in (self.base, self.dataset):
            path.mkdir(parents=True)

        documents = [
            {"doc_id": 1, "doc_title": "基础文献"},
            {"doc_id": 2, "doc_title": "新增文献"},
        ]
        chunks = [
            {"doc_id": 1, "chunk_uid": "1_1", "title": "防治", "title_path": ["病害", "防治"]},
            {"doc_id": 2, "chunk_uid": "2_1", "title": "剂量", "title_path": ["药剂", "剂量"]},
        ]
        evidence = [
            {
                "doc_id": 1,
                "chunk_uid": "1_1",
                "evidence_uid": "1_1_1_1",
                "text": "基础证据：20% 处理防效为 80%。",
                "pdf_page_start": 3,
                "pdf_page_end": 3,
            },
            {
                "doc_id": 2,
                "chunk_uid": "2_1",
                "evidence_uid": "2_1_1_1",
                "text": "新增证据：30% 处理防效为 85%。",
                "pdf_page_start": 7,
                "pdf_page_end": 7,
            },
        ]
        triples = [
            {"doc_id": 1, "triple_uid": "1_1_1_1_1"},
            {"doc_id": 2, "triple_uid": "2_1_1_1_1"},
        ]
        write_json(self.dataset / "01_documents.json", documents)
        write_jsonl(self.dataset / "04_chunks.jsonl", chunks)
        write_jsonl(self.dataset / "06_evidence.jsonl", evidence)
        write_jsonl(self.dataset / "07_triple_mentions.jsonl", triples)
        write_json(self.base / "01_documents.json", documents[:1])
        write_jsonl(self.base / "04_chunks.jsonl", chunks[:1])
        write_jsonl(self.base / "06_evidence.jsonl", evidence[:1])
        write_jsonl(self.base / "07_triple_mentions.jsonl", triples[:1])

        self.base_fact = fact(
            7,
            "药剂A",
            "剂量为",
            "20%",
            evidence="1_1_1_1",
            triple="1_1_1_1_1",
            chunk="1_1",
            doc_id=1,
        )
        self.conflict_fact = fact(
            99,
            "药剂A",
            "剂量为",
            "30%",
            evidence="2_1_1_1",
            triple="2_1_1_1_1",
            chunk="2_1",
            doc_id=2,
        )
        self.new_fact = fact(
            1,
            "药剂B",
            "防治",
            "玉米南方锈病",
            evidence="2_1_1_1",
            triple="2_1_1_1_1",
            chunk="2_1",
            doc_id=2,
        )
        self.removed_fact = fact(
            9,
            "药剂C",
            "防治",
            "玉米南方锈病",
            evidence="1_1_1_1",
            triple="1_1_1_1_1",
            chunk="1_1",
            doc_id=1,
        )
        write_jsonl(self.base / "11_facts.jsonl", [self.base_fact, self.removed_fact])
        write_jsonl(
            self.dataset / "11_facts.jsonl",
            [self.base_fact, self.conflict_fact, self.new_fact],
        )
        write_json(
            self.release / "release.json",
            {
                "release_id": "release_review_001",
                "source_dataset": str(self.base),
                "target_doc_ids": [1, 2],
                "job_doc_id": 0,
                "state": "review_required",
            },
        )
        self.store = FactReviewStore(self.release_root)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_candidate_generation_classifies_changes_and_preserves_evidence_context(self) -> None:
        result = build_fact_candidates(self.release)
        self.assertEqual(result["candidate_count"], 3)
        candidates = self.store.list_candidates(
            "release_review_001", status="pending", page_size=20
        )["items"]
        by_type = {row["type"]: row for row in candidates}
        self.assertIn("conflict", by_type)
        self.assertIn("new_fact", by_type)
        self.assertIn("remove_fact", by_type)
        self.assertTrue(by_type["conflict"]["blocking"])
        self.assertTrue(by_type["remove_fact"]["blocking"])
        conflict = self.store.get_candidate(
            "release_review_001", by_type["conflict"]["candidate_id"]
        )["item"]
        self.assertEqual(conflict["evidence_context"][0]["page_start"], 7)
        self.assertEqual(conflict["evidence_context"][0]["section_title"], "剂量")

    def test_pending_or_unapplied_review_blocks_release(self) -> None:
        build_fact_candidates(self.release)
        with self.assertRaises(ReleaseError):
            assert_release_review_ready(self.release)
        summary = self.store.summary("release_review_001")
        self.assertEqual(summary["pending"], 3)
        self.assertFalse(summary["can_publish"])

    def test_apply_keeps_old_ids_and_only_writes_approved_facts(self) -> None:
        build_fact_candidates(self.release)
        candidates = self.store.list_candidates(
            "release_review_001", status="pending", page_size=20
        )["items"]
        by_type = {row["type"]: row for row in candidates}
        self.store.decide(
            "release_review_001",
            candidate_ids=[by_type["conflict"]["candidate_id"]],
            action="reject",
            actor="reviewer",
            note="不同剂量，不并入发布",
        )
        self.store.decide(
            "release_review_001",
            candidate_ids=[by_type["new_fact"]["candidate_id"]],
            action="approve",
            actor="reviewer",
            note="新增事实可信",
        )
        self.store.decide(
            "release_review_001",
            candidate_ids=[by_type["remove_fact"]["candidate_id"]],
            action="reject",
            actor="reviewer",
            note="保留原事实",
        )
        applied = self.store.apply("release_review_001", actor="reviewer")
        self.assertTrue(applied["summary"]["can_publish"])
        facts = read_jsonl(self.dataset / "11_facts.jsonl")
        by_key = {row["fact_key"]: row for row in facts}
        self.assertEqual(len(facts), 3)
        self.assertEqual(by_key[self.base_fact["fact_key"]]["fact_id"], 7)
        self.assertEqual(by_key[self.removed_fact["fact_key"]]["fact_id"], 9)
        self.assertEqual(by_key[self.new_fact["fact_key"]]["fact_id"], 10)
        self.assertNotIn(self.conflict_fact["fact_key"], by_key)
        assert_release_review_ready(self.release)

    def test_edit_and_merge_actions_are_applied(self) -> None:
        build_fact_candidates(self.release)
        candidates = self.store.list_candidates(
            "release_review_001", status="pending", page_size=20
        )["items"]
        by_type = {row["type"]: row for row in candidates}
        edited = dict(self.new_fact, o="玉米南方锈病（叶部）")
        edited.pop("fact_key", None)
        self.store.decide(
            "release_review_001",
            candidate_ids=[by_type["new_fact"]["candidate_id"]],
            action="edit",
            actor="reviewer",
            note="限定叶部",
            edited_fact=edited,
        )
        conflict = self.store.get_candidate(
            "release_review_001", by_type["conflict"]["candidate_id"]
        )["item"]
        self.store.decide(
            "release_review_001",
            candidate_ids=[conflict["candidate_id"]],
            action="merge",
            actor="reviewer",
            note="作为来源合并到既有药剂事实",
            target_fact_id=7,
        )
        self.store.decide(
            "release_review_001",
            candidate_ids=[by_type["remove_fact"]["candidate_id"]],
            action="reject",
            actor="reviewer",
            note="保留",
        )
        self.store.apply("release_review_001", actor="reviewer")
        facts = read_jsonl(self.dataset / "11_facts.jsonl")
        base = next(row for row in facts if row["fact_id"] == 7)
        self.assertIn("2_1_1_1", base["source_evidence_uids"])
        self.assertTrue(any("叶部" in row["o"] for row in facts))

    def test_review_http_requires_admin_and_supports_decisions(self) -> None:
        build_fact_candidates(self.release)
        with (
            patch.object(server, "KB_FACT_REVIEW", self.store),
            patch.object(server, "KB_RELEASE_ROOT", self.release_root),
        ):
            client = TestClient(server.app)
            forbidden = client.get("/api/admin/kb/releases/release_review_001/review/summary")
            self.assertEqual(forbidden.status_code, 403, forbidden.text)
            role = client.post(
                "/api/auth/login",
                json={"username": "superadmin01", "password": "qazwsx123", "role": "superadmin"},
            )
            self.assertEqual(role.status_code, 200, role.text)
            summary = client.get("/api/admin/kb/releases/release_review_001/review/summary")
            self.assertEqual(summary.status_code, 200, summary.text)
            self.assertEqual(summary.json()["pending"], 3)
            candidates = client.get(
                "/api/admin/kb/releases/release_review_001/review/candidates?status=pending"
            )
            self.assertEqual(candidates.status_code, 200, candidates.text)
            first = candidates.json()["items"][0]
            decision = client.post(
                "/api/admin/kb/releases/release_review_001/review/decisions",
                json={
                    "candidate_ids": [first["candidate_id"]],
                    "action": "approve",
                    "note": "HTTP 审核",
                },
            )
            self.assertEqual(decision.status_code, 200, decision.text)
            self.assertEqual(decision.json()["count"], 1)

    def test_apply_rejects_pending_candidates(self) -> None:
        build_fact_candidates(self.release)
        with self.assertRaises(FactReviewError):
            self.store.apply("release_review_001", actor="reviewer")

    def test_review_ui_is_wired(self) -> None:
        root = Path(__file__).resolve().parents[1]
        html = (root / "webapp" / "static" / "index.html").read_text(encoding="utf-8")
        script = (root / "webapp" / "static" / "app.js").read_text(encoding="utf-8")
        for element_id in (
            "kbReviewPanel",
            "kbReviewSummary",
            "kbReviewList",
            "kbReviewDetail",
            "kbReviewApplyBtn",
            "kbReviewApproveSelectedBtn",
            "kbReviewRejectSelectedBtn",
            "kbReviewStatusFilter",
            "kbReviewTypeFilter",
            "kbReviewRiskFilter",
        ):
            self.assertIn(f'id="{element_id}"', html)
        self.assertIn("/review/candidates?", script)
        self.assertIn("/review/decisions", script)
        self.assertIn("/review/apply", script)
        self.assertIn("openKbReview", script)
        self.assertIn("runKbReviewAction", script)
        self.assertIn("applyKbReview", script)
        self.assertIn("review_required", script)


if __name__ == "__main__":
    unittest.main()
