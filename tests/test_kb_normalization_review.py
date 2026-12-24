from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from webapp import server
from webapp.kb_normalization_review import (
    NormalizationReviewError,
    NormalizationReviewStore,
    assert_normalization_review_ready,
)
from webapp.kb_release import ReleaseError, read_release


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class NormalizationReviewTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.release_root = self.root / "releases"
        self.release = self.release_root / "release_norm_001"
        self.dataset = self.release / "03_dataset"
        result_dir = self.dataset / "10_normalization_result"
        result_dir.mkdir(parents=True)
        write_json(
            self.release / "release.json",
            {
                "release_id": "release_norm_001",
                "state": "review_required",
                "source_dataset": str(self.root / "base"),
                "target_doc_ids": [7],
                "job_doc_id": 7,
            },
        )
        for name in ("entities", "relations", "locations", "times", "crops", "diseases"):
            write_json(
                result_dir / f"10_{name}_replace_map.json",
                {"name": name, "global_replace_map": {}},
            )
        write_jsonl(
            result_dir / "10_normalization_review.jsonl",
            [
                {
                    "category": "diseases",
                    "term": "南方玉米锈病",
                    "normalized_term": "南方玉米锈病",
                    "canonical": "玉米南方锈病",
                    "reason": "规范化词项相同但数值/单位签名不同，禁止自动合并",
                    "numeric_signature": [],
                },
                {
                    "category": "entities",
                    "term": "新药剂A",
                    "normalized_term": "新药剂a",
                    "canonical": "旧药剂A",
                    "reason": "需要人工确认别名",
                    "numeric_signature": ["10"],
                },
            ],
        )
        self.store = NormalizationReviewStore(self.release_root)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_pending_items_block_publish_until_decided_and_applied(self) -> None:
        summary = self.store.summary("release_norm_001")
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["pending"], 2)
        self.assertFalse(summary["can_apply"])
        with self.assertRaises(ReleaseError):
            assert_normalization_review_ready(self.release)

        items = self.store.list_candidates("release_norm_001")["items"]
        by_term = {row["term"]: row["candidate_id"] for row in items}
        self.store.decide(
            "release_norm_001",
            candidate_ids=[by_term["南方玉米锈病"]],
            action="approve",
            actor="admin",
        )
        self.store.decide(
            "release_norm_001",
            candidate_ids=[by_term["新药剂A"]],
            action="reject",
            actor="admin",
            note="保留独立实体",
        )
        summary = self.store.summary("release_norm_001")
        self.assertEqual(summary["pending"], 0)
        self.assertTrue(summary["can_apply"])
        with self.assertRaises(ReleaseError):
            assert_normalization_review_ready(self.release)

        with patch(
            "webapp.kb_normalization_review._run_fact_rebuild",
            return_value={"candidate_result": {"candidate_count": 0}, "fact_summary": {"total": 0, "pending": 0}},
        ):
            result = self.store.apply("release_norm_001", actor="admin")

        self.assertTrue(result["summary"]["applied"])
        self.assertEqual(result["state"], "prepared")
        disease_map = json.loads(
            (self.dataset / "10_normalization_result" / "10_diseases_replace_map.json").read_text(encoding="utf-8")
        )
        self.assertEqual(disease_map["global_replace_map"]["南方玉米锈病"], "玉米南方锈病")
        entity_map = json.loads(
            (self.dataset / "10_normalization_result" / "10_entities_replace_map.json").read_text(encoding="utf-8")
        )
        self.assertNotIn("新药剂a", entity_map["global_replace_map"])
        self.assertEqual(read_release(self.release)["state"], "prepared")
        assert_normalization_review_ready(self.release)

    def test_cannot_change_decisions_after_apply(self) -> None:
        items = self.store.list_candidates("release_norm_001")["items"]
        self.store.decide(
            "release_norm_001",
            candidate_ids=[row["candidate_id"] for row in items],
            action="approve",
            actor="admin",
        )
        with patch(
            "webapp.kb_normalization_review._run_fact_rebuild",
            return_value={"candidate_result": {"candidate_count": 0}, "fact_summary": {"total": 0, "pending": 0}},
        ):
            self.store.apply("release_norm_001", actor="admin")
        with self.assertRaises(NormalizationReviewError):
            self.store.decide(
                "release_norm_001",
                candidate_ids=[items[0]["candidate_id"]],
                action="reject",
                actor="admin",
            )

    def test_http_requires_admin_and_supports_decisions(self) -> None:
        with (
            patch.object(server, "KB_NORMALIZATION_REVIEW", self.store),
            patch.object(server, "KB_RELEASE_ROOT", self.release_root),
        ):
            client = TestClient(server.app)
            forbidden = client.get(
                "/api/admin/kb/releases/release_norm_001/normalization/review/summary"
            )
            self.assertEqual(forbidden.status_code, 403, forbidden.text)
            role = client.post(
                "/api/auth/login",
                json={"username": "superadmin01", "password": "qazwsx123", "role": "superadmin"},
            )
            self.assertEqual(role.status_code, 200, role.text)
            summary = client.get(
                "/api/admin/kb/releases/release_norm_001/normalization/review/summary"
            )
            self.assertEqual(summary.status_code, 200, summary.text)
            self.assertEqual(summary.json()["pending"], 2)
            candidates = client.get(
                "/api/admin/kb/releases/release_norm_001/normalization/review/candidates?status=pending"
            )
            self.assertEqual(candidates.status_code, 200, candidates.text)
            first = candidates.json()["items"][0]
            decision = client.post(
                "/api/admin/kb/releases/release_norm_001/normalization/review/decisions",
                json={
                    "candidate_ids": [first["candidate_id"]],
                    "action": "approve",
                    "note": "HTTP 归一化审核",
                },
            )
            self.assertEqual(decision.status_code, 200, decision.text)
            self.assertEqual(decision.json()["count"], 1)

    def test_http_apply_switches_registry_to_fact_review_when_needed(self) -> None:
        items = self.store.list_candidates("release_norm_001")["items"]
        self.store.decide(
            "release_norm_001",
            candidate_ids=[row["candidate_id"] for row in items],
            action="approve",
            actor="admin",
        )
        registry = Mock()
        registry.update_review_stage.return_value = {"ok": True}
        with (
            patch.object(server, "KB_NORMALIZATION_REVIEW", self.store),
            patch.object(server, "KB_RELEASE_ROOT", self.release_root),
            patch.object(server, "KB_INGESTION", registry),
            patch.object(
                server,
                "validate_release",
                return_value={"ok": True, "errors": [], "counts": {"documents": 1, "facts": 3}},
            ),
            patch(
                "webapp.kb_normalization_review._run_fact_rebuild",
                return_value={
                    "candidate_result": {"candidate_count": 3},
                    "fact_summary": {"total": 3, "pending": 3},
                },
            ),
        ):
            client = TestClient(server.app)
            role = client.post(
                "/api/auth/login",
                json={"username": "superadmin01", "password": "qazwsx123", "role": "superadmin"},
            )
            self.assertEqual(role.status_code, 200, role.text)
            applied = client.post(
                "/api/admin/kb/releases/release_norm_001/normalization/review/apply?actor=admin"
            )

        self.assertEqual(applied.status_code, 200, applied.text)
        payload = applied.json()
        self.assertEqual(payload["state"], "review_required")
        self.assertEqual(payload["fact_review"]["pending"], 3)
        registry.update_review_stage.assert_called_once_with(
            7,
            release_id="release_norm_001",
            review_kind="facts",
            candidate_count=3,
        )
        registry.mark_review_applied.assert_not_called()
        meta = read_release(self.release)
        self.assertEqual(meta["state"], "review_required")
        self.assertEqual(meta["review_stage"], "facts")


if __name__ == "__main__":
    unittest.main()
