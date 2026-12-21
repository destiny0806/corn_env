from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from webapp.kb_ingestion import (
    DocumentIngestionRegistry,
    InvalidTransition,
    RevisionConfirmationRequired,
)


class IncrementalImportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        dataset = self.root / "03_dataset"
        dataset.mkdir()
        (dataset / "01_documents.json").write_text(
            json.dumps(
                [
                    {
                        "doc_id": 355,
                        "source_name": "existing.pdf",
                        "doc_title": "existing",
                    }
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.registry = DocumentIngestionRegistry(
            dataset,
            import_dir=self.root / "05_ingest",
            manifest_path=self.root / "missing_manifest.jsonl",
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_duplicate_revision_publish_and_restore(self) -> None:
        first = self.registry.stage_upload("paper.pdf", b"%PDF-1.4\nfirst")
        self.assertEqual(first["decision"], "new")
        self.assertEqual(first["document"]["doc_id"], 356)

        duplicate = self.registry.stage_upload("paper.pdf", b"%PDF-1.4\nfirst")
        self.assertEqual(duplicate["decision"], "duplicate")
        self.assertEqual(duplicate["document"]["doc_id"], 356)
        self.assertEqual(self.registry.summary()["next_doc_id"], 357)

        with self.assertRaises(RevisionConfirmationRequired):
            self.registry.stage_upload("paper.pdf", b"%PDF-1.4\nsecond")

        revision = self.registry.stage_upload(
            "paper.pdf",
            b"%PDF-1.4\nsecond",
            revision_of=356,
        )
        self.assertEqual(revision["decision"], "new_revision")
        self.assertEqual(revision["document"]["doc_id"], 357)
        self.assertEqual(revision["document"]["revision_of"], 356)

        claimed_payload = self.registry.claim_next_job(worker_id="worker-a")
        claimed = claimed_payload["claimed"]
        self.assertEqual(claimed["doc_id"], 356)
        self.assertEqual(claimed["status"], "processing")
        self.assertEqual(claimed["attempts"], 1)
        self.assertTrue(claimed_payload["lease_token"])
        self.assertNotIn("lease_token", claimed)
        self.registry.mark_failed(
            356,
            "mineru failed",
            worker_id="worker-a",
            lease_token=claimed_payload["lease_token"],
        )
        self.assertEqual(self.registry.get_job(356)["document"]["status"], "failed")
        self.registry.retry(356)
        self.assertEqual(self.registry.get_job(356)["document"]["status"], "staged")

        claimed = self.registry.claim_next_job(worker_id="worker-a")["claimed"]
        self.assertEqual(claimed["doc_id"], 356)
        self.registry.publish(356, release_id="release-001")
        self.assertEqual(self.registry.get_job(356)["document"]["status"], "active")

        claimed = self.registry.claim_next_job(worker_id="worker-a")["claimed"]
        self.assertEqual(claimed["doc_id"], 357)
        self.registry.publish(357, release_id="release-002")
        self.assertEqual(self.registry.get_job(357)["document"]["status"], "active")
        old = self.registry.get_job(356)["document"]
        self.assertEqual(old["status"], "superseded")
        self.assertEqual(old["superseded_by"], 357)

        with self.assertRaises(InvalidTransition):
            self.registry.retry(357)
        self.registry.soft_delete(357, reason="release already switched")
        self.assertEqual(self.registry.get_job(357)["document"]["status"], "deleted")
        self.registry.restore(357)
        self.assertEqual(self.registry.get_job(357)["document"]["status"], "staged")
        self.assertEqual(self.registry.get_job(357)["document"]["deleted_at"], None)

        claimed = self.registry.claim_next_job(worker_id="worker-a")["claimed"]
        self.assertEqual(claimed["doc_id"], 357)
        self.registry.publish(357, release_id="release-003")
        self.assertEqual(self.registry.get_job(357)["document"]["status"], "active")

    def test_restored_old_revision_cannot_replace_newer_active(self) -> None:
        first = self.registry.stage_upload("paper.pdf", b"%PDF-1.4\nfirst")
        self.assertEqual(first["document"]["doc_id"], 356)
        self.registry.claim_next_job(worker_id="worker-a")
        self.registry.publish(356, release_id="release-001")

        revision = self.registry.stage_upload(
            "paper.pdf",
            b"%PDF-1.4\nsecond",
            revision_of=356,
        )
        self.assertEqual(revision["document"]["doc_id"], 357)
        self.registry.claim_next_job(worker_id="worker-a")
        self.registry.soft_delete(356, reason="release switched")
        self.registry.publish(357, release_id="release-002")
        self.assertEqual(self.registry.get_job(356)["document"]["status"], "deleted")

        self.registry.restore(356)
        self.assertEqual(self.registry.get_job(356)["document"]["status"], "staged")
        self.registry.claim_next_job(worker_id="worker-a")
        with self.assertRaises(InvalidTransition):
            self.registry.publish(356, release_id="release-003")

    def test_new_name_gets_new_id_without_revision(self) -> None:
        first = self.registry.stage_upload("paper.pdf", b"%PDF-1.4\na")
        second = self.registry.stage_upload("other.pdf", b"%PDF-1.4\nb")
        self.assertEqual(first["document"]["doc_id"], 356)
        self.assertEqual(second["document"]["doc_id"], 357)
        self.assertIsNone(second["document"]["revision_of"])

    def test_prepared_job_can_retry_or_publish(self) -> None:
        job = self.registry.stage_upload("paper.pdf", b"%PDF-1.4\nprepared")
        doc_id = job["document"]["doc_id"]
        claimed_payload = self.registry.claim_next_job(worker_id="worker-a")
        prepared = self.registry.mark_prepared(
            doc_id,
            release_id="release-001",
            artifacts_dir=str(self.root / "releases" / "release-001"),
            worker_id="worker-a",
            lease_token=claimed_payload["lease_token"],
        )
        self.assertEqual(prepared["document"]["status"], "prepared")
        self.assertEqual(prepared["document"]["release_id"], "release-001")
        with self.assertRaises(InvalidTransition):
            self.registry.publish(doc_id, release_id="release-other")
        self.registry.mark_failed(doc_id, "index import failed")
        self.registry.retry(doc_id)
        self.assertEqual(self.registry.get_job(doc_id)["document"]["status"], "staged")
        self.assertIsNone(self.registry.get_job(doc_id)["document"]["release_id"])

    def test_sync_active_release_updates_statuses_without_reordering_ids(self) -> None:
        added = self.registry.stage_upload("new.pdf", b"%PDF-1.4\nnew")
        added_id = added["document"]["doc_id"]
        self.assertEqual(self.registry.get_job(added_id)["document"]["status"], "staged")

        result = self.registry.sync_active_release(
            release_id="release-sync-001",
            target_doc_ids=[355, added_id],
        )
        self.assertEqual(result["activated"], 2)
        self.assertEqual(self.registry.get_job(355)["document"]["status"], "active")
        self.assertEqual(self.registry.get_job(added_id)["document"]["status"], "active")
        self.assertEqual(self.registry.get_job(added_id)["document"]["release_id"], "release-sync-001")

        rolled_back = self.registry.sync_active_release(
            release_id=None,
            target_doc_ids=[355],
        )
        self.assertEqual(rolled_back["superseded"], 1)
        self.assertEqual(self.registry.get_job(355)["document"]["doc_id"], 355)
        self.assertEqual(self.registry.get_job(added_id)["document"]["status"], "superseded")

    def test_lease_heartbeat_expiry_recovery_and_stale_owner_guard(self) -> None:
        job = self.registry.stage_upload("lease.pdf", b"%PDF-1.4\nlease")
        doc_id = job["document"]["doc_id"]
        base = time.time()
        with patch("webapp.kb_ingestion.time.time", return_value=base):
            claimed = self.registry.claim_next_job(worker_id="worker-a")
        token = claimed["lease_token"]
        self.assertTrue(token)

        with self.assertRaises(InvalidTransition):
            self.registry.heartbeat(doc_id, worker_id="worker-a", lease_token="wrong-token")
        with self.assertRaises(InvalidTransition):
            self.registry.mark_failed(doc_id, "missing credentials")

        with patch("webapp.kb_ingestion.time.time", return_value=base + 30):
            renewed = self.registry.heartbeat(
                doc_id,
                worker_id="worker-a",
                lease_token=token,
            )
        self.assertGreater(
            float(renewed["document"]["lease_expires_at_epoch"]),
            float(claimed["claimed"]["lease_expires_at_epoch"]),
        )

        with patch("webapp.kb_ingestion.time.time", return_value=base + self.registry.lease_seconds + 31):
            expired = self.registry.get_job(doc_id)["document"]
            self.assertTrue(expired["lease_expired"])
            self.assertEqual(self.registry.summary()["expired_processing"], 1)
            recovered = self.registry.recover_expired_jobs()
            self.assertEqual(recovered["recovered_count"], 1)
            self.assertEqual(self.registry.get_job(doc_id)["document"]["status"], "staged")
            replacement = self.registry.claim_next_job(worker_id="worker-b")

        self.assertEqual(replacement["claimed"]["doc_id"], doc_id)
        self.assertNotEqual(replacement["lease_token"], token)
        with self.assertRaises(InvalidTransition):
            self.registry.mark_prepared(
                doc_id,
                release_id="release-stale",
                artifacts_dir=str(self.root / "releases" / "release-stale"),
                worker_id="worker-a",
                lease_token=token,
            )
        prepared = self.registry.mark_prepared(
            doc_id,
            release_id="release-current",
            artifacts_dir=str(self.root / "releases" / "release-current"),
            worker_id="worker-b",
            lease_token=replacement["lease_token"],
        )
        self.assertEqual(prepared["document"]["status"], "prepared")
        self.assertEqual(prepared["document"]["lease_recoveries"], 1)


if __name__ == "__main__":
    unittest.main()
