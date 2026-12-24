from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from webapp.kb_ingestion import DocumentIngestionRegistry
from webapp.kb_publication import (
    KnowledgePublicationManager,
    PublicationError,
    RELEASE_MANIFEST_FILE,
)
from webapp.kb_release import read_release


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def build_dataset(path: Path, doc_ids) -> None:
    documents = [
        {"doc_id": doc_id, "doc_title": f"文献 {doc_id}", "source_name": f"{doc_id}.pdf"}
        for doc_id in doc_ids
    ]
    write_json(path / "01_documents.json", documents)
    write_jsonl(
        path / "02_title_levels.jsonl",
        [{"doc_id": doc_id, "block_id": 1, "is_title": True, "title_level": 1} for doc_id in doc_ids],
    )
    write_json(path / "03_structure.json", {"documents": []})
    write_jsonl(
        path / "04_chunks.jsonl",
        [{"doc_id": doc_id, "chunk_uid": f"{doc_id}_1"} for doc_id in doc_ids],
    )
    write_jsonl(
        path / "05_keypoints.jsonl",
        [
            {"doc_id": doc_id, "chunk_uid": f"{doc_id}_1", "keypoint_uid": f"{doc_id}_1_1"}
            for doc_id in doc_ids
        ],
    )
    write_jsonl(
        path / "06_evidence.jsonl",
        [
            {
                "doc_id": doc_id,
                "chunk_uid": f"{doc_id}_1",
                "keypoint_uid": f"{doc_id}_1_1",
                "evidence_uid": f"{doc_id}_1_1_1",
                "text": f"文献 {doc_id} 的证据。",
            }
            for doc_id in doc_ids
        ],
    )
    write_jsonl(
        path / "07_triple_mentions.jsonl",
        [
            {
                "doc_id": doc_id,
                "evidence_uid": f"{doc_id}_1_1_1",
                "triple_uid": f"{doc_id}_1_1_1_1",
            }
            for doc_id in doc_ids
        ],
    )
    write_jsonl(
        path / "11_facts.jsonl",
        [
            {
                "fact_id": doc_id,
                "s": f"实体{doc_id}",
                "p": "关联",
                "o": "玉米南方锈病",
                "source_doc_ids": [doc_id],
                "source_chunk_uids": [f"{doc_id}_1"],
                "source_evidence_uids": [f"{doc_id}_1_1_1"],
                "source_triple_uids": [f"{doc_id}_1_1_1_1"],
            }
            for doc_id in doc_ids
        ],
    )


class KnowledgePublicationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.base = self.root / "03_dataset"
        build_dataset(self.base, [1])
        self.release_root = self.root / "05_ingest" / "releases"
        self.manager = KnowledgePublicationManager(
            self.base,
            release_root=self.release_root,
            state_dir=self.root / "05_ingest",
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def create_release(self, release_id: str, *, complete: bool = True) -> Path:
        path = self.release_root / release_id
        build_dataset(path / "03_dataset", [1, 2])
        if not complete:
            (path / "03_dataset" / "11_facts.jsonl").unlink()
        write_json(
            path / "release.json",
            {
                "schema_version": 1,
                "release_id": release_id,
                "state": "prepared",
                "job_doc_id": 2,
                "target_doc_ids": [1, 2],
                "document_count": 2,
                "created_at": "2026-11-30 10:00:00",
            },
        )
        return path

    def test_baseline_is_active_without_pointer(self) -> None:
        active = self.manager.active()
        self.assertEqual(active["source"], "baseline")
        self.assertIsNone(active["active_release_id"])
        self.assertTrue(active["version"].startswith("baseline:"))

    def test_invalid_release_never_switches_pointer(self) -> None:
        self.create_release("release_invalid", complete=False)
        prepared = []
        with self.assertRaises(PublicationError):
            self.manager.publish(
                "release_invalid",
                prepare=lambda dataset, meta, validation: prepared.append(dataset),
            )
        self.assertFalse(prepared)
        self.assertEqual(self.manager.active()["source"], "baseline")
        self.assertFalse(self.manager.pointer_path.exists())

    def test_prepare_failure_never_switches_pointer(self) -> None:
        self.create_release("release_prepare_fail")

        def fail_prepare(dataset, meta, validation):
            raise RuntimeError("index build failed")

        with self.assertRaises(RuntimeError):
            self.manager.publish("release_prepare_fail", prepare=fail_prepare)
        self.assertEqual(self.manager.active()["source"], "baseline")
        self.assertFalse(self.manager.pointer_path.exists())

    def test_publish_and_rollback_to_baseline(self) -> None:
        release = self.create_release("release_valid")
        prepared_paths = []
        result = self.manager.publish(
            "release_valid",
            actor="测试管理员",
            prepare=lambda dataset, meta, validation: prepared_paths.append(dataset),
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["active"]["active_release_id"], "release_valid")
        self.assertEqual(prepared_paths, [release / "03_dataset"])
        self.assertEqual(self.manager.active()["dataset_dir"], str(release / "03_dataset"))
        self.assertEqual(read_release(release)["state"], "published")
        self.assertEqual(self.manager.history(5)[0]["action"], "publish")

        rollback_paths = []
        rolled_back = self.manager.rollback(
            prepare=lambda dataset, meta, validation: rollback_paths.append(dataset)
        )
        self.assertEqual(rolled_back["action"], "rollback")
        self.assertEqual(rolled_back["active"]["source"], "baseline")
        self.assertEqual(rollback_paths, [self.base])
        self.assertEqual(self.manager.history(5)[0]["action"], "rollback")

    def test_publish_writes_content_manifest_and_keeps_external_sync_explicit(self) -> None:
        release = self.create_release("release_manifest")
        result = self.manager.publish(
            "release_manifest",
            actor="清单测试员",
            prepare=lambda dataset, meta, validation: {
                "runtime": {
                    "r13_config_id": "R13-test",
                    "kb_snapshot": {"status": "ready", "counts": {"documents": 2}},
                    "graph_snapshot": {"status": "ready", "documents": 2},
                },
                "external_indices": {
                    "milvus": {"status": "not_synced", "detail": "not synchronized"},
                    "neo4j": {"status": "not_synced", "detail": "not synchronized"},
                },
            },
        )
        manifest_path = release / RELEASE_MANIFEST_FILE
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["release_id"], "release_manifest")
        self.assertTrue(manifest["dataset_fingerprint"].startswith("sha256:"))
        self.assertEqual(manifest["runtime"]["r13_config_id"], "R13-test")
        self.assertEqual(manifest["external_indices"]["milvus"]["status"], "not_synced")
        self.assertEqual(manifest["status"], "activated")
        self.assertEqual(result["manifest"]["dataset_fingerprint"], manifest["dataset_fingerprint"])
        self.assertEqual(self.manager.active_manifest()["release_id"], "release_manifest")
        self.assertEqual(self.manager.active_manifest()["dataset_signature"], manifest["dataset_signature"])
        status = self.manager.status()
        self.assertEqual(status["manifest"]["release_id"], "release_manifest")
        self.assertFalse(status["manifest"]["stale"])
        self.assertEqual(self.manager.history(1)[0]["dataset_fingerprint"], manifest["dataset_fingerprint"])

    def test_admin_overview_exposes_readiness_and_active_metadata_fallback(self) -> None:
        from fastapi.testclient import TestClient

        from webapp import server

        self.create_release("release_ops")
        self.manager.publish("release_ops", actor="运维测试员")
        client = TestClient(server.app)
        with patch.object(server, "KB_PUBLICATION", self.manager), patch.object(
            server, "RUNTIME_DATA", None
        ), patch.object(
            server,
            "_probe_neo4j",
            return_value={"ok": False, "uri": "bolt://stub", "error": "offline"},
        ), patch.object(
            server,
            "_probe_bge",
            return_value={"ok": True, "url": "http://stub/health"},
        ), patch.object(
            server,
            "_probe_vector_store",
            return_value={
                "ok": True,
                "status": "ready",
                "uri": "/tmp/vector.db",
                "detail": "本地向量库文件存在",
            },
        ):
            role = client.post(
                "/api/auth/login",
                json={"username": "admin01", "password": "Shihe@Admin1", "role": "admin"},
            )
            self.assertEqual(role.status_code, 200, role.text)

            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            readiness = health.json()["readiness"]
            self.assertIn("components", readiness)
            self.assertIn(
                "kb_snapshot",
                {row["key"] for row in readiness["components"]},
            )
            self.assertIn(health.json()["status"], {"ready", "degraded", "blocked"})

            overview = client.get("/api/admin/overview")
            self.assertEqual(overview.status_code, 200, overview.text)
            payload = overview.json()
            self.assertEqual(payload["readiness"]["version"], server.APP_VERSION)
            self.assertEqual(payload["release_manifest"]["release_id"], "release_ops")
            documents_source = next(
                row for row in payload["data_sources"] if row["key"] == "documents"
            )
            self.assertTrue(documents_source["ready"])
            self.assertTrue(documents_source["fallback_used"])

            meta = client.get("/api/meta")
            self.assertEqual(meta.status_code, 200)
            self.assertEqual(len(meta.json()["documents"]), 2)

    def test_http_publish_switches_kb_and_graph_then_rolls_back(self) -> None:
        from fastapi.testclient import TestClient

        from webapp import server

        release = self.create_release("release_api")
        registry = DocumentIngestionRegistry(
            self.base,
            import_dir=self.root / "05_ingest",
            manifest_path=self.root / "missing_manifest.jsonl",
        )
        job = registry.stage_upload("2.pdf", b"%PDF-1.4\nrelease api")
        doc_id = job["document"]["doc_id"]
        self.assertEqual(doc_id, 2)
        claimed = registry.claim_next_job(worker_id="test-worker")
        registry.mark_prepared(
            doc_id,
            release_id="release_api",
            artifacts_dir=str(release),
            worker_id="test-worker",
            lease_token=claimed["lease_token"],
        )

        client = TestClient(server.app)
        with patch.object(server, "KB_PUBLICATION", self.manager), patch.object(
            server, "KB_INGESTION", registry
        ), patch.object(server, "RUNTIME_DATA", None):
            switched = client.post(
                "/api/auth/login",
                json={"username": "superadmin01", "password": "qazwsx123", "role": "superadmin"},
            )
            self.assertEqual(switched.status_code, 200)

            prepared_releases = client.get("/api/admin/kb/releases")
            self.assertEqual(prepared_releases.status_code, 200)
            prepared_row = next(
                row for row in prepared_releases.json()["items"] if row["release_id"] == "release_api"
            )
            self.assertEqual(prepared_row["change_preview"]["added_count"], 1)
            self.assertEqual(prepared_row["change_preview"]["removed_count"], 0)
            self.assertEqual(prepared_row["change_preview"]["retained_count"], 1)
            self.assertTrue(prepared_row["change_preview"]["has_changes"])

            published = client.post(
                "/api/admin/kb/releases/release_api/publish",
                params={"confirm": "true", "actor": "测试管理员"},
            )
            self.assertEqual(published.status_code, 200, published.text)
            published_payload = published.json()
            self.assertEqual(published_payload["active"]["active_release_id"], "release_api")
            self.assertEqual(published_payload["runtime"]["documents"], 2)
            self.assertIsNone(published_payload["warning"])

            kb_summary = client.get("/api/admin/kb/summary")
            self.assertEqual(kb_summary.status_code, 200)
            self.assertEqual(kb_summary.json()["counts"]["documents"], 2)
            self.assertEqual(
                kb_summary.json()["publication"]["manifest"]["release_id"],
                "release_api",
            )
            graph_summary = client.get("/api/graph/summary")
            self.assertEqual(graph_summary.status_code, 200)
            self.assertEqual(graph_summary.json()["documents"], 2)

            releases = client.get("/api/admin/kb/releases")
            self.assertEqual(releases.status_code, 200)
            active_rows = [row for row in releases.json()["items"] if row["active"]]
            self.assertEqual([row["release_id"] for row in active_rows], ["release_api"])
            active_preview = active_rows[0]["change_preview"]
            self.assertEqual(active_preview["added_count"], 0)
            self.assertEqual(active_preview["removed_count"], 0)
            self.assertEqual(active_preview["retained_count"], 2)
            self.assertFalse(active_preview["has_changes"])
            history = releases.json()["history"]
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["action"], "publish")
            self.assertEqual(history[0]["release_id"], "release_api")
            self.assertEqual(history[0]["activated_by"], "测试管理员")

            rolled_back = client.post(
                "/api/admin/kb/publication/rollback",
                params={"confirm": "true", "actor": "测试管理员"},
            )
            self.assertEqual(rolled_back.status_code, 200, rolled_back.text)
            rollback_payload = rolled_back.json()
            self.assertEqual(rollback_payload["active"]["source"], "baseline")
            self.assertEqual(rollback_payload["runtime"]["documents"], 1)
            self.assertEqual(client.get("/api/graph/summary").json()["documents"], 1)
            self.assertEqual(registry.get_job(doc_id)["document"]["status"], "superseded")

            history_after_rollback = client.get("/api/admin/kb/releases").json()["history"]
            self.assertEqual(len(history_after_rollback), 2)
            self.assertEqual(history_after_rollback[0]["action"], "rollback")
            self.assertIsNone(history_after_rollback[0]["release_id"])
            self.assertEqual(history_after_rollback[1]["action"], "publish")
            self.assertEqual(history_after_rollback[1]["release_id"], "release_api")

    def test_publication_history_ui_is_wired(self) -> None:
        root = Path(__file__).resolve().parents[1]
        html = (root / "webapp" / "static" / "index.html").read_text(encoding="utf-8")
        script = (root / "webapp" / "static" / "app.js").read_text(encoding="utf-8")
        styles = (root / "webapp" / "static" / "styles.css").read_text(encoding="utf-8")
        for element_id in (
            "kbReleaseHistory",
            "kbReleaseHistoryCount",
            "kbReadinessStrip",
            "kbReadinessComponents",
        ):
            self.assertIn(f'id="{element_id}"', html)
        for marker in (
            "releaseHistory: []",
            "renderKbReleaseHistory",
            "payload?.history",
            '"/api/admin/kb/releases"',
            "releaseHistory = []",
            "change_preview",
            "added_count",
            "removed_count",
            "retained_count",
            "renderKbReadiness",
            "readiness.blocking_components",
        ):
            self.assertIn(marker, script)
        for class_name in (
            "kb-release-history-list",
            "kb-release-history-head",
            "kb-release-history-item-top",
            "kb-release-diff",
            "kb-readiness-item",
        ):
            self.assertIn(f".{class_name}", styles)


if __name__ == "__main__":
    unittest.main()
