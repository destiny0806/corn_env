from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from webapp import server
from webapp.import_audit import SlidingWindowLimiter
from webapp.kb_ingestion import DocumentIngestionRegistry


ROOT = Path(__file__).resolve().parents[1]


class ImportQueueWebTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        dataset = self.root / "03_dataset"
        dataset.mkdir()
        (dataset / "01_documents.json").write_text("[]", encoding="utf-8")
        self.registry = DocumentIngestionRegistry(
            dataset,
            import_dir=self.root / "05_ingest",
            manifest_path=self.root / "missing_manifest.jsonl",
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_import_job_lifecycle_http(self) -> None:
        with patch.object(server, "KB_INGESTION", self.registry):
            client = TestClient(server.app)
            role = client.post(
                "/api/auth/login",
                json={"username": "superadmin01", "password": "qazwsx123", "role": "superadmin"},
            )
            self.assertEqual(role.status_code, 200, role.text)

            staged = client.post(
                "/api/admin/kb/import/stage?filename=%E6%B5%8B%E8%AF%95%E6%96%87%E7%8C%AE.pdf",
                content=b"%PDF-1.4\nimport queue smoke\n",
                headers={"Content-Type": "application/pdf"},
            )
            self.assertEqual(staged.status_code, 200, staged.text)
            payload = staged.json()
            self.assertEqual(payload["decision"], "new")
            doc_id = int(payload["document"]["doc_id"])

            jobs = client.get("/api/admin/kb/import/jobs?status=staged")
            self.assertEqual(jobs.status_code, 200, jobs.text)
            self.assertEqual(jobs.json()["items"][0]["doc_id"], doc_id)

            deleted = client.post(
                f"/api/admin/kb/import/jobs/{doc_id}/delete?reason=test"
            )
            self.assertEqual(deleted.status_code, 200, deleted.text)
            self.assertEqual(deleted.json()["document"]["status"], "deleted")

            restored = client.post(f"/api/admin/kb/import/jobs/{doc_id}/restore")
            self.assertEqual(restored.status_code, 200, restored.text)
            self.assertEqual(restored.json()["document"]["status"], "staged")

    def test_import_jobs_recent_first_and_order_validation(self) -> None:
        with patch.object(server, "KB_INGESTION", self.registry):
            client = TestClient(server.app)
            role = client.post(
                "/api/auth/login",
                json={"username": "superadmin01", "password": "qazwsx123", "role": "superadmin"},
            )
            self.assertEqual(role.status_code, 200, role.text)

            first = client.post(
                "/api/admin/kb/import/stage?filename=first.pdf",
                content=b"%PDF-1.4\nfirst import queue document\n",
                headers={"Content-Type": "application/pdf"},
            )
            second = client.post(
                "/api/admin/kb/import/stage?filename=second.pdf",
                content=b"%PDF-1.4\nsecond import queue document\n",
                headers={"Content-Type": "application/pdf"},
            )
            self.assertEqual(first.status_code, 200, first.text)
            self.assertEqual(second.status_code, 200, second.text)
            first_id = int(first.json()["document"]["doc_id"])
            second_id = int(second.json()["document"]["doc_id"])

            jobs = client.get("/api/admin/kb/import/jobs?order=desc")
            self.assertEqual(jobs.status_code, 200, jobs.text)
            payload = jobs.json()
            self.assertEqual(payload["order"], "desc")
            self.assertEqual([row["doc_id"] for row in payload["items"]], [second_id, first_id])

            reversed_jobs = client.get("/api/admin/kb/import/jobs?order=asc")
            self.assertEqual(reversed_jobs.status_code, 200, reversed_jobs.text)
            self.assertEqual(
                [row["doc_id"] for row in reversed_jobs.json()["items"]],
                [first_id, second_id],
            )

            invalid = client.get("/api/admin/kb/import/jobs?order=sideways")
            self.assertEqual(invalid.status_code, 400, invalid.text)

    def test_import_lease_heartbeat_and_expired_recovery_http(self) -> None:
        job = self.registry.stage_upload("lease-http.pdf", b"%PDF-1.4\nlease http")
        doc_id = int(job["document"]["doc_id"])
        base = time.time()
        with patch("webapp.kb_ingestion.time.time", return_value=base):
            claimed = self.registry.claim_next_job(worker_id="worker-http")
        token = claimed["lease_token"]

        with (
            patch.object(server, "KB_INGESTION", self.registry),
        ):
            client = TestClient(server.app)
            role = client.post(
                "/api/auth/login",
                json={"username": "superadmin01", "password": "qazwsx123", "role": "superadmin"},
            )
            self.assertEqual(role.status_code, 200, role.text)

            heartbeat = client.post(
                f"/api/admin/kb/import/jobs/{doc_id}/heartbeat",
                json={"worker_id": "worker-http", "lease_token": token},
            )
            self.assertEqual(heartbeat.status_code, 200, heartbeat.text)
            self.assertEqual(heartbeat.json()["document"]["status"], "processing")
            self.assertNotIn("lease_token", heartbeat.json()["document"])

            wrong = client.post(
                f"/api/admin/kb/import/jobs/{doc_id}/heartbeat",
                json={"worker_id": "worker-http", "lease_token": "wrong"},
            )
            self.assertEqual(wrong.status_code, 409, wrong.text)

            with patch(
                "webapp.kb_ingestion.time.time",
                return_value=base + self.registry.lease_seconds + 1,
            ):
                recovered = client.post("/api/admin/kb/import/leases/recover")
            self.assertEqual(recovered.status_code, 200, recovered.text)
            self.assertEqual(recovered.json()["recovered_count"], 1)

            current = client.get(f"/api/admin/kb/import/jobs/{doc_id}")
            self.assertEqual(current.status_code, 200, current.text)
            self.assertEqual(current.json()["document"]["status"], "staged")
            self.assertEqual(current.json()["document"]["lease_recoveries"], 1)

    def test_admin_writes_reject_cross_site_origin(self) -> None:
        with (
            patch.object(server, "KB_INGESTION", self.registry),
        ):
            client = TestClient(server.app)
            blocked_role = client.post(
                "/api/auth/login",
                json={"username": "superadmin01", "password": "qazwsx123", "role": "superadmin"},
                headers={"Origin": "https://evil.example"},
            )
            self.assertEqual(blocked_role.status_code, 403, blocked_role.text)

            role = client.post(
                "/api/auth/login",
                json={"username": "superadmin01", "password": "qazwsx123", "role": "superadmin"},
            )
            self.assertEqual(role.status_code, 200, role.text)

            blocked_upload = client.post(
                "/api/admin/kb/import/stage?filename=cross-site.pdf",
                content=b"%PDF-1.4\ncross-site blocked",
                headers={
                    "Content-Type": "application/pdf",
                    "Origin": "https://evil.example",
                    "Sec-Fetch-Site": "cross-site",
                },
            )
            self.assertEqual(blocked_upload.status_code, 403, blocked_upload.text)

            upload = client.post(
                "/api/admin/kb/import/stage?filename=same-origin.pdf",
                content=b"%PDF-1.4\nsame-origin accepted",
                headers={
                    "Content-Type": "application/pdf",
                    "Origin": "http://testserver",
                },
            )
            self.assertEqual(upload.status_code, 200, upload.text)

    def test_upload_rate_limit_and_audit_log(self) -> None:
        limiter = SlidingWindowLimiter(limit=1, window_seconds=60)
        with (
            patch.object(server, "KB_INGESTION", self.registry),
            patch.object(server, "KB_IMPORT_LIMITER", limiter),
        ):
            client = TestClient(server.app)
            role = client.post(
                "/api/auth/login",
                json={"username": "superadmin01", "password": "qazwsx123", "role": "superadmin"},
            )
            self.assertEqual(role.status_code, 200, role.text)

            first = client.post(
                "/api/admin/kb/import/stage?filename=audit-first.pdf",
                content=b"%PDF-1.4\naudit first",
                headers={"Content-Type": "application/pdf"},
            )
            self.assertEqual(first.status_code, 200, first.text)
            self.assertEqual(first.json()["decision"], "new")

            second = client.post(
                "/api/admin/kb/import/stage?filename=audit-second.pdf",
                content=b"%PDF-1.4\naudit second",
                headers={"Content-Type": "application/pdf"},
            )
            self.assertEqual(second.status_code, 429, second.text)
            self.assertIn("Retry-After", second.headers)

            audit = client.get("/api/admin/kb/import/audit?limit=20")
            self.assertEqual(audit.status_code, 200, audit.text)
            items = audit.json()["items"]
            self.assertTrue(any(item.get("filename") == "audit-first.pdf" for item in items))
            self.assertTrue(any(item.get("result") == "rate_limited" for item in items))
            accepted = next(item for item in items if item.get("filename") == "audit-first.pdf")
            self.assertEqual(accepted["size"], len(b"%PDF-1.4\naudit first"))
            self.assertTrue(accepted["sha256"])

    def test_import_queue_ui_is_wired(self) -> None:
        html = (ROOT / "webapp" / "static" / "index.html").read_text(encoding="utf-8")
        script = (ROOT / "webapp" / "static" / "app.js").read_text(encoding="utf-8")
        for element_id in (
            "kbImportPanel",
            "kbImportQueueBtn",
            "kbImportStatusFilter",
            "kbImportList",
            "kbImportRefreshBtn",
            "kbImportRecoverBtn",
            "kbImportAuditShell",
            "kbImportAuditRefreshBtn",
            "kbImportAuditDownloadBtn",
            "kbImportAuditList",
            "kbImportCloseBtn",
        ):
            self.assertIn(f'id="{element_id}"', html)
        self.assertIn("/api/admin/kb/import/jobs?", script)
        self.assertIn("/api/admin/kb/import/jobs/${id}/${action}", script)
        self.assertIn("/api/admin/kb/import/leases/recover", script)
        self.assertIn("recoverKbImportLeases", script)
        self.assertIn("lease_expired", script)
        self.assertIn("lease_recoveries", script)
        self.assertIn("/api/admin/kb/import/audit?limit=100", script)
        self.assertIn("loadKbImportAudit", script)
        self.assertIn("downloadKbImportAudit", script)
        self.assertIn("kb-import-audit-item", script)
        self.assertIn('limit: "200", order: "desc"', script)
        self.assertIn("renderKbImportJobDetails", script)
        self.assertIn('action("details"', script)
        self.assertIn("data-release-clear", script)
        self.assertIn("releaseFocus", script)
        self.assertIn('action("retry", "重试"', script)
        self.assertIn('action("delete", "软删除"', script)
        self.assertIn('action("restore", "恢复"', script)

    def test_knowledge_ui_readability_and_alignment(self) -> None:
        styles = (ROOT / "webapp" / "static" / "styles.css").read_text(encoding="utf-8")
        for marker in (
            "--kb-panel-height",
            ".kb-library-card { display: flex",
            ".kb-library-card .kb-document-list",
            ".kb-detail-panel { position: sticky",
            "Readability pass for dense knowledge-base and graph workspaces",
            ".knowledge-page .kb-doc-main small",
            ".knowledge-page .kb-section-item",
            ".knowledge-page .workspace-inner { max-width: min(1840px, 100%)",
            "grid-template-columns: minmax(0, 1.65fr) minmax(340px, .75fr)",
            "grid-template-columns: minmax(420px, .72fr) minmax(0, 1.28fr)",
            ".kb-asset-head",
            ".kb-detail-switcher",
            ".kb-detail-stage",
            ".kb-confirm-dialog",
            "Typography refinement",
            "--serif: \"Noto Serif CJK SC\"",
            ".app small {",
        ):
            self.assertIn(marker, styles)

    def test_knowledge_asset_tabs_and_document_removal_are_wired(self) -> None:
        html = (ROOT / "webapp" / "static" / "index.html").read_text(encoding="utf-8")
        script = (ROOT / "webapp" / "static" / "app.js").read_text(encoding="utf-8")
        self.assertIn('id="kbDeleteDialog"', html)
        self.assertNotIn('data-kb-detail-tab="overview"', script)
        self.assertNotIn('class="kb-tabs"', script)
        self.assertIn('data-kb-detail-tab="${item.key}"', script)
        self.assertIn('data-kb-detail-pane="sections"', script)
        self.assertIn('data-kb-detail-pane="chunks"', script)
        self.assertIn('data-kb-detail-pane="keypoints"', script)
        self.assertIn('data-kb-detail-pane="evidence"', script)
        self.assertIn('data-kb-detail-pane="facts"', script)
        self.assertIn('data-kb-detail-pane="risk"', script)
        self.assertIn('{ key: "sections", order: "01", label: "章节"', script)
        self.assertIn('{ key: "chunks", order: "02", label: "文本块"', script)
        self.assertIn('{ key: "keypoints", order: "03", label: "知识点"', script)
        self.assertIn('{ key: "evidence", order: "04", label: "证据"', script)
        self.assertIn('{ key: "facts", order: "05", label: "结构化事实"', script)
        self.assertIn('{ key: "risk", order: "06", label: "风险"', script)
        self.assertIn("data-kb-delete-doc-id", script)
        self.assertIn("/api/admin/kb/import/jobs/${target.docId}/delete?reason=", script)
        self.assertIn("incremental_reuse", script)
        self.assertIn("增量范围", script)
        self.assertIn('id="kbNormalizationPanel"', html)
        self.assertIn("/normalization/review/candidates", script)
        self.assertIn("applyKbNormalization", script)

    def test_knowledge_asset_draft_editor_is_wired(self) -> None:
        html = (ROOT / "webapp" / "static" / "index.html").read_text(encoding="utf-8")
        script = (ROOT / "webapp" / "static" / "app.js").read_text(encoding="utf-8")
        styles = (ROOT / "webapp" / "static" / "styles.css").read_text(encoding="utf-8")
        self.assertIn('id="kbAssetEditDialog"', html)
        self.assertIn('id="kbAssetEditForm"', html)
        self.assertIn('id="kbAssetEditorFields"', html)
        self.assertIn("data-kb-new-asset", script)
        self.assertIn("data-kb-asset-edit", script)
        self.assertIn("data-kb-asset-delete", script)
        self.assertIn("data-kb-draft-discard", script)
        self.assertIn("/api/admin/kb/documents/${targetId}/evidence?${evidenceParams.toString()}", script)
        self.assertIn("/api/admin/kb/documents/${targetId}/chunks?${chunksParams.toString()}", script)
        self.assertIn("/api/admin/kb/documents/${targetId}/keypoints?${keypointsParams.toString()}", script)
        self.assertIn("/api/admin/kb/documents/${targetId}/facts?${factsParams.toString()}", script)
        self.assertIn('isEvidence ? "evidence" : "facts"}/drafts', script)
        self.assertIn("/api/admin/kb/drafts/${encodeURIComponent(draftId)}", script)
        self.assertIn("草稿已保存；R13 仍使用已发布数据", script)
        self.assertIn("data-kb-asset-search", script)
        self.assertIn("data-kb-asset-page-kind", script)
        self.assertIn("data-kb-asset-draft-toggle", script)
        self.assertIn("data-kb-evidence-jump", script)
        self.assertIn("data-kb-copy", script)
        self.assertIn("data-kb-context-toggle", script)
        self.assertIn("kb-evidence-context", script)
        self.assertIn("loadKbAssetPage", script)
        self.assertIn(".kb-editor-dialog", styles)
        self.assertIn(".kb-record-actions", styles)
        self.assertIn(".kb-asset-browser", styles)
        self.assertIn(".kb-evidence-context", styles)


if __name__ == "__main__":
    unittest.main()
