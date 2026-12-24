from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from webapp import server
from webapp.kb_edit_draft import DraftConflictError, KnowledgeBaseDraftStore
from webapp.knowledge_base import KnowledgeBaseStore


DOCUMENT = {
    "doc_id": 1,
    "title": "玉米南方锈病田间防治试验",
    "source_name": "doc1.pdf",
    "num_blocks": 1,
}
DOCUMENT_2 = {
    "doc_id": 2,
    "title": "同一事实的多文献来源记录",
    "source_name": "doc2.pdf",
    "num_blocks": 1,
}
CHUNK = {
    "doc_id": 1,
    "chunk_uid": "1_1",
    "section_id": 1,
    "char_count": 96,
    "pdf_page_end": 2,
    "content": "试验于 2024 年进行。发病初期喷施氟环唑，可降低病叶率。施药后 7 天调查一次。",
}
KEYPOINT = {
    "doc_id": 1,
    "chunk_uid": "1_1",
    "keypoint_uid": "1_1_1",
}
EVIDENCE = {
    "doc_id": 1,
    "chunk_uid": "1_1",
    "keypoint_uid": "1_1_1",
    "evidence_uid": "1_1_1_1",
    "text": "发病初期喷施氟环唑，可降低病叶率。",
    "keypoint_summary": "氟环唑在发病初期施用。",
    "event_type_name": "防治",
    "sentence_index_in_chunk": 2,
    "pdf_page_start": 1,
    "pdf_page_end": 1,
}
FACT = {
    "fact_id": 100,
    "s": "氟环唑",
    "p": "防治",
    "o": "玉米南方锈病",
    "qualifiers": {"时期": "发病初期"},
    "source_evidence_uids": ["1_1_1_1"],
    "source_doc_ids": [1, 2],
    "source_chunk_uids": ["1_1"],
    "source_keypoint_uids": ["1_1_1"],
    "source_count": 1,
    "evidence_texts": ["发病初期喷施氟环唑，可降低病叶率。"],
}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class KnowledgeBaseDraftTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dataset = self.root / "03_dataset"
        self.dataset.mkdir()
        self.import_dir = self.root / "05_ingest"
        (self.dataset / "01_documents.json").write_text(
            json.dumps([DOCUMENT, DOCUMENT_2], ensure_ascii=False), encoding="utf-8"
        )
        (self.dataset / "03_structure.json").write_text(
            json.dumps({"documents": []}), encoding="utf-8"
        )
        _write_jsonl(self.dataset / "04_chunks.jsonl", [CHUNK])
        _write_jsonl(self.dataset / "05_keypoints.jsonl", [KEYPOINT])
        _write_jsonl(self.dataset / "06_evidence.jsonl", [EVIDENCE])
        _write_jsonl(self.dataset / "11_facts.jsonl", [FACT])
        audit_dir = self.dataset / "_audit"
        audit_dir.mkdir()
        _write_jsonl(
            audit_dir / "177_boundary_audit.jsonl",
            [
                {
                    "doc_id": 1,
                    "chunk_uid": "1_1",
                    "severity": "high",
                    "flags": ["cross_document_boundary"],
                    "snippet": "检测到跨文章页面拼接",
                    "pdf_page_start": 2,
                    "pdf_page_end": 2,
                }
            ],
        )
        self.store = KnowledgeBaseStore(self.dataset)
        self.drafts = KnowledgeBaseDraftStore(self.import_dir)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _dataset_digest(self) -> str:
        digest = hashlib.sha256()
        for name in ("06_evidence.jsonl", "11_facts.jsonl"):
            digest.update((self.dataset / name).read_bytes())
        return digest.hexdigest()

    def test_exact_search_requires_full_field_equality(self) -> None:
        matches = self.store.search_assets("氟环唑")
        self.assertGreater(matches["total"], 0)
        self.assertGreater(matches["counts"].get("facts", 0), 0)
        self.assertEqual(matches["counts"].get("chunks", 0), 0)
        self.assertEqual(matches["counts"].get("evidence", 0), 0)
        self.assertEqual(matches["items"][0]["matched_field"], "主体")

        self.assertEqual(matches["total"], self.store.search_assets(" 氟环唑 ")["total"])
        self.assertEqual(self.store.search_assets("氟环")["total"], 0)
        self.assertGreater(
            self.store.search_assets("1_1_1_1")["counts"].get("evidence", 0), 0
        )
        self.assertGreater(
            self.store.search_assets(CHUNK["content"])["counts"].get("chunks", 0), 0
        )

        title_matches = self.store.list_documents(query="doc1")
        self.assertEqual(title_matches["pagination"]["total"], 1)
        self.assertEqual(title_matches["asset_match_total"], 0)

        evidence_only = self.store.search_assets("可降低病叶率")
        self.assertEqual(evidence_only["counts"].get("facts", 0), 0)

    def test_overlay_updates_counts_and_never_mutates_source_jsonl(self) -> None:
        before_digest = self._dataset_digest()
        summary = self.drafts.apply_summary(self.store, self.store.summary())
        self.assertEqual(summary["counts"]["evidence"], 1)
        self.assertEqual(summary["drafts"]["pending"], 0)

        created = self.drafts.create_evidence(
            self.store,
            1,
            {
                "chunk_uid": "1_1",
                "keypoint_uid": "1_1_1",
                "text": "田间调查每点取 10 株，记录病叶数。",
                "keypoint_summary": "五点取样，每点 10 株。",
                "event_type_name": "调查",
                "pdf_page_start": 2,
                "pdf_page_end": 2,
            },
            actor="admin",
        )
        new_uid = created["item"]["evidence_uid"]
        self.assertTrue(new_uid.startswith("draft-e-1-"))

        summary = self.drafts.apply_summary(self.store, self.store.summary())
        self.assertEqual(summary["counts"]["evidence"], 2)
        self.assertEqual(summary["drafts"]["evidence_delta"], 1)
        self.assertFalse(summary["drafts"]["applied_to_retrieval"])

        detail = self.drafts.get_document(self.store, 1, preview_limit=8)
        self.assertEqual(detail["evidence"], 2)
        self.assertTrue(any(row["evidence_uid"] == new_uid for row in detail["evidence_preview"]))
        self.assertTrue(
            any(row["draft_action"] == "create" for row in detail["evidence_preview"])
        )
        self.assertEqual(self._dataset_digest(), before_digest)

    def test_fact_reference_guard_update_and_discard(self) -> None:
        created_evidence = self.drafts.create_evidence(
            self.store,
            1,
            {
                "chunk_uid": "1_1",
                "keypoint_uid": "1_1_1",
                "text": "第二次施药间隔 7 天。",
                "keypoint_summary": "施药间隔七天。",
                "event_type_name": "防治",
                "pdf_page_start": 2,
                "pdf_page_end": 2,
            },
            actor="admin",
        )
        new_uid = created_evidence["item"]["evidence_uid"]
        created_fact = self.drafts.create_fact(
            self.store,
            1,
            {
                "s": "氟环唑",
                "p": "施药间隔",
                "o": "7 天",
                "qualifiers": {"生育期": "发病初期"},
                "source_evidence_uids": [new_uid],
            },
            actor="admin",
        )
        new_fact_id = created_fact["item"]["fact_id"]
        self.assertTrue(new_fact_id.startswith("draft-fact-1-"))

        with self.assertRaises(DraftConflictError):
            self.drafts.delete_evidence(self.store, 1, new_uid, actor="admin")

        updated = self.drafts.update_fact(
            self.store,
            1,
            new_fact_id,
            {
                "s": "氟环唑",
                "p": "施药间隔",
                "o": "7–10 天",
                "qualifiers": {"生育期": "发病初期"},
                "source_evidence_uids": [new_uid],
            },
            actor="admin",
        )
        self.assertEqual(updated["item"]["o"], "7–10 天")
        self.assertEqual(updated["item"]["draft_action"], "create")

        self.drafts.delete_fact(self.store, 1, new_fact_id, actor="admin")
        self.drafts.delete_evidence(self.store, 1, new_uid, actor="admin")
        summary = self.drafts.apply_summary(self.store, self.store.summary())
        self.assertEqual(summary["counts"], self.store.summary()["counts"])

        self.drafts.update_fact(
            self.store,
            1,
            "100",
            {
                "s": "氟环唑",
                "p": "防治",
                "o": "玉米南方锈病",
                "qualifiers": {"时期": "发病初期", "方式": "叶面喷雾"},
                "source_evidence_uids": ["1_1_1_1"],
            },
            actor="admin",
        )

        draft_rows = self.drafts.list_drafts(self.store)["items"]
        self.assertTrue(draft_rows)
        discarded = self.drafts.discard_draft(
            self.store, draft_rows[-1]["draft_id"], actor="admin"
        )
        self.assertTrue(discarded["ok"])

    def test_multi_document_fact_overlay_is_consistent_across_documents(self) -> None:
        before = self.drafts.list_documents(self.store, page_size=20)
        self.assertEqual(next(row for row in before["items"] if row["doc_id"] == 2)["facts"], 1)

        self.drafts.delete_fact(self.store, 1, "100", actor="admin")
        after = self.drafts.list_documents(self.store, page_size=20)
        self.assertEqual(next(row for row in after["items"] if row["doc_id"] == 1)["facts"], 0)
        self.assertEqual(next(row for row in after["items"] if row["doc_id"] == 2)["facts"], 0)
        self.assertEqual(self.drafts.list_facts(self.store, 2)["pagination"]["total"], 0)

        drafts = self.drafts.list_drafts(self.store, doc_id=1)["items"]
        self.drafts.discard_draft(self.store, drafts[0]["draft_id"], actor="admin")
        restored = self.drafts.list_documents(self.store, page_size=20)
        self.assertEqual(next(row for row in restored["items"] if row["doc_id"] == 2)["facts"], 1)

    def test_source_endpoint_resolves_stale_doc_id_from_title(self) -> None:
        runtime = {"kb_store": self.store, "active": {}}
        with (
            patch.object(server, "_runtime_data", return_value=runtime),
            patch.object(server, "KB_INGESTION"),
        ):
            client = TestClient(server.app)
            response = client.get("/api/documents/999/source?title=doc1")
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload["doc_id"], 1)
        self.assertEqual(payload["source_kind"], "extracted_text")
        self.assertEqual(payload["text_chunk_total"], 1)

    def test_admin_http_crud_and_permissions(self) -> None:
        runtime = {"kb_store": self.store, "active": {}}
        with (
            patch.object(server, "KB_DRAFT_STORE", self.drafts),
            patch.object(server, "_runtime_data", return_value=runtime),
        ):
            client = TestClient(server.app)
            forbidden = client.get("/api/admin/kb/documents/1/evidence")
            self.assertEqual(forbidden.status_code, 403, forbidden.text)

            role = client.post(
                "/api/auth/login",
                json={"username": "superadmin01", "password": "qazwsx123", "role": "superadmin"},
            )
            self.assertEqual(role.status_code, 200, role.text)

            chunks = client.get("/api/admin/kb/documents/1/chunks?page_size=20")
            self.assertEqual(chunks.status_code, 200, chunks.text)
            self.assertEqual(chunks.json()["pagination"]["total"], 1)
            self.assertEqual(chunks.json()["items"][0]["chunk_uid"], "1_1")
            self.assertIn("发病初期喷施氟环唑", chunks.json()["items"][0]["content"])

            filtered_chunks = client.get(
                "/api/admin/kb/documents/1/chunks?page_size=20&q=1_1"
            )
            self.assertEqual(filtered_chunks.status_code, 200, filtered_chunks.text)
            self.assertEqual(filtered_chunks.json()["pagination"]["total"], 1)
            self.assertEqual(filtered_chunks.json()["items"][0]["match_fields"], ["UID"])

            keypoints = client.get("/api/admin/kb/documents/1/keypoints?page_size=20")
            self.assertEqual(keypoints.status_code, 200, keypoints.text)
            self.assertEqual(keypoints.json()["pagination"]["total"], 1)
            self.assertEqual(keypoints.json()["items"][0]["keypoint_uid"], "1_1_1")
            self.assertEqual(keypoints.json()["items"][0]["chunk_uid"], "1_1")

            detail = client.get("/api/admin/kb/documents/1")
            self.assertEqual(detail.status_code, 200, detail.text)
            self.assertEqual(detail.json()["risk_high"], 1)
            self.assertEqual(detail.json()["risk_findings"][0]["severity"], "high")
            self.assertIn("cross_document_boundary", detail.json()["risk_findings"][0]["flags"])

            created = client.post(
                "/api/admin/kb/documents/1/evidence/drafts",
                json={
                    "chunk_uid": "1_1",
                    "keypoint_uid": "1_1_1",
                    "text": "病叶率达到 5% 时开始防治。",
                    "keypoint_summary": "病叶率百分之五为防治阈值。",
                    "event_type_name": "防治",
                    "pdf_page_start": 2,
                    "pdf_page_end": 2,
                },
            )
            self.assertEqual(created.status_code, 200, created.text)
            evidence_uid = created.json()["item"]["evidence_uid"]

            listed = client.get("/api/admin/kb/documents/1/evidence?page_size=20")
            self.assertEqual(listed.status_code, 200, listed.text)
            self.assertEqual(listed.json()["pagination"]["total"], 2)
            self.assertEqual(listed.json()["drafts"]["evidence_delta"], 1)
            base_item = next(
                item for item in listed.json()["items"] if item["evidence_uid"] == "1_1_1_1"
            )
            self.assertEqual(base_item["context"]["before"], "试验于 2024 年进行。")
            self.assertEqual(base_item["context"]["after"], "施药后 7 天调查一次。")

            drafts_only = client.get(
                "/api/admin/kb/documents/1/evidence?page_size=20&draft_only=true"
            )
            self.assertEqual(drafts_only.status_code, 200, drafts_only.text)
            self.assertEqual(drafts_only.json()["pagination"]["total"], 1)
            self.assertEqual(drafts_only.json()["items"][0]["evidence_uid"], evidence_uid)
            self.assertTrue(drafts_only.json()["draft_only"])

            filtered = client.get(
                "/api/admin/kb/documents/1/evidence?page_size=20&q=1_1_1_1"
            )
            self.assertEqual(filtered.status_code, 200, filtered.text)
            self.assertEqual(filtered.json()["pagination"]["total"], 1)
            self.assertEqual(filtered.json()["items"][0]["evidence_uid"], "1_1_1_1")

            fact = client.post(
                "/api/admin/kb/documents/1/facts/drafts",
                json={
                    "s": "玉米南方锈病",
                    "p": "防治阈值",
                    "o": "病叶率 5%",
                    "qualifiers": {},
                    "source_evidence_uids": [evidence_uid],
                },
            )
            self.assertEqual(fact.status_code, 200, fact.text)
            fact_id = fact.json()["item"]["fact_id"]

            conflict = client.delete(
                f"/api/admin/kb/documents/1/evidence/drafts/{evidence_uid}"
            )
            self.assertEqual(conflict.status_code, 409, conflict.text)
            self.assertIn("结构化事实引用", conflict.text)

            deleted_fact = client.delete(
                f"/api/admin/kb/documents/1/facts/drafts/{fact_id}"
            )
            self.assertEqual(deleted_fact.status_code, 200, deleted_fact.text)
            deleted_evidence = client.delete(
                f"/api/admin/kb/documents/1/evidence/drafts/{evidence_uid}"
            )
            self.assertEqual(deleted_evidence.status_code, 200, deleted_evidence.text)


if __name__ == "__main__":
    unittest.main()
