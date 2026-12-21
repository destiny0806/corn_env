from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from webapp.kb_risk_review import KnowledgeRiskReviewStore, RiskReviewError
from webapp.knowledge_base import KnowledgeBaseStore


ROOT = Path(__file__).resolve().parents[1]


DOCUMENT = {
    "doc_id": 1,
    "title": "玉米南方锈病暴发原因分析",
    "source_name": "doc1.pdf",
    "num_blocks": 1,
}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class KnowledgeRiskReviewTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dataset = self.root / "03_dataset"
        self.dataset.mkdir()
        (self.dataset / "01_documents.json").write_text(
            json.dumps([DOCUMENT], ensure_ascii=False), encoding="utf-8"
        )
        (self.dataset / "03_structure.json").write_text(
            json.dumps({"documents": []}), encoding="utf-8"
        )
        chunks = [
            {
                "doc_id": 1,
                "chunk_uid": "1_1",
                "section_id": 1,
                "title_path": ["玉米南方锈病暴发原因分析"],
                "content": "主文献内容。",
                "pdf_page_start": 1,
                "pdf_page_end": 1,
            },
            {
                "doc_id": 1,
                "chunk_uid": "1_2",
                "section_id": 2,
                "title_path": ["另一篇玉米病虫害论文"],
                "content": "另一篇文章的作者和摘要。",
                "pdf_page_start": 2,
                "pdf_page_end": 2,
            },
            {
                "doc_id": 1,
                "chunk_uid": "1_3",
                "section_id": 3,
                "title_path": ["另一篇玉米病虫害论文", "示范结果"],
                "content": "另一篇文章的试验结果。",
                "pdf_page_start": 2,
                "pdf_page_end": 2,
            },
            {
                "doc_id": 1,
                "chunk_uid": "1_4",
                "section_id": 4,
                "title_path": ["参考文献："],
                "content": "另一篇文章的参考文献。",
                "pdf_page_start": 2,
                "pdf_page_end": 2,
            },
        ]
        _write_jsonl(self.dataset / "04_chunks.jsonl", chunks)
        _write_jsonl(
            self.dataset / "05_keypoints.jsonl",
            [
                {"doc_id": 1, "chunk_uid": "1_2", "keypoint_uid": "1_2_1"},
                {"doc_id": 1, "chunk_uid": "1_3", "keypoint_uid": "1_3_1"},
            ],
        )
        _write_jsonl(
            self.dataset / "06_evidence.jsonl",
            [
                {
                    "doc_id": 1,
                    "chunk_uid": "1_1",
                    "keypoint_uid": "1_1_1",
                    "evidence_uid": "1_1_1_1",
                    "text": "主文献证据。",
                },
                {
                    "doc_id": 1,
                    "chunk_uid": "1_2",
                    "keypoint_uid": "1_2_1",
                    "evidence_uid": "1_2_1_1",
                    "text": "混入文章证据一。",
                },
                {
                    "doc_id": 1,
                    "chunk_uid": "1_3",
                    "keypoint_uid": "1_3_1",
                    "evidence_uid": "1_3_1_1",
                    "text": "混入文章证据二。",
                },
            ],
        )
        _write_jsonl(
            self.dataset / "11_facts.jsonl",
            [
                {
                    "fact_id": 1,
                    "s": "主文献事实",
                    "p": "来源",
                    "o": "主文献",
                    "source_doc_ids": [1],
                    "source_chunk_uids": ["1_1"],
                },
                {
                    "fact_id": 2,
                    "s": "混入文章事实一",
                    "p": "来源",
                    "o": "另一篇文章",
                    "source_doc_ids": [1],
                    "source_chunk_uids": ["1_2"],
                },
                {
                    "fact_id": 3,
                    "s": "混入文章事实二",
                    "p": "来源",
                    "o": "另一篇文章",
                    "source_doc_ids": [1],
                    "source_chunk_uids": ["1_3"],
                },
            ],
        )
        audit_dir = self.dataset / "_audit"
        audit_dir.mkdir()
        self.audit_path = audit_dir / "177_boundary_audit.jsonl"
        _write_jsonl(
            self.audit_path,
            [
                {
                    "doc_id": 1,
                    "chunk_uid": "1_2",
                    "chunk_id": 2,
                    "title_path": ["另一篇玉米病虫害论文"],
                    "pdf_page_start": 2,
                    "pdf_page_end": 2,
                    "severity": "high",
                    "flags": ["abstract_keywords_after_first_page"],
                    "snippet": "另一篇文章的作者和摘要。",
                },
                {
                    "doc_id": 1,
                    "chunk_uid": "",
                    "chunk_id": None,
                    "title_path": [],
                    "pdf_page_start": None,
                    "pdf_page_end": None,
                    "severity": "medium",
                    "flags": ["multiple_abstract_sections_in_document"],
                    "snippet": "abstract_chunks=[1, 2]",
                },
            ],
        )
        self.store = KnowledgeBaseStore(self.dataset)
        self.review = KnowledgeRiskReviewStore(self.root / "05_ingest")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _payload(self) -> dict:
        return {
            "doc_id": 1,
            "title": DOCUMENT["title"],
            "risk_high": 1,
            "risk_medium": 1,
        }

    def test_related_findings_are_grouped_with_impact_scope(self) -> None:
        payload = self.review.apply_document(self.store, self._payload())
        self.assertEqual(len(payload["risk_groups"]), 1)
        group = payload["risk_groups"][0]
        self.assertEqual(group["title"], "摘要或关键词出现在首页之后")
        self.assertEqual(group["foreign_title"], "另一篇玉米病虫害论文")
        self.assertEqual(group["impact"]["chunk_uids"], ["1_2", "1_3", "1_4"])
        self.assertEqual(group["impact"]["chunk_count"], 3)
        self.assertEqual(group["impact"]["evidence_count"], 2)
        self.assertEqual(group["impact"]["fact_count"], 2)
        self.assertEqual(len(group["member_finding_ids"]), 2)
        self.assertEqual(group["review"]["status"], "pending")
        self.assertFalse(payload["risk_summary"]["source_mutated"])

    def test_review_overlay_persists_and_never_mutates_audit(self) -> None:
        before = hashlib.sha256(self.audit_path.read_bytes()).hexdigest()
        finding_ids = [
            row["finding_id"] for row in self.store.risk_findings_for_document(1)
        ]
        result = self.review.decide(
            self.store,
            1,
            finding_ids,
            status="confirmed",
            note="已核对原页，第二篇文章需要拆分。",
            reviewer="admin",
        )
        self.assertEqual(len(result["entries"]), 2)
        after = hashlib.sha256(self.audit_path.read_bytes()).hexdigest()
        self.assertEqual(before, after)
        self.assertTrue(self.review.state_path.is_file())
        self.assertTrue(self.review.audit_path.is_file())

        payload = self.review.apply_document(self.store, self._payload())
        group = payload["risk_groups"][0]
        self.assertEqual(group["review"]["status"], "confirmed")
        self.assertIn("核对原页", group["review"]["note"])
        self.assertEqual(payload["risk_summary"]["reviewed_groups"], 1)

    def test_same_review_is_idempotent(self) -> None:
        finding_ids = [
            row["finding_id"] for row in self.store.risk_findings_for_document(1)
        ]
        kwargs = {
            "status": "deferred",
            "note": "等待文献修复版本。",
            "reviewer": "admin",
        }
        self.review.decide(self.store, 1, finding_ids, **kwargs)
        lines = self.review.audit_path.read_text(encoding="utf-8").splitlines()
        self.review.decide(self.store, 1, finding_ids, **kwargs)
        self.assertEqual(
            len(self.review.audit_path.read_text(encoding="utf-8").splitlines()),
            len(lines),
        )

    def test_unknown_finding_and_invalid_status_are_rejected(self) -> None:
        with self.assertRaises(RiskReviewError):
            self.review.decide(
                self.store,
                1,
                ["rf_unknown"],
                status="confirmed",
            )
        with self.assertRaises(RiskReviewError):
            self.review.decide(
                self.store,
                1,
                [self.store.risk_findings_for_document(1)[0]["finding_id"]],
                status="approved",
            )

    def test_web_risk_ui_is_wired(self) -> None:
        app_js = (ROOT / "webapp" / "static" / "app.js").read_text(encoding="utf-8")
        index_html = (ROOT / "webapp" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn("function kbRiskCard", app_js)
        self.assertIn("data-kb-risk-review-status", app_js)
        self.assertIn("/risks/review", app_js)
        self.assertIn('id="kbRiskReviewDialog"', index_html)
        self.assertIn('id="kbRiskReviewForm"', index_html)


if __name__ == "__main__":
    unittest.main()
