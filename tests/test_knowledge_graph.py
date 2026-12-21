from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from webapp.knowledge_graph import KnowledgeGraphStore


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class KnowledgeGraphStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.dataset = Path(self.temp.name)
        write_json(
            self.dataset / "01_documents.json",
            [
                {"doc_id": 1, "doc_title": "玉米南方锈病研究", "source_name": "a.pdf"},
                {"doc_id": 2, "doc_title": "玉米病害防治", "source_name": "b.pdf"},
            ],
        )
        write_jsonl(
            self.dataset / "06_evidence.jsonl",
            [
                {
                    "evidence_uid": "1_1_1_1",
                    "doc_id": 1,
                    "chunk_uid": "1_1",
                    "keypoint_uid": "1_1_1",
                    "text": "玉米南方锈病由多堆柄锈菌引起。",
                    "pdf_page_start": 1,
                    "pdf_page_end": 1,
                },
                {
                    "evidence_uid": "1_2_1_1",
                    "doc_id": 1,
                    "chunk_uid": "1_2",
                    "keypoint_uid": "1_2_1",
                    "text": "多堆柄锈菌可以侵染玉米叶片。",
                    "pdf_page_start": 2,
                    "pdf_page_end": 2,
                },
                {
                    "evidence_uid": "2_1_1_1",
                    "doc_id": 2,
                    "chunk_uid": "2_1",
                    "keypoint_uid": "2_1_1",
                    "text": "戊唑醇可用于防治玉米南方锈病。",
                    "pdf_page_start": 3,
                    "pdf_page_end": 3,
                },
            ],
        )
        write_jsonl(
            self.dataset / "11_facts.jsonl",
            [
                {
                    "fact_id": 1,
                    "s": "玉米南方锈病",
                    "p": "病原为",
                    "o": "多堆柄锈菌",
                    "qualifiers": {"crop": "玉米", "disease": "南方锈病"},
                    "source_evidence_uids": ["1_1_1_1"],
                    "source_doc_ids": [1],
                    "source_count": 3,
                },
                {
                    "fact_id": 2,
                    "s": "多堆柄锈菌",
                    "p": "侵染",
                    "o": "玉米叶片",
                    "qualifiers": {},
                    "source_evidence_uids": ["1_2_1_1"],
                    "source_doc_ids": [1],
                    "source_count": 1,
                },
                {
                    "fact_id": 3,
                    "s": "戊唑醇",
                    "p": "防治",
                    "o": "玉米南方锈病",
                    "qualifiers": {},
                    "source_evidence_uids": ["2_1_1_1"],
                    "source_doc_ids": [2],
                    "source_count": 2,
                },
                {
                    "fact_id": 4,
                    "s": "河南省",
                    "p": "发生",
                    "o": "玉米南方锈病",
                    "qualifiers": {"location": "河南省"},
                    "source_evidence_uids": ["2_1_1_1"],
                    "source_doc_ids": [2],
                    "source_count": 1,
                },
            ],
        )
        self.store = KnowledgeGraphStore(self.dataset)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_summary_and_search(self) -> None:
        summary = self.store.summary()
        self.assertEqual(summary["documents"], 2)
        self.assertEqual(summary["entities"], 5)
        self.assertEqual(summary["facts"], 4)
        self.assertEqual(summary["evidence"], 3)
        self.assertEqual(summary["default_entity"], "玉米南方锈病")
        result = self.store.search("南方锈病", limit=3)
        self.assertEqual(result["items"][0]["entity"], "玉米南方锈病")
        self.assertEqual(result["items"][0]["type"], "病害")

    def test_public_neighbors_hide_internal_ids(self) -> None:
        payload = self.store.neighbors("玉米南方锈病", limit=8, include_internal=False)
        self.assertEqual(payload["depth"], 1)
        self.assertGreater(payload["stats"]["center_degree"], 0)
        source = payload["relations"][0]["sources"][0]
        self.assertEqual(source["page_label"], "第 1 页")
        self.assertNotIn("evidence_uid", source)
        self.assertNotIn("doc_id", source)
        self.assertNotIn("fact_id", payload["relations"][0])

    def test_overview_is_a_bounded_public_thumbnail(self) -> None:
        payload = self.store.overview(include_internal=False)
        self.assertTrue(payload["overview"])
        self.assertGreater(len(payload["graph"]["nodes"]), 0)
        self.assertGreater(len(payload["graph"]["edges"]), 0)
        self.assertEqual(payload["entity"]["label"], "全库知识图谱")
        self.assertNotIn("fact_id", payload["graph"]["edges"][0])
        self.assertNotIn("evidence_uid", payload["graph"]["edges"][0]["sources"][0])

    def test_admin_neighbors_keep_provenance_and_predicate_filter(self) -> None:
        payload = self.store.neighbors(
            "玉米南方锈病",
            predicate="病原",
            limit=8,
            include_internal=True,
        )
        self.assertEqual(len(payload["relations"]), 1)
        relation = payload["relations"][0]
        self.assertEqual(relation["predicate"], "病原为")
        self.assertIn("fact_id", relation)
        self.assertIn("evidence_uid", relation["sources"][0])

    def test_two_hop_neighbors_include_distant_entity(self) -> None:
        payload = self.store.neighbors("戊唑醇", depth=2, limit=12)
        labels = {node["label"] for node in payload["graph"]["nodes"]}
        self.assertIn("玉米南方锈病", labels)
        self.assertIn("多堆柄锈菌", labels)

    def test_relation_query_and_path(self) -> None:
        relations = self.store.query_relations(subject="多堆柄锈菌", limit=5)
        self.assertEqual(relations["total"], 1)
        self.assertEqual(relations["relations"][0]["object"], "玉米叶片")
        path = self.store.path("多堆柄锈菌", "戊唑醇", max_hops=3)
        self.assertTrue(path["found"])
        self.assertEqual(path["hops"], 2)
        self.assertEqual(path["edges"][0]["predicate"], "病原为")
        self.assertEqual(path["edges"][1]["predicate"], "防治")

    def test_http_permissions_and_internal_fields(self) -> None:
        from fastapi.testclient import TestClient

        from webapp import server

        client = TestClient(server.app)
        snapshot = {
            "version": "test-graph",
            "dataset_dir": str(self.dataset),
            "active": {"source": "baseline", "dataset_dir": str(self.dataset)},
            "graph_store": self.store,
            "graph_summary": self.store.summary(),
            "kb_store": None,
        }
        with patch.object(server, "_runtime_data", return_value=snapshot):
            summary = client.get("/api/graph/summary")
            self.assertEqual(summary.status_code, 200)
            self.assertEqual(summary.json()["role"], "user")

            overview = client.get("/api/graph/overview")
            self.assertEqual(overview.status_code, 200)
            self.assertTrue(overview.json()["overview"])
            self.assertNotIn("fact_id", overview.json()["graph"]["edges"][0])

            public_graph = client.get(
                "/api/graph/neighbors",
                params={"entity": "玉米南方锈病", "depth": 1, "limit": 8},
            )
            self.assertEqual(public_graph.status_code, 200)
            self.assertNotIn("fact_id", public_graph.json()["relations"][0])
            self.assertNotIn(
                "evidence_uid", public_graph.json()["relations"][0]["sources"][0]
            )

            denied = client.get(
                "/api/graph/neighbors",
                params={"entity": "玉米南方锈病", "depth": 2},
            )
            self.assertEqual(denied.status_code, 403)

            login = client.post(
                "/api/auth/login",
                json={"username": "admin01", "password": "Shihe@Admin1", "role": "admin"},
            )
            self.assertEqual(login.status_code, 200, login.text)
            admin_graph = client.get(
                "/api/graph/neighbors",
                params={"entity": "玉米南方锈病", "depth": 2, "limit": 8},
            )
            self.assertEqual(admin_graph.status_code, 200)
            self.assertIn("fact_id", admin_graph.json()["relations"][0])

            path = client.get(
                "/api/admin/graph/path",
                params={"source": "多堆柄锈菌", "target": "戊唑醇", "max_hops": 3},
            )
            self.assertEqual(path.status_code, 200)
            self.assertTrue(path.json()["found"])

    def test_graph_ui_has_large_draggable_canvas(self) -> None:
        root = Path(__file__).resolve().parents[1]
        html = (root / "webapp" / "static" / "index.html").read_text(encoding="utf-8")
        script = (root / "webapp" / "static" / "app.js").read_text(encoding="utf-8")
        styles = (root / "webapp" / "static" / "styles.css").read_text(encoding="utf-8")
        for element_id in ("graphSvg", "graphOverviewBtn", "graphRelayoutBtn", "graphFitBtn"):
            self.assertIn(f'id="{element_id}"', html)
        for marker in (
            "startGraphLayout",
            "stepGraphLayout",
            "beginGraphDrag",
            "moveGraphDrag",
            "endGraphDrag",
            'selectEntity = event.type === "pointerup"',
            "getScreenCTM",
            "requestAnimationFrame",
            'addEventListener("pointerdown"',
            "is-pinned",
            "连接实体",
            "graph-neighbor-card",
            "visibleNeighbors",
        ):
            self.assertIn(marker, script)
        for marker in (
            ".graph-page .graph-inner",
            "--graph-panel-height",
            ".graph-detail-card { display: flex",
            ".graph-node.is-dragging",
            "@keyframes graphNodePulse",
            ".graph-neighbor-card",
        ):
            self.assertIn(marker, styles)


if __name__ == "__main__":
    unittest.main()
