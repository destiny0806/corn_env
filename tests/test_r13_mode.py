from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

import online.agentic_retrieval.step_09_pipeline as pipeline_module
from online.agentic_retrieval.step_00_schemas import VIEW_VECTOR
from webapp import server


ROOT = Path(__file__).resolve().parents[1]


class R13ModeTest(unittest.TestCase):
    def test_web_exposes_only_r13(self) -> None:
        self.assertEqual(list(server.MODE_CONFIG), ["r13"])
        config = server.MODE_CONFIG["r13"]
        self.assertEqual(config["views"], [VIEW_VECTOR])
        self.assertEqual(config["final_top_k"], 10)
        self.assertEqual(config["view_top_k"], 20)
        self.assertFalse(config["enable_sub_questions"])
        self.assertNotIn("vkp", server.MODE_CONFIG)

    def test_query_defaults_to_r13_and_rejects_vkp(self) -> None:
        request = server.QueryRequest(question="玉米南方锈病如何防治？")
        self.assertEqual(request.mode, "r13")
        with self.assertRaises(ValidationError):
            server.QueryRequest(question="玉米南方锈病如何防治？", mode="vkp")

    def test_metadata_uses_r13_default(self) -> None:
        with (
            patch.object(server, "_doc_titles", return_value={}),
            patch.object(server, "_doc_authors", return_value={}),
        ):
            meta = server.api_meta()
        self.assertEqual(meta["default_mode"], "r13")
        self.assertEqual([item["id"] for item in meta["modes"]], ["r13"])
        self.assertTrue(meta["r13_config_id"].startswith("R13-direct-section-"))
        self.assertTrue(meta["version"])

    def test_r13_defaults_are_direct_plus_section(self) -> None:
        self.assertEqual(os.environ.get("KG_VECTOR_ROUTES"), "direct,section")
        self.assertEqual(os.environ.get("KG_VECTOR_VARIANTS"), "full")
        self.assertEqual(os.environ.get("KG_VECTOR_CONSENSUS"), "0")
        self.assertEqual(os.environ.get("KG_VECTOR_SLOT_RERANK"), "0")
        self.assertEqual(os.environ.get("KG_VECTOR_CONDITION_MODE"), "off")

    def test_vector_only_pipeline_does_not_construct_legacy_views(self) -> None:
        with (
            patch.object(pipeline_module, "VectorViewRetriever") as vector_cls,
            patch.object(pipeline_module, "EntityConstraintViewRetriever") as entity_cls,
            patch.object(pipeline_module, "PathViewRetriever") as path_cls,
            patch.object(pipeline_module, "RelationViewRetriever") as relation_cls,
            patch.object(pipeline_module, "KGEvidenceViewRetriever") as kg_cls,
        ):
            vector_cls.return_value.encoder = object()
            pipeline = pipeline_module.AgenticRetrievalPipeline(
                enabled_views=[VIEW_VECTOR],
                verbose=False,
            )

        vector_cls.assert_called_once()
        entity_cls.assert_not_called()
        path_cls.assert_not_called()
        relation_cls.assert_not_called()
        kg_cls.assert_not_called()
        self.assertIs(pipeline.vector_view, vector_cls.return_value)
        self.assertIsNone(pipeline.entity_view)
        self.assertIsNone(pipeline.path_view)
        self.assertIsNone(pipeline.relation_view)
        self.assertIsNone(pipeline.kg_view)

    def test_frontend_has_no_vkp_option(self) -> None:
        html = (ROOT / "webapp" / "static" / "index.html").read_text(encoding="utf-8")
        script = (ROOT / "webapp" / "static" / "app.js").read_text(encoding="utf-8")
        self.assertNotIn('value="vkp"', html)
        self.assertIn('mode: "r13"', script)


if __name__ == "__main__":
    unittest.main()
