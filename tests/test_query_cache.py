from __future__ import annotations

import asyncio
import unittest
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

from webapp import server


ROOT = Path(__file__).resolve().parents[1]


class FailingPipeline:
    use_llm_planner = False
    use_llm_auditor = False
    use_llm_synthesizer = False
    final_top_k = 10

    def __init__(self) -> None:
        self.plan_calls = 0

    def prepare_plan(self, question: str) -> dict:
        self.plan_calls += 1
        return {
            "original_question": question,
            "rewritten_question": question,
            "need_clarification": False,
            "intent": "control_measure_question",
            "answer_type": "evidence_based_answer",
            "slots": {},
            "query_terms": ["玉米", "南方锈病", "防治"],
            "sub_questions": [],
        }

    def run_with_plan(self, question: str, plan: dict) -> dict:
        return {
            "question": question,
            "plan": plan,
            "answer": {"answer": "测试答案", "used_evidence_uids": []},
            "fused_results": [],
            "audit": {},
            "view_counts": {},
        }


class QueryCacheTest(unittest.TestCase):
    def test_answer_cache_does_not_reuse_live_weather_answer(self) -> None:
        with (
            patch.object(server, "ANSWER_CACHE", OrderedDict()),
            patch.object(
                server,
                "ANSWER_CACHE_STATS",
                {"hits": 0, "misses": 0, "stores": 0, "evictions": 0},
            ),
        ):
            server._answer_cache_store(
                "weather-key",
                {"answer": "依赖实时天气"},
                weather_dependent=True,
            )
            self.assertIsNone(
                server._answer_cache_get("weather-key", allow_live_weather=False)
            )
            self.assertEqual(
                server._answer_cache_get("weather-key", allow_live_weather=True),
                {"answer": "依赖实时天气"},
            )

            server._answer_cache_store("static-key", {"answer": "不依赖实时天气"})
            self.assertEqual(
                server._answer_cache_get("static-key", allow_live_weather=False),
                {"answer": "不依赖实时天气"},
            )

    def test_api_query_reuses_generated_plan(self) -> None:
        fake = FailingPipeline()
        request = server.QueryRequest(
            question="玉米南方锈病如何防治？",
            use_llm_planner=True,
            use_llm_synthesizer=False,
            replay_plan=True,
        )
        with (
            patch.object(server, "_get_pipeline", return_value=fake),
            patch.object(server, "_load_plan_cache", return_value=None),
            patch.object(server, "PLAN_CACHE", {}),
            patch.object(server, "PLAN_CACHE_LOADED", True),
            patch.object(server, "RUNTIME_PLAN_CACHE", OrderedDict()),
            patch.object(server, "configure_llm_runtime", return_value=None),
            patch.object(server, "_retrieval_cache_get", return_value=None),
            patch.object(server, "_retrieval_cache_store", return_value=None),
            patch.object(server, "_answer_cache_store", return_value=None),
        ):
            first = asyncio.run(server.api_query(request))
            second = asyncio.run(server.api_query(request))

        self.assertEqual(fake.plan_calls, 1)
        self.assertFalse(first["used_cached_plan"])
        self.assertTrue(second["used_cached_plan"])

    def test_retrieval_cache_key_changes_with_plan(self) -> None:
        base = {
            "mode": "r13",
            "top_k": 10,
            "use_llm_auditor": False,
            "session_context": {},
        }
        key_a = server._retrieval_cache_key(
            "玉米南方锈病如何防治？",
            plan={"query_terms": ["玉米", "南方锈病"]},
            **base,
        )
        key_b = server._retrieval_cache_key(
            "玉米南方锈病如何防治？",
            plan={"query_terms": ["玉米", "锈病", "防治"]},
            **base,
        )
        self.assertNotEqual(key_a, key_b)

    def test_cached_answer_has_no_forced_ui_delay(self) -> None:
        script = (ROOT / "webapp" / "static" / "app.js").read_text(encoding="utf-8")
        self.assertIn("const CACHED_ANSWER_MIN_DISPLAY_MS = 0;", script)


if __name__ == "__main__":
    unittest.main()
