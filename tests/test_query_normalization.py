from __future__ import annotations

import asyncio
import unittest
from pathlib import Path
from unittest.mock import patch

from online.agentic_retrieval.step_01_llm_task_planner import build_prompt
from online.agentic_retrieval.step_00_schemas import normalize_weather_request
from webapp import server


ROOT = Path(__file__).resolve().parents[1]


class QueryNormalizationTest(unittest.TestCase):
    def test_weather_request_triggers_for_agricultural_work_questions(self) -> None:
        request = normalize_weather_request(
            {},
            question="河南新乡原阳县未来三天适合防南方锈病打药吗？",
        )
        self.assertTrue(request["needed"])
        self.assertEqual(request["location"], "河南新乡原阳县")
        self.assertEqual(request["forecast_days"], 3)

        request = normalize_weather_request({}, question="现在能否打药？")
        self.assertTrue(request["needed"])

    def test_weather_request_ignores_pure_control_questions(self) -> None:
        request = normalize_weather_request({}, question="玉米南方锈病如何防治？")
        self.assertFalse(request["needed"])
        self.assertEqual(request["location"], "")

    def test_planner_prompt_requires_dialect_normalization(self) -> None:
        prompt = build_prompt("苞谷叶子长斑咋治？")
        self.assertIn("方言", prompt)
        self.assertIn("田间口语", prompt)
        self.assertIn("rewritten_question", prompt)
        self.assertIn("否定关系", prompt)

    def test_query_uses_planner_rewritten_question(self) -> None:
        class FakePipeline:
            use_llm_planner = True
            use_llm_auditor = False
            use_llm_synthesizer = False
            final_top_k = 10

            def __init__(self) -> None:
                self.seen_questions: list[str] = []

            def prepare_plan(self, question: str) -> dict:
                self.seen_questions.append(question)
                return {
                    "original_question": question,
                    "rewritten_question": "玉米叶片出现病斑怎么防治？",
                    "need_clarification": False,
                    "intent": "control_measure_question",
                    "answer_type": "text",
                    "slots": {},
                    "query_terms": ["玉米", "病斑", "防治"],
                    "sub_questions": [],
                }

            def run_with_plan(self, question: str, plan: dict) -> dict:
                self.seen_questions.append(question)
                return {
                    "question": question,
                    "plan": plan,
                    "answer": {"answer": "测试答案", "used_evidence_uids": []},
                    "fused_results": [],
                    "audit": {},
                    "view_counts": {},
                }

        fake = FakePipeline()
        request = server.QueryRequest(
            question="苞谷叶子长斑咋治？",
            use_llm_synthesizer=False,
            replay_plan=False,
        )
        with (
            patch.object(server, "_get_pipeline", return_value=fake),
            patch.object(server, "_load_plan_cache", return_value=None),
            patch.object(server, "PLAN_CACHE", {}),
            patch.object(server, "PLAN_CACHE_LOADED", True),
            patch.object(server, "_retrieval_cache_get", return_value=None),
            patch.object(server, "_retrieval_cache_store", return_value=None),
            patch.object(server, "_answer_cache_store", return_value=None),
        ):
            result = asyncio.run(server.api_query(request))

        self.assertEqual(fake.seen_questions[0], "苞谷叶子长斑咋治？")
        self.assertEqual(fake.seen_questions[1], "苞谷叶子长斑咋治？")
        self.assertEqual(result["question"], "苞谷叶子长斑咋治？")
        self.assertEqual(result["normalized_question"], "玉米叶片出现病斑怎么防治？")
        self.assertEqual(result["plan"]["rewritten_question"], "玉米叶片出现病斑怎么防治？")
        self.assertTrue(result["question_normalization"]["changed"])
        self.assertNotIn("dialect_normalization", result)

    def test_frontend_shows_planner_normalization_only(self) -> None:
        script = (ROOT / "webapp" / "static" / "app.js").read_text(encoding="utf-8")
        self.assertNotIn("normalize_dialect", script)
        self.assertNotIn("dialect_normalization", script)
        self.assertIn("result.question_normalization?.changed", script)
        self.assertIn("问题标准化", script)


if __name__ == "__main__":
    unittest.main()
