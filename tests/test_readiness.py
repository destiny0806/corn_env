from __future__ import annotations

import unittest

from webapp.readiness import (
    STATUS_BLOCKED,
    STATUS_CONFIGURED,
    STATUS_DEGRADED,
    STATUS_READY,
    build_readiness,
    component,
)


class ReadinessTest(unittest.TestCase):
    def test_required_failure_blocks_aggregate(self) -> None:
        readiness = build_readiness(
            [
                component("web", "Web", STATUS_READY, "ok"),
                component("vector", "向量库", STATUS_BLOCKED, "missing"),
                component("qa", "问答数据", STATUS_DEGRADED, "missing", required=False),
            ],
            checked_at="2026-11-30 12:00:00",
        )
        self.assertEqual(readiness["status"], STATUS_BLOCKED)
        self.assertEqual(readiness["blocking_components"], ["vector"])
        self.assertEqual(readiness["counts"][STATUS_DEGRADED], 1)

    def test_optional_failure_does_not_block_or_degrade_core(self) -> None:
        readiness = build_readiness(
            [
                component("web", "Web", STATUS_READY, "ok"),
                component("llm", "LLM", STATUS_CONFIGURED, "configured"),
                component("neo4j", "Neo4j", STATUS_BLOCKED, "offline", required=False),
            ],
            checked_at="2026-11-30 12:00:00",
        )
        self.assertEqual(readiness["status"], STATUS_READY)
        self.assertEqual(readiness["blocking_components"], [])

    def test_required_degradation_is_reported(self) -> None:
        readiness = build_readiness(
            [
                component("web", "Web", STATUS_READY, "ok"),
                component("metadata", "元数据", STATUS_DEGRADED, "fallback", required=True),
            ],
            checked_at="2026-11-30 12:00:00",
        )
        self.assertEqual(readiness["status"], STATUS_DEGRADED)
        self.assertEqual(readiness["degraded_components"], ["metadata"])


if __name__ == "__main__":
    unittest.main()
