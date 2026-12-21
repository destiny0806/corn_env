from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class IncrementalNormalizationTest(unittest.TestCase):
    def test_only_new_document_terms_are_processed_and_old_canonicals_are_frozen(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "base"
            release = root / "release"
            for dataset in (base, release):
                (dataset / "10_normalization_result").mkdir(parents=True)
            write_json(base / "01_documents.json", [{"doc_id": 1, "doc_title": "旧文献"}])
            write_json(
                release / "01_documents.json",
                [{"doc_id": 1, "doc_title": "旧文献"}, {"doc_id": 2, "doc_title": "新文献"}],
            )
            write_jsonl(
                base / "07_triple_mentions.jsonl",
                [
                    {
                        "doc_id": 1,
                        "s": "旧药剂",
                        "p": "防治",
                        "o": "玉米南方锈病",
                        "qualifiers": {},
                    }
                ],
            )
            write_jsonl(
                release / "07_triple_mentions.jsonl",
                [
                    {
                        "doc_id": 1,
                        "s": "旧药剂",
                        "p": "防治",
                        "o": "玉米南方锈病",
                        "qualifiers": {},
                    },
                    {
                        "doc_id": 2,
                        "s": "南方玉米锈病",
                        "p": "防治",
                        "o": "新药剂",
                        "qualifiers": {
                            "location": "河南省",
                            "time": "2025年",
                            "disease": "南方玉米锈病",
                        },
                    },
                ],
            )
            for name in ("entities", "relations", "locations", "times", "crops", "diseases"):
                write_json(
                    base / "10_normalization_result" / f"10_{name}_replace_map.json",
                    {"name": name, "global_replace_map": {}},
                )
            write_json(
                base / "10_normalization_result" / "10_diseases_replace_map.json",
                {
                    "name": "diseases",
                    "global_replace_map": {"南方玉米锈病": "玉米南方锈病"},
                },
            )
            write_json(
                base / "10_normalization_result" / "10_entities_replace_map.json",
                {"name": "entities", "global_replace_map": {"旧名称": "旧药剂"}},
            )

            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "20_incremental_normalize.py"),
                    "--output",
                    str(release),
                    "--base-output",
                    str(base),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertGreaterEqual(payload["terms"], 3)
            disease_map = json.loads(
                (
                    release
                    / "10_normalization_result"
                    / "10_diseases_replace_map.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(
                disease_map["global_replace_map"]["南方玉米锈病"],
                "玉米南方锈病",
            )
            entity_map = json.loads(
                (
                    release
                    / "10_normalization_result"
                    / "10_entities_replace_map.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(entity_map["global_replace_map"]["旧名称"], "旧药剂")
            self.assertNotIn("新药剂", entity_map["global_replace_map"])
            lexicon = json.loads(
                (
                    release
                    / "10_normalization_result"
                    / "10_normalization_lexicon.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(
                lexicon["categories"]["entities"]["新药剂"]["action"],
                "new_canonical",
            )
            self.assertEqual(
                lexicon["categories"]["diseases"]["南方玉米锈病"]["action"],
                "map_to_existing",
            )
            self.assertTrue(
                (
                    release
                    / "10_normalization_result"
                    / "10_normalization_delta.jsonl"
                ).is_file()
            )


if __name__ == "__main__":
    unittest.main()
