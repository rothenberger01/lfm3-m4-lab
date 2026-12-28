"""Check headline values and how the audit handles corrupt trials and near-misses."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import audit


class Benchmarks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = audit.audit()

    def test_frozen_results(self):
        self.assertEqual(self.report, audit.read(audit.ROOT / "results.json"))
        self.assertEqual(self.report["context"]["totals"], [896, 105, 119860])
        self.assertEqual(self.report["context"]["paired"]["duel64-64768"], [48.97, 79.2, 1.62, 8])
        self.assertEqual(self.report["context"]["variants"]["32000"], [43.21, 54.79, 74.59, 114.85])
        self.assertEqual(self.report["final"]["subsets"]["new66"]["faster"], 63)
        self.assertEqual(self.report["dev"]["ru_03"]["samples"][0], 887.50)
        self.assertEqual(self.report["new"]["bind"]["tps"], 352.27)
        self.assertEqual(self.report["new"]["scores"]["exact_calls_only"], 19)

    def test_wrong_token_and_duration(self):
        base = audit.DATA / "short/dev"
        row = audit.rows(base / "engine.jsonl")[0]
        ref = audit.read(base / "mlx.json")[row["id"]]
        for edit, error in [({"ids": [123] + row["ids"][1:]}, "token mismatch"),
                            ({"ttft_ms": row["total_ms"]}, "duration"),
                            ({"tps": row["tps"] * 2}, "rate"),
                            ({"accepted": [1]}, "accepted")]:
            with self.subTest(error), self.assertRaisesRegex(ValueError, error):
                audit.check_row({**row, **edit}, ref, "tps")

    def test_overlap_and_wrong_repeat(self):
        def group(path):
            return [r for r in audit.rows(audit.DATA / path) if r["batch"] == "interleave/duel64"]
        a, b = group("alternating-mlx.jsonl"), group("engine.jsonl")
        with self.assertRaisesRegex(ValueError, "repeated pair"):
            audit.compare(a[:-1] + [a[0]], b)
        a[0]["ended"] = max(x["ended"] for x in b)
        with self.assertRaisesRegex(ValueError, "overlap"):
            audit.compare(a, b)

    def test_order_extra_text_and_truncation(self):
        base = audit.DATA / "short/new"
        k = "slots_new_ru_00"
        expected = audit.read(base / "expected.json")[k]
        text = audit.read(base / "transcripts.json")[k]["answer"]
        self.assertEqual(audit.grade(text, True, expected), (True, True))
        self.assertEqual(audit.grade("Intro\n" + text, True, expected), (False, True))
        self.assertEqual(audit.grade(text, False, expected), (False, False))
        self.assertEqual(audit.grade(text, True, expected[::-1]), (False, False))
        self.assertEqual(audit.grade(text + "\n" + text, True, expected), (False, False))
        self.assertEqual(audit.grade(text, True, []), (False, False))
        self.assertEqual(audit.grade("6", True, []), (True, True))


if __name__ == "__main__":
    unittest.main()
