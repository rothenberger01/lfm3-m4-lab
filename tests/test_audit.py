"""Regression and negative checks for the arithmetic and timing reports."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("speed", "rounding", "rounding/gridwords")]
import analyze
import count
from independent_check import direct


class Speed(unittest.TestCase):
    def test_pooled_rates(self):
        r = analyze.report()["repetitions"]
        self.assertEqual(r["all_pairs"]["ids"], 55962)
        self.assertEqual(round(r["all_pairs"]["decode_tps"], 1), 279.1)
        s = r["by_case"]["x_tool_ru"]
        self.assertEqual(round(s["with_input_tps"], 1), 172.6)
        self.assertEqual(round(s["mean_total_ms"], 1), 283.9)
        self.assertEqual(s["per_pass"], 8.0)

    def test_reject_changed_token(self):
        case = analyze.inputs("extended")["x_tool_ru"]
        ref = next(r for r in analyze.rows("historical")
                   if r.get("tag") == "extended_mlx" and r.get("id") == "x_tool_ru")
        row = next(r for r in analyze.rows("replications") if r.get("case") == "x_tool_ru")
        analyze.check_pair(row, case, ref)
        ref["ids"][-2] += 1
        with self.assertRaisesRegex(ValueError, "Output ID hash"):
            analyze.check_pair(row, case, ref)

    def test_reject_inflated_speed(self):
        row = next(r for r in analyze.rows("replications") if r.get("case") == "x_tool_ru")
        with self.assertRaisesRegex(ValueError, "Inconsistent rate"):
            analyze.timing({**row, "tps": row["tps"] + 1})

    def test_readme(self):
        results = analyze.repetitions()["by_case"]
        text = (ROOT / "speed/README.md").read_text(encoding="utf-8")
        for key, s in results.items():
            row = next(line for line in text.splitlines() if line.startswith(f"| {key} |"))
            cells = [x.strip() for x in row.strip("|").split("|")]
            self.assertEqual(cells[2:], [f"{s['decode_tps']:.1f}", f"{s['with_input_tps']:.1f}",
                                        f"{s['mean_ttft_ms']:.1f}", f"{s['per_pass']:.2f}"])


class Rounding(unittest.TestCase):
    def test_example(self):
        self.assertEqual(count.verify()[-1], 185408)
        for x in range(-32, 33):
            self.assertEqual(direct(x, [2, 4, 8]), direct(x, [2, 8]))
        self.assertEqual((direct(5, [2, 8]), direct(5, [8])), (0, 8))
        self.assertEqual((direct(11, [2, 8]), direct(11, [8])), (16, 8))

    def test_negative_odd_inputs(self):
        self.assertEqual(count.step(-1, 4, 0), 0)
        self.assertEqual(count.step(-1, 4, 8), -1)


if __name__ == "__main__":
    unittest.main()
