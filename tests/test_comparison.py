"""Guard the four-mode interpretation and reject corrupted or incomplete timing rows."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json
import unittest

folder = Path(__file__).resolve().parents[1] / "comparison"
spec = spec_from_file_location("compare_m4", folder / "analyze.py")
cmp = module_from_spec(spec)
spec.loader.exec_module(cmp)


class TestComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(map(json.loads,(folder / "m4.jsonl").read_bytes().splitlines()))
        cmp.validate(cls.rows)
        cls.data = cmp.summarize(cls.rows, cmp.transcripts(cls.rows))

    def test_all_rows(self):
        self.assertEqual(self.data, cmp.read(folder/"results.json"))
        self.assertEqual(len(self.rows), 224)
        d = self.data["all"]
        for pair in ("mlx_tasor", "gguf_dflash"):
            self.assertEqual(d[pair]["identical"], 56)
        self.assertEqual(d["dflash_tasor"]["identical"], 24)
        self.assertEqual(set(d["same"]),set(cmp.GROUPS["calls"]+cmp.GROUPS["familiar"]))
        for mode in cmp.MODES:
            self.assertEqual(d[mode]["exact"], 24)
            self.assertEqual(d[mode]["distinct"], 14)

    def test_schedule(self):
        for m in cmp.MODES:
            self.assertEqual({seq.index(m) for seq in cmp.PLAN["rounds"]}, set(range(4)))
        with self.assertRaises(AssertionError):
            cmp.validate(self.rows[:-1])
        with self.assertRaises(AssertionError):
            cmp.validate(self.rows[1:]+self.rows[:1])

    def test_corrupt_rows(self):
        for field in ({"n":0}, {"input_hash":"x"}, {"ttft_ms":1e6}, {"end_ns":0}):
            with self.assertRaises(AssertionError):
                cmp.validate([{**self.rows[0],**field}]+self.rows[1:])
        broken = [dict(r,drafted=0) if r["mode"]=="dflash" else r for r in self.rows]
        with self.assertRaises(AssertionError):
            cmp.validate(broken)

    def test_rate_is_pooled_after_token_one(self):
        x = cmp.stats([dict(n=n,total_ms=ms,ttft_ms=100,start_ns=0,end_ns=ms*10**6)
                       for n,ms in [(10,150),(12,250)]])
        self.assertEqual(x["tps"],100)
        self.assertEqual(x["full_ms"],200)
