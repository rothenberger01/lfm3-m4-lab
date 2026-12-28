"""Long input checks across the archived MLX experiments and the standalone controls."""
import json
from pathlib import Path
import sys
import unittest

folder=Path(__file__).resolve().parents[1]/"comparison"
sys.path.insert(0,str(folder))
import context_check as check


class Context(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=check.read(folder/"context-gguf.jsonl")
        cls.cases=check.inputs()

    def test_summary(self):
        data=check.summarize(folder/"context-gguf.jsonl")
        self.assertEqual(data,json.loads((folder/"context-results.json").read_bytes()))
        self.assertEqual(list(data),["512","4352","32000","64768"])
        for n in data.values():
            self.assertEqual(n["mlx_tasor"]["same"],8)
            self.assertGreater(n["dflash"]["drafted"],0)
        self.assertEqual(round(data["32000"]["dflash"]["tps"],2),34.09)
        self.assertEqual(round(data["64768"]["tasor"]["tps"],2),79.20)

    def test_exclude_only_warmups(self):
        self.assertEqual(len(self.rows),72)
        test=check.baseline(self.rows,self.cases)
        self.assertEqual(len(test),64)
        self.assertTrue(all(r["rep"]>=0 for r in test))
        with self.assertRaises(AssertionError):
            check.baseline(self.rows[1:],self.cases)
        with self.assertRaises(AssertionError):
            check.baseline([self.rows[1],self.rows[0],*self.rows[2:]],self.cases)

    def test_invalid_counter_or_cache(self):
        for edit in (dict(reused=512),dict(input_hash="x"),dict(drafted=0,accepted=0),dict(decode_ms=0)):
            with self.assertRaises(AssertionError):
                check.baseline([{**self.rows[0],**edit},*self.rows[1:]],self.cases)
