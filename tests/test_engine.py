"""Validate the source release and its pair checker offline, including on non-Mac hosts."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"


def load(name):
    spec = spec_from_file_location("release_" + name, ENGINE / (name + ".py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def data(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.driver = load("driver")
        cls.pairs = load("verify_pairs")
        entries = map(json.loads, (ROOT / "comparison/m4.jsonl").read_bytes().splitlines())
        cls.rows = [row for row in entries if row["mode"] in ("mlx", "tasor")]
        cls.pilot = [row for row in cls.rows if row["rep"] == 0 and row["id"] in ("flute", "ru_09")]

    def test_model_assets_and_runtime_match_comparison(self):
        lock = data("engine/fast/models.lock.json")
        platform = data("comparison/platform.json")
        for key, profile in (("target", "target"), ("draft", "draft"), ("llama", "gguf")):
            asset = platform[profile]
            self.assertEqual(lock[key]["repository"], asset["repo"])
            self.assertEqual(lock[key]["revision"], asset["revision"])
            self.assertEqual(lock[key]["files"][asset["file"]]["sha256"], asset["sha256"])
        self.assertEqual(lock["target"]["files"]["tokenizer.json"]["sha256"], platform["tokenizer"]["sha256"])
        self.assertIn("rev=" + platform["mlx_lm"], (ENGINE / "install.sh").read_text())
        pins = (ENGINE / "fast/requirements.lock").read_text().splitlines()
        for name, version in platform["libraries"].items():
            self.assertIn(name + "==" + version, pins)
        self.assertTrue(all(re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9.]+", p) for p in pins))
        spec = data("engine/data/layers/selected.json")
        self.assertEqual(dict(spec, slot_rule="bind"), platform["tasor"])
        self.assertEqual(set(map(int, spec["layers"])), set(range(8, 81, 8)))

    def test_native_inputs(self):
        build = (ENGINE / "fast/scripts/build_metal.sh").read_text()
        for source in re.findall(r"\S+\.(?:cpp|mm)\b", build):
            self.assertTrue((ENGINE / "fast" / source).is_file(), source)
        for name in ("lfm4", "prepare", "meta_neon", "telemetry", "conditional"):
            self.assertIn(f"bin/{name}.dylib", build)
        self.assertTrue((ENGINE / "fast/src/MLX-LICENSE.txt").is_file())
        self.assertTrue((ENGINE / "long/attention_long.metal").is_file())

    def test_fit_chain(self):
        recipe = data("engine/calibration.json")
        self.assertEqual([s[0] for s in recipe], ["collect.py", "train.py", "train.py", "train.py"])
        for cmd in recipe:
            self.assertTrue((ENGINE / "fast/bench/distill" / cmd[0]).is_file())
        for ix in (2, 3):
            previous, current = recipe[ix - 1], recipe[ix]
            self.assertEqual(previous[previous.index("--save") + 1], current[current.index("--init-from") + 1])
        self.assertEqual(recipe[-1][recipe[-1].index("--save") + 1], "{output}/teach128.npz")

    def test_paired_sequences(self):
        self.assertEqual(self.pairs.check(self.rows), (56, 7740))
        self.assertEqual(self.pairs.check(self.pilot, smoke=True), (2, 281))

    def test_pair_checker_rejects_bad_evidence(self):
        first = next(row for row in self.pilot if row["mode"] == "tasor")
        for replacement in ([], [first, first], [dict(first, conservative=True)],
                            [dict(first, ids=[0] + first["ids"][1:])], [dict(first, input_hash="")]):
            with self.assertRaises(ValueError):
                self.pairs.check([r for r in self.pilot if r is not first] + replacement, smoke=True)

    def test_schema_validation(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "tools.json"
            tools = data("comparison/prompts.json")["slots_new_ru_00"]["tools"]
            path.write_text(json.dumps(tools))
            self.assertEqual(self.driver.get_tools(path), tools)
            tools[0]["function"]["parameters"]["required"].append("undeclared")
            path.write_text(json.dumps(tools))
            with self.assertRaises(ValueError):
                self.driver.get_tools(path)


if __name__ == "__main__":
    unittest.main()
