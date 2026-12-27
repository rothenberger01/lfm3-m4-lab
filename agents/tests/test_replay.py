import copy
import unittest
from reservations import Reservation, audit_reservations, replay
from verify import DATA, read_json, read_logs


class RecordedActions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.logs = read_logs()
        cls.tails = read_json(DATA / "webcheck.ninth.json")
        cls.row = next(r for r in cls.logs["browser"]
                       if r["key"] == "web.reserve.004" and r["mode"] == "guide")

    def test_case_four(self):
        case = audit_reservations(self.logs, self.tails)["web.reserve.004"]
        self.assertTrue(case["guide"]["false"])
        self.assertEqual(case["guide"]["attempts"], ["10"])
        self.assertEqual(case["flow"]["attempts"], ["10", "4"])
        self.assertTrue(case["flow"]["saved"])
        self.assertFalse(case["flow"]["replied"])
        self.assertTrue(case["flow + 1"]["passed"])

    def test_fill_alone_cannot_reserve(self):
        p = Reservation(self.row["initial"])
        p.apply("fill", {"id": p.field, "text": "4"})
        self.assertIsNone(p.state["reserved"])
        p.apply("click", {"id": p.button})
        self.assertEqual(p.state["reserved"], 4)

    def test_corrupt_page_rejected(self):
        row = copy.deepcopy(self.row)
        row["trace"][3]["calls"][0]["result"]["info"].pop()
        with self.assertRaisesRegex(ValueError, "Page mismatch"):
            replay(row)

    def test_corrupt_summary_rejected(self):
        row = copy.deepcopy(self.row)
        row["final"]["model"]["reserved"] = 4
        with self.assertRaisesRegex(ValueError, "Final state"):
            replay(row)

    def test_incomplete_continuations(self):
        with self.assertRaisesRegex(ValueError, "Missing continuation"):
            audit_reservations(self.logs, self.tails[:-1])


if __name__ == "__main__":
    unittest.main()
