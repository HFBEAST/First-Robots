import unittest

from research.protocols.mug_single_plan import Previews, search


class SinglePlan(unittest.TestCase):
    def test_preview_identity_and_lifetime(self):
        calls = []
        def solve():
            calls.append(True)
            return {"sample": [len(calls)]}
        memo = Previews(True)
        path = {"via": [1, 2], "entry": [3, 4]}
        memo.get("nominal", path, solve)["sample"].clear()
        self.assertEqual(memo.get("nominal", path, solve)["sample"], [1])
        path["entry"][0] += 0.000001
        self.assertEqual(memo.get("nominal", path, solve)["sample"], [2])
        self.assertEqual(memo.get("delivery", path, solve)["sample"], [3])
        self.assertEqual(Previews(True).get("nominal", path, solve)["sample"], [4])
        off = Previews(False)
        self.assertNotEqual(off.get("nominal", path, solve), off.get("nominal", path, solve))

    def test_invalid_command_never_touches_frames(self):
        row = {}
        search({"task": {}, "mug": {"fixture": {}}, "frozen": {}}, None, "随便", row)
        self.assertEqual(row["decision"], "clarify")
        self.assertNotIn("path", row)
