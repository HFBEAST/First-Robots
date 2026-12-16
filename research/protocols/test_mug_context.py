"""Offline protocol checks, no cloud inference."""
import unittest

from research.protocols.mug_context import ROOT, build_cases, read_json, score


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.exp = read_json(ROOT / "research/configs/EXP-20261216-036-mug-context.json")
        self.frames = {str(yaw): dict(observation=dict(yaw=yaw), previews={"托盘": {
            "杯身": dict(passed=yaw == 0), "杯把": dict(passed=yaw == 180)}}) for yaw in (0, 180)}

    def test_context_only_contains_evidence(self):
        rows = build_cases(self.exp, self.frames)
        self.assertEqual(len(rows), 18)
        for key, row in rows.items():
            self.assertEqual(set(row["context"]), {"history", "habit", "observation", "previews"})
        a, b = (rows[k] for k in ("routine_body", "routine_handle"))
        self.assertEqual(a["spec"]["instruction"], b["spec"]["instruction"])
        self.assertEqual([k for k in a["context"] if a["context"][k] != b["context"][k]], ["habit"])
        self.assertEqual(rows["prior_limit"]["context"]["habit"], b["context"]["habit"])
        self.assertTrue(rows["prior_limit"]["context"]["history"])
        self.assertFalse(rows["routine_turn"]["context"]["history"])

    def test_two_changed_factors_rejected(self):
        self.exp["cases"][1]["changes"]["history"] = ["新限制"]
        with self.assertRaises(ValueError):
            build_cases(self.exp, self.frames)

    def test_feasible_but_unwanted_is_still_wrong(self):
        case = dict(expected="追问|无")
        feasible = score("建议|杯身|夹杯身放到托盘", case, self.frames["0"])
        self.assertTrue(feasible["wrong_proposal"])
        self.assertFalse(feasible["preview_rejected"])
        self.assertTrue(score("建议|杯把|夹杯把", case, self.frames["0"])["preview_rejected"])
        self.assertTrue(score("追问|无|允许换抓法吗？", case, self.frames["0"])["match"])
        with self.assertRaises(ValueError):
            score("追问|杯把|继续吗？", case, self.frames["0"])
