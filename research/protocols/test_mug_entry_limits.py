import unittest
from unittest.mock import patch

from research.protocols import mug_entry_limits as study


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.task = dict(grasp_site_world_m=[0.34, 0.0, 0.075], cylinder=dict(radius_m=0.035))
        self.settings = dict(tangent_radii=[1.75], axis_radii=[0, .125], dz_mm=[0])

    def solve(self, probe):
        with patch.object(study.plan, "witness", side_effect=probe):
            return study.choose_distance(None, self.task, 90, self.settings, 14)

    def test_keeps_original_when_legal(self):
        result = self.solve(lambda *x: [1])
        self.assertEqual(result["selected"]["radii"], 1.75)
        self.assertEqual(len(result["scans"]), 1)

    def test_adapts_to_geometry_without_moving_grasp(self):
        def probe(model, task, site):
            return [1] if site[0] >= .29 else None
        result = self.solve(probe)
        self.assertEqual(result["selected"]["radii"], 1.375)
        self.assertEqual([s["count"] for s in result["scans"]], [0, 0, 0, 2])
        self.assertEqual(self.settings["tangent_radii"], [1.75])
        self.assertEqual(self.task["grasp_site_world_m"], [.34, 0, .075])

    def test_partial_tie_prefers_longest_and_none_stays_closed(self):
        result = self.solve(lambda m, t, s: [1] if s[1] > .001 else None)
        self.assertEqual(result["selected"]["radii"], 1.75)
        self.assertEqual(result["selected"]["count"], 1)
        self.assertIsNone(self.solve(lambda *x: None)["selected"])
