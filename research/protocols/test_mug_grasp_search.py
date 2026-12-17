"""Search policy checks with synthetic preview answers only. No scene steps."""
import unittest
from unittest.mock import patch

from research.protocols import mug_grasp_search as policy


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.styles = dict(body=dict(xy_offset_m=[0, .015]), handle=dict(xy_offset_m=[0, -.006]))
        self.est = dict(heading_deg=81, center_xy_m=[.35, .02],
                        tray=dict(landing_x_m=[.34], center_xy_m=[.34, -.12]))

    def test_offset_does_not_mutate_default_or_tray(self):
        fixture = policy.candidate(self.styles, self.est, "handle", -6)
        self.assertEqual(fixture["handle"]["xy_offset_m"], [-.006, -.006])
        self.assertEqual(fixture["body"], self.styles["body"])
        self.assertEqual(self.styles["handle"]["xy_offset_m"], [0, -.006])
        self.assertEqual(fixture["destination_xy_m"], [.34, -.12])

    def test_lateral_candidate_keeps_x_and_uses_relative_y(self):
        fixture = policy.candidate(self.styles, self.est, "body", -4, axis=1)
        self.assertEqual(fixture["body"]["xy_offset_m"], [0, .011])
        self.assertEqual(self.styles["body"]["xy_offset_m"], [0, .015])

    def test_first_pass_or_exhaustion(self):
        for answers, expected in [([False, False, True], ("handle", 6)), ([False]*4, None)]:
            attempts = []
            with patch.object(policy, "simulate", return_value=(
                    dict(grasp_site_world_m=[0, 0, 0]), dict(reason="mock", phase_checkpoints=[]), {})), \
                    patch.object(policy, "accepted", side_effect=answers):
                choice = policy.search({}, self.styles, self.est, [-6, 6], attempts)
            self.assertEqual(choice and choice[:2], expected)
            self.assertEqual([a["passed"] for a in attempts], answers)
            self.assertEqual([(a["part"], a["dx_mm"]) for a in attempts],
                             [("handle", -6), ("body", -6), ("handle", 6), ("body", 6)][:len(answers)])
