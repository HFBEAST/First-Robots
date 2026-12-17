"""048 gate wiring checks with stubbed rollouts. No simulator steps."""
import unittest
from unittest.mock import patch

import numpy as np

from research.protocols import mug_gated_regrid as regrid


class GateTests(unittest.TestCase):
    def test_any_perturbed_member_blocks_and_all_are_logged(self):
        answers = iter([None, dict(event="forbidden_actual_penetration", step=12, blocking_contacts=[["a", "b", -1e-5]]),
                        None, None])
        with patch.object(regrid, "rollout", lambda *a, **k: next(answers)), \
                patch.object(regrid, "perturbed", lambda model, f, m: (f, m)):
            gate = regrid.ensemble_gate([(.5, .5), (.5, 2.), (1.5, .5), (1.5, 2.)], "body", {})
            hit = gate(None, None, np.zeros(6), "lift")
        self.assertEqual((hit["friction"], hit["mass"], hit["step"]), (.5, 2., 12))
        self.assertEqual(len(gate.log[0]["members"]), 4)
        self.assertTrue(gate.log[0]["blocked"])

    def test_clear_members_pass(self):
        with patch.object(regrid, "rollout", lambda *a, **k: None), \
                patch.object(regrid, "perturbed", lambda model, f, m: (f, m)):
            gate = regrid.ensemble_gate([(.5, .5)], "handle", {})
            self.assertIsNone(gate(None, None, np.zeros(6), "close"))
        self.assertFalse(gate.log[0]["blocked"])


class OutcomeTests(unittest.TestCase):
    def test_endpoint_refusal_has_no_pose(self):
        """048 stopped here: a refusal before motion has no final pose or trace."""
        report = dict(reason="endpoint_preflight_unreachable:descend", completed=False, motion_started=False,
                      phase_checkpoints=[], side_pose_solutions={})
        task = dict(placement_region=dict(center_world_m=[.355, .12, .059]), grasp_site_world_m=[.35, 0, .075])
        row = regrid.outcome(task, report, {}, "handle")
        self.assertEqual((row["accepted"], row["landed"], row["error_mm"], row["blocking"]), (False, False, None, []))
        self.assertFalse(row["stepped_contact"])

    def test_timing_fields_are_ignored_in_comparison(self):
        a = dict(row=dict(gate_log=[dict(s=.1, blocked=False)], seconds=2., reason="x"))
        b = dict(row=dict(gate_log=[dict(s=.3, blocked=False)], seconds=5., reason="x"))
        self.assertEqual(regrid.untimed(a), regrid.untimed(b))
        self.assertNotEqual(regrid.untimed(a), regrid.untimed(dict(row=dict(gate_log=[], seconds=2., reason="x"))))


class StatisticsTests(unittest.TestCase):
    def test_gained_lost_and_execution_contacts(self):
        ex = lambda landed, reason="pick_place_completed": dict(landed=landed, reason=reason, part="body", offset_mm=[0, 2],
                                                                stepped_contact=reason.startswith("forbidden_actual"),
                                                                gate_log=[dict(s=.2)])
        conditions = {
            "yaw_0": dict(default=dict(body=dict(execution=ex(True))), default_landed=["body"]),
            "yaw_15": dict(default=dict(body=dict(execution=ex(False, "forbidden_actual_penetration:lower"))), default_landed=[]),
            "yaw_30": dict(default=dict(), default_landed=[], search=dict(y=dict(attempts=[], execution=ex(True)))),
            "yaw_45": dict(default=dict(), default_landed=[], search=dict(x=dict(attempts=[]))),
        }
        product = {0: "retained", 15: "retained", 30: "no_plan", 45: "no_plan"}
        stats = regrid.statistics(conditions, [0, 15, 30, 45], product)
        self.assertEqual((stats["gated_cells"], stats["gained"], stats["lost"]), ([0, 30], [30], [15]))
        self.assertEqual(stats["landed_by"]["yaw_30"], ["search_y:body[0, 2]"])
        self.assertEqual(stats["stepped_contacts"], ["forbidden_actual_penetration:lower"])
        self.assertEqual((stats["executions"], stats["execution_landed"]), (3, 2))
        self.assertAlmostEqual(stats["gate_seconds"]["median"], .2)


if __name__ == "__main__":
    unittest.main()
