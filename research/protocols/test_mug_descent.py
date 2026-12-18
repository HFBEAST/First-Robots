"""Test decision rules independently of scene physics."""
import math
import unittest
from unittest.mock import patch

from research.protocols import mug_descent as study


class DescentTests(unittest.TestCase):
    def setUp(self):
        self.base = {"side_pose_ik": {"wrist_roll_rad": -math.pi / 2}, "held_check": True}
        self.exp = {"roll_deg": [-75, -105]}
        self.row = {"default": {p: {"site_m": [1, 2, 3]} for p in study.PARTS}}

    def test_entry_is_body_only_and_requires_path_change(self):
        exp = {"entry_xz_mm": [[-80, 0], [-60, -10]]}
        variants = list(study.options(self.base, exp))
        self.assertEqual(variants, [(dict(self.base, entry_xz_mm=d), "body") for d in exp["entry_xz_mm"]])
        self.assertNotIn("entry_xz_mm", self.base)
        sites = {"grasp_site_world_m": [1, 2, 3], "pregrasp_site_world_m": [1, 2, 4]}
        self.row["default"]["body"]["sites"] = sites
        with patch.object(study, "trial", return_value=dict(site_m=[1, 2, 3], sites=sites, accepted=False)):
            with self.assertRaisesRegex(ValueError, "Unexpected approach"):
                study.search(self.base, exp, {}, {}, None, self.row)

    def test_path_and_endpoint_are_distinct(self):
        hit = [["body_wall_1", 46, -0.001]]
        self.assertEqual(study.classify([[], [], []]), "clear")
        self.assertEqual(study.classify([[], hit, []]), "path_only")
        self.assertEqual(study.classify([[], [], hit]), "endpoint_blocked")
        self.assertEqual(study.classify([[], hit, hit]), "endpoint_blocked")

    def test_opening_only(self):
        self.base["initial_qpos_rad"] = [0, 0, 0, 0, 0, 1.0]
        variants = list(study.options(self.base, {"opening_rad": [0.8, 0.4]}))
        self.assertEqual([p for _, p in variants], ["handle", "handle"])
        for (task, _), angle in zip(variants, [0.8, 0.4]):
            self.assertEqual(task, dict(self.base, initial_qpos_rad=[0, 0, 0, 0, 0, angle]))
        self.assertEqual(self.base["initial_qpos_rad"][5], 1.0)

    def test_roll_only(self):
        variants = list(study.options(self.base, self.exp))
        self.assertEqual([(round(math.degrees(t["side_pose_ik"]["wrist_roll_rad"])), p) for t, p in variants],
                         [(-75, "handle"), (-75, "body"), (-105, "handle"), (-105, "body")])
        self.assertEqual(self.base["side_pose_ik"]["wrist_roll_rad"], -math.pi / 2)
        self.assertTrue(all(t["held_check"] for t, _ in variants))

    @patch.object(study, "trial")
    def test_failed_execution_is_not_replaced(self, trial):
        trial.side_effect = [dict(accepted=False, site_m=[1, 2, 3]), dict(accepted=True, site_m=[1, 2, 3]),
                             dict(landed=False, site_m=[1, 2, 3])]
        status = study.search(self.base, self.exp, {}, {}, "true-scene", self.row)
        self.assertEqual(status, "execution_failed")
        self.assertEqual(len(self.row["attempts"]), 2)
        self.assertEqual(trial.call_args.args[-1], "true-scene")

    @patch.object(study, "trial")
    def test_no_execution_after_exhaustion(self, trial):
        trial.return_value = dict(accepted=False, site_m=[1, 2, 3])
        status = study.search(self.base, self.exp, {}, {}, "true-scene", self.row)
        self.assertEqual(status, "no_plan")
        self.assertEqual(trial.call_count, 4)
        self.assertNotIn("execution", self.row)
