from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
AVAILABLE = importlib.util.find_spec("mujoco") is not None and importlib.util.find_spec("numpy") is not None
if AVAILABLE:
    import mujoco
    import numpy as np
    from first_robots.grasping import robot_limits
    from first_robots.reachability import analyze_horizontal_side_pose
    from first_robots.simulation import load_model


@unittest.skipUnless(AVAILABLE, "Install requirements-simulation.txt to verify geometric reachability")
class ReachabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.task = json.loads((ROOT / "config/sim_pick_place.json").read_text(encoding="utf-8"))
        self.model = load_model(ROOT / self.task["model"])
        self.settings = self.task["side_pose_ik"]

    def target_from_fk(self, qpos: list[float]) -> list[float]:
        data = mujoco.MjData(self.model)
        data.qpos[:] = qpos
        mujoco.mj_forward(self.model, data)
        site = self.model.site("gripperframe").id
        self.assertLess(abs(data.site_xmat[site].reshape(3, 3)[2, 0]), 1e-12)
        return data.site_xpos[site].tolist()

    def verify_witnesses(self, target: list[float], report: dict) -> None:
        self.assertEqual(report["status"], "endpoint_reachable", report["reason"])
        self.assertTrue(report["candidates"])
        limits = robot_limits(self.model)
        data = mujoco.MjData(self.model)
        site = self.model.site("gripperframe").id
        for candidate in report["candidates"]:
            qpos = np.asarray(candidate["qpos_rad"])
            self.assertTrue(np.all(qpos >= limits[:, 0]) and np.all(qpos <= limits[:, 1]))
            self.assertEqual(candidate["excluded_joints"], [])
            data.qpos[:] = qpos
            mujoco.mj_forward(self.model, data)
            approach = data.site_xmat[site].reshape(3, 3)[:, 0]
            error = np.r_[data.site_xpos[site] - target, self.settings["orientation_weight_m"] * approach[2]]
            self.assertLessEqual(np.linalg.norm(error), self.settings["numerical_tolerance"])
            np.testing.assert_allclose(data.site_xpos[site], target, rtol=0, atol=1e-12)

    def test_independent_fk_targets_recover_forward_and_reverse_horizontal_witnesses(self) -> None:
        for pan in (-.4, 0, .4):
            for shoulder, elbow, wrist in ((.45, 1.1, -1.55), (-.6, 1.2, -.6), (.4, -.7, .3), (1, 1, np.pi - 2), (-1, -1, 2 - np.pi)):
                with self.subTest(pan=pan, pitch=(shoulder, elbow, wrist)):
                    target = self.target_from_fk([pan, shoulder, elbow, wrist, self.settings["wrist_roll_rad"], 1])
                    report = analyze_horizontal_side_pose(self.model, target, self.settings, 1)
                    self.verify_witnesses(target, report)

    def test_model_lengths_and_world_translation_are_inputs_not_hardcoded_nominal_coordinates(self) -> None:
        self.model.body_pos[self.model.body("base").id] += [.2, -.1, .04]
        self.model.body_pos[self.model.body("lower_arm").id] *= 1.05
        target = self.target_from_fk([-.2, .45, 1.1, -1.55, self.settings["wrist_roll_rad"], 1])
        report = analyze_horizontal_side_pose(self.model, target, self.settings, 1)
        self.verify_witnesses(target, report)
        self.assertNotEqual(report["geometry"]["pan_pivot_world_m"], [.0388353, 0, .0624])

    def test_nominal_and_far_targets_and_limit_exclusions_are_behavioral(self) -> None:
        nominal = analyze_horizontal_side_pose(self.model, self.task["grasp_site_world_m"], self.settings, 1)
        self.verify_witnesses(self.task["grasp_site_world_m"], nominal)
        far = analyze_horizontal_side_pose(self.model, [10, 0, 10], self.settings, 1)
        self.assertEqual(far["status"], "endpoint_unreachable")
        self.assertTrue(far["geometry_supported"])
        self.assertEqual(far["candidates"], [])
        self.assertTrue(all(branch["outcome"] == "outside_two_link_annulus" for branch in far["branches"]))
        self.model.actuator_ctrlrange[self.model.actuator("wrist_flex").id] = [-1, 1]
        limited = analyze_horizontal_side_pose(self.model, self.task["grasp_site_world_m"], self.settings, 1)
        self.assertEqual(limited["status"], "endpoint_unreachable")
        self.assertTrue(any(item["joint"] == "wrist_flex" and item["deficit_rad"] > 0 for branch in limited["branches"] for item in branch.get("excluded_joints", [])))

    def test_unsupported_axes_references_and_limits_do_not_become_unreachable_claims(self) -> None:
        for change in ("axis", "reference", "wide_limit"):
            with self.subTest(change=change):
                model = load_model(ROOT / self.task["model"])
                if change == "axis":
                    model.jnt_axis[model.joint("elbow_flex").id] = [1, 0, 0]
                elif change == "reference":
                    model.qpos0[0] = .1
                else:
                    model.jnt_range[0] = [-4, 4]
                    model.actuator_ctrlrange[0] = [-4, 4]
                report = analyze_horizontal_side_pose(model, self.task["grasp_site_world_m"], self.settings, 1)
                self.assertEqual(report["status"], "unresolved")
                self.assertFalse(report["geometry_supported"])
        invalid = mujoco.MjModel.from_xml_string("<mujoco/>")
        self.assertEqual(analyze_horizontal_side_pose(invalid, [.3, 0, .07], self.settings, 1)["status"], "unresolved")

    def test_bad_input_rejects_and_radial_boundary_is_unresolved(self) -> None:
        for target, jaw in (([np.nan, 0, .07], 1), ([.3, 0], 1), ([.3, 0, .07], 99)):
            with self.assertRaises(ValueError):
                analyze_horizontal_side_pose(self.model, target, self.settings, jaw)
        invalid_settings = dict(self.settings, numerical_tolerance=0)
        with self.assertRaises(ValueError):
            analyze_horizontal_side_pose(self.model, [.3, 0, .07], invalid_settings, 1)
        data = mujoco.MjData(self.model)
        data.qpos[4] = self.settings["wrist_roll_rad"]
        mujoco.mj_forward(self.model, data)
        pivot = data.xanchor[self.model.joint("shoulder_pan").id]
        site = data.site_xpos[self.model.site("gripperframe").id]
        target = [pivot[0], abs(site[1] - pivot[1]), .07]
        report = analyze_horizontal_side_pose(self.model, target, self.settings, 1)
        self.assertEqual(report["status"], "unresolved")
        self.assertEqual(report["reason"], "radial_boundary_or_singular")

    def test_query_is_bounded_deterministic_and_never_steps_or_calls_iterative_ik(self) -> None:
        with patch("mujoco.mj_step") as step, patch("first_robots.grasping.solve_side_pose") as iterative:
            first = analyze_horizontal_side_pose(self.model, self.task["grasp_site_world_m"], self.settings, 1)
            second = analyze_horizontal_side_pose(self.model, self.task["grasp_site_world_m"], self.settings, 1)
            step.assert_not_called()
            iterative.assert_not_called()
        self.assertEqual(first, second)
        self.assertLessEqual(len(first["branches"]), 12)


if __name__ == "__main__":
    unittest.main()
