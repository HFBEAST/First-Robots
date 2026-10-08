from __future__ import annotations

import copy
import importlib.util
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
AVAILABLE = importlib.util.find_spec("mujoco") is not None and importlib.util.find_spec("numpy") is not None
if AVAILABLE:
    import mujoco
    import numpy as np
    from first_robots.depth import CameraCalibration, DepthFrame, MujocoDepthFrameSource, add_fixed_cameras, calibration_from_model
    from first_robots.grasping import build_cylinder_scene
    from first_robots.visual_grasping import configuration_from_estimated_center, simulate_depth_pick_place, simulate_instruction_pick_place


@unittest.skipUnless(AVAILABLE, "Install requirements-simulation.txt to verify depth-driven motion")
class VisualGraspingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.task = json.loads((ROOT / "config/sim_pick_place.json").read_text())
        self.binding = json.loads((ROOT / "config/sim_depth_grasp.json").read_text())
        self.model_path = ROOT / self.task["model"]

    def test_nonready_or_unsupported_language_never_dispatches_depth_motion(self) -> None:
        context = json.loads((ROOT / "config/sim_instruction_grounding.json").read_text(encoding="utf-8"))
        for text in ("不要把圆柱放到B区", "把圆柱放到", "把杯子放到B区", "把圆柱放到B区？"):
            with patch("first_robots.visual_grasping.simulate_depth_pick_place") as controller:
                report, trace = simulate_instruction_pick_place(text, context, self.model_path, self.task, [], self.binding)
                controller.assert_not_called()
                self.assertFalse(report["controller_invoked"])
                self.assertFalse(report["completed"])
                self.assertEqual(trace, {})
        alternate = copy.deepcopy(context)
        alternate["objects"][0]["object_id"] = "other_registered_object"
        with patch("first_robots.visual_grasping.simulate_depth_pick_place") as controller:
            report, _ = simulate_instruction_pick_place("把圆柱放到B区", alternate, self.model_path, self.task, [], self.binding)
            self.assertEqual(report["reason"], "unsupported_skill_binding")
            controller.assert_not_called()

    def test_ready_language_cannot_bypass_missing_depth_or_stale_scene(self) -> None:
        context = json.loads((ROOT / "config/sim_instruction_grounding.json").read_text(encoding="utf-8"))
        with patch("first_robots.visual_grasping.simulate_pick_place") as controller:
            with self.assertRaises(ValueError):
                simulate_instruction_pick_place("把圆柱放到B区", context, self.model_path, self.task, [], self.binding)
            controller.assert_not_called()
        context["scene_version"] = "stale"
        with patch("first_robots.visual_grasping.simulate_depth_pick_place") as controller:
            with self.assertRaises(ValueError):
                simulate_instruction_pick_place("把圆柱放到B区", context, self.model_path, self.task, [], self.binding)
            controller.assert_not_called()

    def test_measured_center_changes_only_source_targets_not_scene_truth_or_destination(self) -> None:
        original = copy.deepcopy(self.task)
        first = configuration_from_estimated_center(self.task, [.30, 0, .055], self.binding["source_site_offsets_m"])
        moved = configuration_from_estimated_center(self.task, [.32, -.01, .065], self.binding["source_site_offsets_m"])
        for name in self.task:
            if name in self.binding["source_site_offsets_m"]:
                np.testing.assert_allclose(first[name], self.task[name], rtol=0, atol=1e-16)
                np.testing.assert_allclose(np.asarray(moved[name]) - first[name], [.02, -.01, .01], rtol=0, atol=1e-16)
            else:
                self.assertEqual(first[name], self.task[name])
                self.assertEqual(moved[name], self.task[name])
        self.assertEqual(self.task, original)
        # A false object-initialization coordinate cannot correct or alter an estimated target.
        alternative = copy.deepcopy(self.task)
        alternative["cylinder"]["initial_center_world_m"] = [9, 8, 7]
        bound = configuration_from_estimated_center(alternative, [.32, -.01, .065], self.binding["source_site_offsets_m"])
        for name in self.binding["source_site_offsets_m"]:
            self.assertEqual(bound[name], moved[name])

    def test_bad_observations_cannot_call_the_motion_controller(self) -> None:
        pairs = []
        for name in self.binding["required_depth_cameras"]:
            calibration = CameraCalibration(name, self.binding["scene_version"], 3, 3, 2, 2, 1, 1, np.zeros(3), np.eye(3))
            frame = DepthFrame(name, self.binding["scene_version"], "synthetic", np.ones((3, 3), dtype=np.float32))
            pairs.append((frame, frame, calibration))
        r, c, k = pairs[0]
        bad_version = [(r, replace(c, scene_version="stale"), k), pairs[1]]
        invalid_sample = [(r, replace(c, depth_m=np.full((3, 3), np.nan, dtype=np.float32)), k), pairs[1]]
        for observations in ([], pairs[:1], [pairs[0]] * 2, pairs, bad_version, invalid_sample):
            with patch("first_robots.visual_grasping.simulate_pick_place") as controller:
                with self.assertRaises(ValueError):
                    simulate_depth_pick_place(self.model_path, self.task, observations, self.binding)
                controller.assert_not_called()
        for center, offsets in (([np.nan, 0, 0], self.binding["source_site_offsets_m"]), ([0, 0, 0], {})):
            with self.assertRaises(ValueError):
                configuration_from_estimated_center(self.task, center, offsets)

    def test_rendered_depth_drives_actual_contact_lift_transfer_and_release(self) -> None:
        observation = json.loads((ROOT / "config/sim_depth_observation.json").read_text())
        spec = mujoco.MjSpec.from_file(str(self.model_path))
        add_fixed_cameras(spec, observation)
        empty_model = spec.compile()
        empty_data = mujoco.MjData(empty_model)
        model, data = build_cylinder_scene(self.model_path, self.task, scene_spec=spec)
        for _ in range(int(np.ceil(self.task["fixture_settle_s"] / model.opt.timestep))):
            mujoco.mj_step(model, data)
        empty_data.qpos[:] = data.qpos[:empty_model.nq]
        mujoco.mj_forward(empty_model, empty_data)
        mujoco.mj_forward(model, data)
        empty_source = MujocoDepthFrameSource(empty_model, empty_data, observation)
        current_source = MujocoDepthFrameSource(model, data, observation)
        pairs = [(empty_source.capture(name), current_source.capture(name), calibration_from_model(model, data, name, observation)) for name in observation["cameras"]]
        report, trace = simulate_depth_pick_place(self.model_path, self.task, pairs, self.binding)
        self.assertTrue(report["completed"], report["reason"])
        self.assertEqual(report["target_binding"]["position_input"], "frozen_dual_depth_estimate")
        center = np.asarray(report["perception"]["fit"]["center_world_m"])
        for name, offset in self.binding["source_site_offsets_m"].items():
            np.testing.assert_array_equal(report["target_binding"]["source_sites_world_m"][name], center + offset)
        snapshot_index = int(np.ceil(self.task["fixture_settle_s"] / model.opt.timestep))
        np.testing.assert_array_equal(trace["qpos"][snapshot_index], data.qpos)
        np.testing.assert_array_equal(trace["qvel"][snapshot_index], data.qvel)
        self.assertGreater(np.max(trace["cylinder_center_m"][:, 2]), .14)
        self.assertTrue(report["region_b_contains_cylinder"])
        self.assertTrue(report["released_on_support"])
        for item in report["phase_checkpoints"]:
            if item["phase"] in ("lift", "transfer"):
                self.assertGreater(item["cylinder_bottom_z_m"], 0)
                self.assertEqual(item["contacts"]["floor_support_force_n"], 0)
                self.assertGreater(item["contacts"]["fixed_jaw_force_n"], 0)
                self.assertGreater(item["contacts"]["moving_jaw_force_n"], 0)


if __name__ == "__main__":
    unittest.main()
