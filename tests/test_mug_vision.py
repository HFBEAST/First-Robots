import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from dataclasses import replace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
AVAILABLE = importlib.util.find_spec("mujoco") and importlib.util.find_spec("numpy")
if AVAILABLE:
    import numpy as np
    from first_robots.mug_session import MugSession
    from first_robots.mug_vision import capture_mug_depth, estimate_handle_heading, estimate_mug


@unittest.skipUnless(AVAILABLE, "Requires simulation dependencies")
class MugVisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = json.loads(Path("config/sim_pick_place.json").read_text())
        cls.pairs = capture_mug_depth(cls.task, [.355, 0], 180)

    def test_estimation_reads_both_depth_streams(self):
        first = estimate_mug(self.pairs)
        self.assertEqual(first["yaw"], 180)
        self.assertEqual(first, estimate_mug(self.pairs[::-1]))
        moved = estimate_mug(capture_mug_depth(self.task, [.355, .020], 180))
        self.assertGreater(moved["center_xy_m"][1], first["center_xy_m"][1])
        turned = estimate_mug(capture_mug_depth(self.task, [.355, 0], 0))
        self.assertEqual(turned["yaw"], 0)

    def test_incomplete_or_unregistered_observations_do_not_guess(self):
        a, b = self.pairs
        before, current, calibration = a
        corrupted = current.depth_m.copy()
        corrupted[0, 0] = np.nan
        for pairs in ([a], [a, a], [(before, before, calibration), b],
                      [(before, replace(current, scene_version="old"), calibration), b],
                      [(before, replace(current, depth_m=corrupted), calibration), b],
                      capture_mug_depth(self.task, [.355, 0], 45)):
            with self.assertRaises(ValueError):
                estimate_mug(pairs)

    def test_optional_heading_is_continuous_and_default_vote_is_unchanged(self):
        oblique = capture_mug_depth(self.task, [.355, 0], 45)
        with self.assertRaises(ValueError):
            estimate_mug(oblique)
        result = estimate_handle_heading(oblique)
        self.assertLess(abs(result["heading_deg"] - 45), 2)
        self.assertEqual(result["method"], "mug-handle-heading-v1")
        back = estimate_handle_heading(self.pairs)
        self.assertLess(abs((back["heading_deg"] - 180 + 180) % 360 - 180), 2)
        self.assertEqual(back["center_xy_m"], estimate_mug(self.pairs)["center_xy_m"])

    def test_heading_rejects_missing_or_mismatched_views(self):
        a, b = self.pairs
        before, current, calibration = a
        for pairs in ([a], [a, a], [(before, before, calibration), b],
                      [(before, replace(current, scene_version="old"), calibration), b]):
            with self.assertRaises(ValueError):
                estimate_handle_heading(pairs)

    def test_plan_uses_pixels_even_when_world_parameters_disagree(self):
        s = MugSession(lambda _: dict(text="搬杯|甲|未提", eos=True), 0, vision=True)
        s.config["fixture"]["source_xy_m"] = [.33, .02]
        with patch("first_robots.mug_session.capture_mug_depth", return_value=self.pairs):
            result = s.turn("把杯子放到甲区")
        self.assertEqual((result["part"], s.plan.yaw), ("杯把", 180))
        self.assertEqual(s.plan.center_xy_m, tuple(estimate_mug(self.pairs)["center_xy_m"]))
        self.assertNotEqual(list(s.plan.center_xy_m), s.config["fixture"]["source_xy_m"])
        self.assertEqual(s.turn("确认执行")["status"], "changed")
        self.assertFalse(s.trace)
        self.assertIsNone(s.plan)

    def test_failed_reobservation_revokes_old_plan_without_fallback(self):
        s = MugSession(lambda _: dict(text="搬杯|甲|未提", eos=True), vision=True)
        with patch("first_robots.mug_session.capture_mug_depth", side_effect=[self.pairs, self.pairs[:1]]):
            self.assertEqual(s.turn("移杯子到甲区")["status"], "ready")
            self.assertEqual(s.turn("确认执行")["status"], "unobserved")
        self.assertEqual(s.turn("确认执行")["status"], "no_plan")
        self.assertFalse(s.trace)

    def test_real_task_keeps_physical_pose_but_uses_observed_site(self):
        s = MugSession(lambda _: dict(text="搬杯|甲|杯把", eos=True), 180, vision=True)
        r = s.turn("移杯子到甲区，只能碰杯把")
        x, y = r["observation"]["center_xy_m"]
        self.assertTrue(s.turn("确认执行")["completed"])
        np.testing.assert_allclose(s.executed_task["grasp_site_world_m"][:2], [x - .067, y - .006])
        np.testing.assert_array_equal(s.trace["cylinder_center_m"][0][:2], [.355, 0])
        self.assertNotEqual(x, .355)
