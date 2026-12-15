import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
AVAILABLE = importlib.util.find_spec("mujoco") and importlib.util.find_spec("numpy")
if AVAILABLE:
    import numpy as np
    from first_robots.mug_session import MugSession, TrayScene
    from first_robots.mug_vision import capture_mug_depth, estimate_mug
    from first_robots import mug, tray

REQUEST = "把带把手的杯子放到托盘里"


@unittest.skipUnless(AVAILABLE, "Requires simulation dependencies")
class TrayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xy = (.355, .12)
        cls.task = dict(MugSession(None).task, tray_xy_m=cls.xy)
        cls.pairs = capture_mug_depth(cls.task, [.355, 0], 180)

    def test_simulated_coordinates_are_not_a_plan_or_fallback(self):
        s = MugSession(None, tray=TrayScene((.355, -.12)))
        s.config["zones"].clear()
        with patch("first_robots.mug_session.capture_mug_depth", return_value=self.pairs):
            observed = s.turn(REQUEST)
        self.assertEqual(tuple(observed["observation"]["tray"]["center_xy_m"]), s.plan.tray_xy_m)
        self.assertGreater(s.plan.tray_xy_m[1], 0)
        self.assertEqual(s.turn("确认执行")["status"], "changed")
        self.assertEqual(s.turn("确认执行")["status"], "no_plan")
        self.assertFalse(s.trace)

    def test_no_persistence_when_evidence_is_lost(self):
        s = MugSession(None, tray=TrayScene(self.xy))
        with patch("first_robots.mug_session.capture_mug_depth", side_effect=[self.pairs, self.pairs[:1]]):
            self.assertEqual(s.turn(REQUEST)["status"], "ready")
            self.assertEqual(s.turn("确认执行")["status"], "unobserved")
        self.assertIsNone(s.plan)
        self.assertFalse(s.trace)
        self.assertEqual(s.turn("取消")["status"], "cancelled")
        self.assertEqual(s.turn("重新观察")["status"], "clarify")

    def test_wall_and_support_are_independent_of_center_distance(self):
        model, data = mug.scene(self.task["model"], self.task, 180)
        self.assertTrue(np.any(tray.margin_xy(model, data) < 0))
        self.assertEqual(mug.contacts(model, data, "handle")["tray_support_force_n"], 0)
        s = MugSession(None, tray=TrayScene(self.xy))
        self.assertEqual(s.turn(REQUEST)["status"], "ready")
        r = s.turn("确认执行")
        self.assertTrue(r["completed"])
        self.assertGreater(min(r["report"]["tray"]["margin_xy_m"]), 0)
        self.assertGreater(s.trace["tray_support_force_n"][-1], 0)
        self.assertEqual(s.trace["floor_support_force_n"][-1], 0)
        self.assertEqual(s.trace["moving_jaw_force_n"][-1], 0)
        self.assertEqual(s.trace["fixed_jaw_force_n"][-1], 0)
        self.assertFalse(np.array_equal(s.executed_task["placement_region"]["center_world_m"][:2], self.xy))

    def test_wrong_object_or_ambiguous_request_never_calls_a_model(self):
        s = MugSession(None, tray=TrayScene(self.xy))
        for text in ["不要把杯子放到托盘里", "把盘子放到托盘里", "甲区还是托盘", "重新观察"]:
            self.assertEqual(s.turn(text)["status"], "clarify")
            self.assertIsNone(s.plan)
        with self.assertRaises(ValueError):
            MugSession(lambda _: None, tray=TrayScene(None))

    def test_center_occupied_requires_no_model_or_motion(self):
        def forbidden(*args):
            self.fail("No space must stop before proposing or previewing")

        s = MugSession(forbidden, contextual=True, tray=TrayScene(self.xy, (.355, .004)))
        s.simulate = forbidden
        row = s.turn(REQUEST)
        self.assertEqual(row["status"], "no_space")
        self.assertEqual(row["observation"]["tray"]["landing_x_m"], [])
        self.assertEqual(s.turn("确认执行")["status"], "no_plan")
        self.assertFalse(s.trace)

    def test_tile_changes_without_tray_movement_revoke_confirmation(self):
        s = MugSession(None, tray=TrayScene(self.xy, (.305, .004)))
        row = s.turn(REQUEST)
        self.assertEqual(row["status"], "ready")
        self.assertIn("tray_tile", str(row["landing_trials"][0]["contacts"]))
        self.assertTrue(row["landing_trials"][-1]["passed"])
        self.assertGreater(s.plan.landing_x_m, s.plan.tray_xy_m[0])
        s.tray.tile = (.305, .008)
        changed = s.turn("确认执行")
        self.assertEqual(changed["status"], "changed")
        self.assertEqual(changed["observation"]["tray"]["center_xy_m"], row["observation"]["tray"]["center_xy_m"])
        self.assertFalse(s.trace)
        self.assertEqual(s.turn("确认执行")["status"], "no_plan")

    def test_visible_space_does_not_guarantee_transfer(self):
        s = MugSession(None, tray=TrayScene(self.xy, (.305, .008)))
        r = s.turn(REQUEST)
        self.assertEqual(r["status"], "blocked")
        self.assertTrue(r["observation"]["tray"]["landing_x_m"])
        self.assertTrue(any("tray_tile" in str(t["contacts"]) for t in r["landing_trials"]))
        self.assertFalse(s.trace)
        self.assertIsNone(s.plan)

    def test_occupancy_and_bed_visibility_require_observations(self):
        occupied = capture_mug_depth(dict(self.task, tile=(.305, .004)), [.355, 0], 180)
        with self.assertRaisesRegex(ValueError, "未同时"):
            estimate_mug([occupied[0], self.pairs[1]], with_tray=True)
        with self.assertRaisesRegex(ValueError, "底面"):
            tray._landings([np.array([[.35, .12, .004]])], np.array(self.xy), None, .035)

    def test_conflicting_views_do_not_average_to_the_table_center(self):
        other = capture_mug_depth(dict(self.task, tray_xy_m=[.355, -.12]), [.355, 0], 180)
        with self.assertRaisesRegex(ValueError, "位置不一致"):
            estimate_mug([self.pairs[0], other[1]], with_tray=True)
