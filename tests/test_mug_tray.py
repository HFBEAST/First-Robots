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

    def test_continuous_heading_requires_opt_in_and_tray(self):
        with self.assertRaises(ValueError):
            MugSession(None, 30, tray=TrayScene(self.xy))
        with self.assertRaises(ValueError):
            MugSession(None, 30, continuous_heading=True)
        for yaw in (-1, 360, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                MugSession(None, yaw, tray=TrayScene(self.xy), continuous_heading=True)

    def test_observed_heading_controls_plan_and_rotation_revokes_it(self):
        xy = (.355, -.12)
        observed = capture_mug_depth(dict(self.task, tray_xy_m=xy), [.355, 0], 30)
        s = MugSession(None, 180, tray=TrayScene(xy), continuous_heading=True)
        with patch("first_robots.mug_session.capture_mug_depth", return_value=observed):
            ready = s.turn(REQUEST)
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(s.plan.part, "杯身")
        self.assertEqual(s.plan.yaw, ready["observation"]["yaw"])
        self.assertAlmostEqual(s.plan.yaw, 30, delta=1)
        self.assertNotEqual(s.plan.yaw, round(s.plan.yaw))
        self.assertEqual(s.confirm(s.plan)["status"], "changed")
        self.assertFalse(s.plan or s.trace or s.closed)

    def test_continuous_heading_rejects_one_view_and_wrong_proposal(self):
        def propose(text, context):
            self.assertFalse(context["previews"]["托盘"]["杯把"]["passed"])
            self.assertTrue(context["previews"]["托盘"]["杯身"]["passed"])
            return dict(text="搬杯|托盘|未提|杯把", eos=True)

        s = MugSession(propose, 30, contextual=True, tray=TrayScene((.355, -.12)), continuous_heading=True)
        self.assertEqual(s.turn(REQUEST)["status"], "clarify")
        self.assertEqual(s.turn("确认执行")["status"], "no_plan")
        with patch("first_robots.mug_session.capture_mug_depth", return_value=self.pairs[:1]):
            self.assertEqual(s.turn(REQUEST)["status"], "unobserved")
        self.assertFalse(s.trace or s.plan)
        self.assertFalse(s.trace)

    def test_refusal_names_a_checked_turn_that_works_when_followed(self):
        for restriction, words, yaw, part in (("不限", ("顺时针转约 60°", "到 45° 附近", "可以夹杯身"), 48, "杯身"),
                                              ("杯把", ("逆时针转约 75°", "到 180° 附近", "可以夹杯把"), 177, "杯把")):
            with self.subTest(restriction=restriction):
                s = MugSession(None, 105, tray=TrayScene((.355, -.12)), continuous_heading=True, staged=True)
                s.restriction = restriction
                r = s.turn(REQUEST)
                self.assertEqual(r["status"], "blocked")
                for word in words:
                    self.assertIn(word, r["message"])
                self.assertFalse(s.plan or s.trace or r["motion_started"])
                self.assertEqual([p["passed"] for p in r["previews"]], [False] * len(r["previews"]))
                self.assertEqual(s.confirm(s.plan)["status"], "stale_confirmation")
                self.assertEqual(s.turn("重新观察")["status"], "blocked")  # Nothing moved, so nothing is allowed.
                s.yaw = yaw  # A person follows the advice 3 degrees off.
                self.assertEqual((s.turn("重新观察")["status"], s.plan.part), ("ready", part))

    def test_model_session_gets_the_same_checked_turn(self):
        blocked = lambda text, context: dict(text="搬杯|托盘|未提|受阻", eos=True)
        s = MugSession(blocked, 105, contextual=True, tray=TrayScene((.355, -.12)), continuous_heading=True, staged=True)
        r = s.turn("请把桌上的杯子放进托盘里。")
        self.assertEqual(r["status"], "blocked")
        self.assertIn("顺时针转约 60°", r["message"])
        self.assertFalse(s.plan or s.trace)

    def test_no_angle_is_named_when_no_usual_heading_passes(self):
        s = MugSession(None, 105, tray=TrayScene((.355, -.12)), continuous_heading=True)
        failed = (None, dict(passed=False, reason="forbidden_sampled_penetration:descend"))
        with patch.object(s, "_candidate", return_value=failed):
            r = s.turn(REQUEST)
        self.assertEqual(r["status"], "blocked")
        self.assertIn("请调整抓法或杯子朝向", r["message"])
        self.assertNotIn("°", r["message"])

    def test_changed_feedback_names_only_differing_estimates(self):
        for angle, tray in ((True, False), (False, True), (True, True)):
            with self.subTest(angle=angle, tray=tray):
                s = MugSession(None, 30, tray=TrayScene((.355, -.12)), continuous_heading=True)
                obs = s.turn(REQUEST)["observation"]
                changed = dict(obs, tray=dict(obs["tray"]))
                if angle:
                    changed["yaw"] += 150
                if tray:
                    x, y = obs["tray"]["center_xy_m"]
                    changed["tray"]["center_xy_m"] = [x + .00000729, y]
                with patch.object(s, "observe", return_value=changed):
                    result = s.confirm(s.plan)
                self.assertEqual(result["status"], "changed")
                self.assertFalse(result["motion_started"] or s.plan or s.trace or s.closed)
                msg = result["message"]
                self.assertEqual("杯把朝向" in msg, angle)
                self.assertEqual("托盘位置" in msg, tray)
                self.assertNotIn("杯子位置", msg)
                self.assertNotIn("已改变", msg)
                for word in ("估计", "撤回", "未启动", "重新"):
                    self.assertIn(word, msg)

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
        first = row["landing_trials"][0]
        self.assertEqual(first["reason"], "tile_clearance_below_minimum")  # 026: no contact, gap < 10 mm.
        self.assertLess(first["tile_gap_m"], .010)
        self.assertTrue(row["landing_trials"][-1]["passed"])
        self.assertGreater(s.plan.landing_x_m, s.plan.tray_xy_m[0])
        s.tray.tile = (.305, .008)
        changed = s.turn("确认执行")
        self.assertEqual(changed["status"], "changed")
        self.assertEqual(changed["observation"]["tray"]["center_xy_m"], row["observation"]["tray"]["center_xy_m"])
        self.assertFalse(s.trace)
        self.assertEqual(s.turn("确认执行")["status"], "no_plan")

    def test_fixed_offset_option_still_contacts_tile_at_midpoint(self):
        s = MugSession(None, tray=TrayScene(self.xy, (.305, .004)), heading_compensation=False, tile_clearance_m=None)
        row = s.turn(REQUEST)
        self.assertIn("tray_tile", str(row["landing_trials"][0]["contacts"]))
        self.assertTrue(row["landing_trials"][-1]["passed"])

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


@unittest.skipUnless(AVAILABLE, "Requires simulation dependencies")
class HeadingCompensationTests(unittest.TestCase):
    """Research options stay off by default. No physics is stepped here."""

    @classmethod
    def setUpClass(cls):
        import mujoco
        s = MugSession(None)
        cls.base, cls.fixture = dict(s.task, tray_xy_m=(.355, .12)), s.config["fixture"]
        cls.robot = mujoco.MjModel.from_xml_path(cls.base["model"])

    def configure(self, dest, **extra):
        fixture = dict(self.fixture, source_xy_m=[.355, 0], destination_xy_m=dest, **extra)
        return mug.configure(self.base, 180, "handle", fixture, model=self.robot)

    def test_defaults_cover_tray_tasks_only(self):
        self.assertFalse(MugSession(None).heading_compensation)
        self.assertTrue(MugSession(None, tray=TrayScene((.355, .12))).heading_compensation)
        self.assertFalse(MugSession(None, tray=TrayScene((.355, .12)), heading_compensation=False).heading_compensation)
        self.assertEqual(MugSession(None).tile_clearance_m, .010)

    def test_fixture_without_option_keeps_world_offset(self):
        task = self.configure([.355, .12])
        self.assertNotIn("heading_compensation", task)
        np.testing.assert_allclose(np.subtract(task["place_site_world_m"][:2], [.355, .12]),
                                   np.subtract(task["grasp_site_world_m"][:2], [.355, 0]))

    def test_compensation_rotates_offset_toward_the_turned_heading(self):
        plain = self.configure([.355, .12])
        task = self.configure([.355, .12], heading_compensation=True)
        info = task["heading_compensation"]
        self.assertTrue(info["applied"])
        self.assertLess(info["residual_m"], 1e-5)
        offset = np.subtract(plain["place_site_world_m"][:2], [.355, .12])
        moved = np.subtract(task["place_site_world_m"][:2], [.355, .12])
        self.assertAlmostEqual(np.linalg.norm(moved), np.linalg.norm(offset), places=9)
        turn = np.degrees(np.arctan2(moved[1], moved[0]) - np.arctan2(offset[1], offset[0]))
        self.assertAlmostEqual(turn, info["place_heading_deg"] - info["grasp_heading_deg"], places=6)
        self.assertGreater(turn, 15)  # Turning toward +Y rotates the held mug counter-clockwise.
        self.assertEqual(task["transfer_site_world_m"][:2], task["place_site_world_m"][:2])
        self.assertEqual(task["grasp_site_world_m"], plain["grasp_site_world_m"])

    def test_compensation_requires_robot_model(self):
        fixture = dict(self.fixture, source_xy_m=[.355, 0], destination_xy_m=[.355, .12], heading_compensation=True)
        with self.assertRaises(ValueError):
            mug.configure(self.base, 180, "handle", fixture)

    def test_tile_gap_uses_settled_preview_centre(self):
        from first_robots.mug_session import tile_gap
        report = {"final_cylinder_center_world_m": [.3827, .145, .059]}
        self.assertAlmostEqual(tile_gap(report, (.305, .004)), .3827 - .305 - tray.TILE_HALF - mug.BASE_RADIUS)
