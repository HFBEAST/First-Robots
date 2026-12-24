"""Shape fit for imperfect depth, and the session mode that uses it. No product default outside the console."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
AVAILABLE = importlib.util.find_spec("mujoco") and importlib.util.find_spec("numpy")
if AVAILABLE:
    import mujoco
    import numpy as np
    from first_robots import mug, mug_pose
    from first_robots.mug_session import MugSession, TrayScene
    from first_robots.mug_vision import capture_mug_depth, estimate_handle_heading

TRAY = (.355, -.12)


def imperfect(pairs, shift=.002):
    """1.5 mm depth noise, and the two cameras reported `shift` metres off in opposite directions."""
    rng, out = np.random.default_rng(3), []
    for sign, (before, after, cal) in zip((1, -1), pairs):
        noisy = [replace(f, depth_m=(f.depth_m + rng.normal(0, .0015, f.depth_m.shape)).astype(np.float32)) for f in (before, after)]
        out.append((*noisy, replace(cal, position_world_m=cal.position_world_m + [sign * shift, 0, 0])))
    return out


@unittest.skipUnless(AVAILABLE, "Requires simulation dependencies")
class MugPoseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
        cls.pairs = cls.look(cls)

    def look(self, yaw=30, **scene):
        return capture_mug_depth(dict(self.task, tray_xy_m=TRAY, tile=None, **scene), [.355, .01], yaw)

    def assertNear(self, seen, millimetres, degrees):
        self.assertLess(1000 * np.hypot(*np.subtract(seen["center_xy_m"], [.355, .01])), millimetres)
        self.assertLess(1000 * np.hypot(*np.subtract(seen["tray"]["center_xy_m"], TRAY)), millimetres)
        self.assertLess(abs((seen["heading_deg"] - 30 + 180) % 360 - 180), degrees)

    def test_shapes_are_the_simulated_mug_and_tray(self):
        model, data = mug.scene(self.task["model"], dict(self.task, tray_xy_m=TRAY), 0)
        names = [f"body_wall_{i}" for i in range(24)] + ["handle_grip", "handle_link_1", "handle_link_-1"]
        np.testing.assert_allclose([model.geom(n).pos for n in names], mug_pose.MUG_BOXES[:, :3], atol=1e-9)
        np.testing.assert_allclose([model.geom(n).size for n in names], mug_pose.MUG_BOXES[:, 3:6], atol=1e-9)
        rows = [(*(model.geom(n).pos - [*TRAY, 0]), *model.geom(n).size) for n in ("tray_base", "tray_x-1", "tray_y-1", "tray_x1", "tray_y1")]
        np.testing.assert_allclose(rows, mug_pose.TRAY_BOXES[:, :6], atol=1e-9)

    def test_clean_depth_and_repeatable(self):
        seen = mug_pose.estimate_pose(self.pairs, with_tray=True)
        self.assertNear(seen, 1, .5)
        self.assertEqual(seen, mug_pose.estimate_pose(self.pairs, with_tray=True))  # Confirmation compares exactly.
        json.dumps(seen, allow_nan=False)

    def test_imperfect_depth_is_measured_where_outlines_fail(self):
        pairs = imperfect(self.pairs)
        with self.assertRaises(ValueError):
            estimate_handle_heading(pairs, with_tray=True)
        self.assertNear(mug_pose.estimate_pose(pairs, with_tray=True), 3, 1)

    def test_what_the_shapes_do_not_explain_is_refused(self):
        plain = mug.scene

        def block(path, task, yaw, *, scene_spec=None):
            g = scene_spec.worldbody.add_geom()
            g.name, g.type, g.pos, g.size = "block", mujoco.mjtGeom.mjGEOM_BOX, [.35, .15, .015], [.015] * 3
            return plain(path, task, yaw, scene_spec=scene_spec)

        with patch.object(mug, "scene", block):
            extra = self.look()
        with patch.object(mug, "WALL_RADIUS", .038):
            wider = self.look()
        before, after, cal = self.pairs[0]
        cases = [(extra, "以外的东西"), (wider, "杯型不符"), (imperfect(self.pairs, .02), "相机"),
                 (capture_mug_depth(dict(self.task, tray_xy_m=TRAY, tile=(.355, .004)), [.355, .01], 30), "托盘里有别的东西"),
                 (self.pairs[:1], "两个不同"), ([(before, replace(after, scene_version="old"), cal), self.pairs[1]], "版本"),
                 ([(before, before, cal), self.pairs[1]], "无法观测杯子")]
        for pairs, words in cases:
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                mug_pose.estimate_pose(pairs, with_tray=True)


@unittest.skipUnless(AVAILABLE, "Requires simulation dependencies")
class TolerantSessionTests(unittest.TestCase):
    OPTIONS = dict(tray=TrayScene(TRAY), continuous_heading=True, staged=True) if AVAILABLE else {}

    def test_opt_in_changes_only_that_session(self):
        plain, new = MugSession(None, 30, **self.OPTIONS), MugSession(None, 30, tolerant=True, **self.OPTIONS)
        self.assertEqual(plain.config["fixture"]["body"], dict(close_rad=.7, xy_offset_m=[0, .015], z_m=.075))
        self.assertEqual(new.config["fixture"]["body"], new.config["tolerant_grasp"]["body"])
        self.assertEqual(plain.observe()["method"], "mug-handle-heading-v1")
        self.assertEqual(new.observe()["method"], mug_pose.METHOD)
        for options in (dict(), dict(tray=TrayScene(TRAY)), dict(tray=TrayScene(TRAY, (.355, .004)), continuous_heading=True)):
            with self.assertRaises(ValueError):
                MugSession(None, 180, tolerant=True, **options)

    def test_lift_move_and_place(self):
        s = MugSession(None, 30, tolerant=True, **self.OPTIONS)
        for text, status in (("把杯子拿起来", "holding"), ("向上移 2 厘米", "holding"), ("放进托盘", "completed")):
            self.assertEqual(s.turn(text)["status"], "ready", text)
            self.assertEqual(s.confirm(s.plan)["status"], status, text)

    def test_survives_a_mug_four_millimetres_off_on_either_side(self):
        # The old grasp point stood at the edge: 3 of 12 on one side (20261224-camera-error-trust.md).
        for part, yaw in (("杯身", 30), ("杯把", 180)):
            for dy in (-.004, .004):
                with self.subTest(part=part, dy=dy):
                    s = MugSession(None, yaw, tolerant=True, **self.OPTIONS)
                    self.assertEqual((s.turn("把带把手的杯子放到托盘里")["status"], s.plan.part), ("ready", part))
                    x, y = s.config["fixture"]["source_xy_m"]
                    s.config["fixture"]["source_xy_m"] = [x, y + dy]
                    self.assertEqual(s.simulate(s.plan, execute=True)[1]["reason"], "pick_place_completed")


if __name__ == "__main__":
    unittest.main()
