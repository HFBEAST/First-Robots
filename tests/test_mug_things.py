"""Other things on the table: seen, planned around, named. Console session mode only."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
AVAILABLE = all(importlib.util.find_spec(pkg) for pkg in ("mujoco", "numpy", "PIL"))
if AVAILABLE:
    import numpy as np
    from first_robots import mug_things
    from first_robots.mug_demo import MAX_THINGS, Demo, solids
    from first_robots.mug_session import MugSession, TrayScene

ASK, LIFT = "把带把手的杯子放到托盘里", "把杯子拿起来"
BLOCK, BESIDE = dict(kind="box", x=265, y=0, h=100), dict(kind="can", x=300, y=160, h=60)
POSE = dict(cupX=355, cupY=0, yaw=45, trayX=355, trayY=-120, missing=False)


@unittest.skipUnless(AVAILABLE, "Requires simulation dependencies")
class MugThingsTests(unittest.TestCase):
    def session(self, rows=(), yaw=45, tray=(.355, -.12), **options):
        s = MugSession(None, yaw, tray=TrayScene(tray), continuous_heading=True, staged=True, tolerant=True, clutter=True, **options)
        s.things = solids(list(rows))
        return s

    def test_mode_is_opt_in_and_a_clear_table_looks_the_same(self):
        with self.assertRaises(ValueError):
            MugSession(None, 45, tray=TrayScene((.355, -.12)), continuous_heading=True, clutter=True)
        new = self.session().observe()
        old = MugSession(None, 45, tray=TrayScene((.355, -.12)), continuous_heading=True, staged=True, tolerant=True).observe()
        self.assertEqual(new.pop("things"), [])
        self.assertEqual(new.keys(), old.keys())
        self.assertLess(1000 * np.linalg.norm(np.subtract(new["center_xy_m"], old["center_xy_m"])), .3)
        self.assertLess(1000 * np.linalg.norm(np.subtract(new["tray"]["center_xy_m"], old["tray"]["center_xy_m"])), .3)
        self.assertLess(abs(new["yaw"] - old["yaw"]), .3)

    def test_plans_around_a_thing_that_is_not_in_the_way(self):
        s = self.session([BESIDE])
        reply = s.turn(ASK)
        self.assertEqual(reply["status"], "ready", reply["message"])
        self.assertIn("已避开桌上另外 1 件东西", reply["message"])
        seen = reply["observation"]["things"][0]
        self.assertLess(1000 * np.linalg.norm(np.subtract(seen["center_xy_m"], [.300, .160])), 8)
        self.assertAlmostEqual(seen["height_m"], .060, delta=.003)
        json.dumps(reply["observation"])
        self.assertTrue(s.confirm(s.plan)["completed"])

    def test_a_thing_put_down_after_the_plan_withdraws_it(self):
        s = self.session()
        self.assertEqual(s.turn(ASK)["status"], "ready")
        s.things = solids([BESIDE])
        reply = s.confirm(s.plan)
        self.assertEqual((reply["status"], reply["motion_started"]), ("changed", False))
        self.assertIn("桌上其他东西", reply["message"])

    def test_names_only_the_thing_in_the_way_and_the_advice_works(self):
        s = self.session([BESIDE, BLOCK])
        reply = s.turn(ASK)
        self.assertEqual(reply["status"], "blocked", reply["message"])
        self.assertRegex(reply["message"], r"请拿走杯子靠机械臂的一侧约 \d+ cm 处、高约 10 cm 的东西。然后说“重新观察”")
        self.assertEqual((len(s.advice["take"]), s.advice["turn"], s.plan), (1, 0., None))
        s.things = s.things[:1]
        self.assertEqual(s.turn("重新观察")["status"], "ready")
        self.assertIsNone(s.advice)
        self.assertTrue(s.confirm(s.plan)["completed"])

    def test_while_holding_the_preview_uses_what_was_seen(self):
        s = self.session([BESIDE])
        self.assertEqual(s.turn(LIFT)["status"], "ready")
        self.assertEqual(s.confirm(s.plan)["status"], "holding")
        model = s._as_seen().model
        names = [model.geom(k).name for k in range(model.ngeom)]
        self.assertEqual(sum(n.startswith("thing_") for n in names), len(s.pick.things))
        np.testing.assert_array_equal(s._as_seen().qpos, s.held.qpos)
        self.assertEqual(s.turn("放进托盘")["status"], "ready")
        self.assertTrue(s.confirm(s.plan)["completed"])

    def test_holding_says_when_a_thing_is_in_the_way(self):
        s = self.session([dict(kind="box", x=360, y=110, h=120)])
        self.assertEqual(s.turn(LIFT)["status"], "ready")
        self.assertEqual(s.confirm(s.plan)["status"], "holding")
        reply = s.turn("向左移 6 厘米")
        self.assertEqual(reply["status"], "blocked", reply["message"])
        self.assertIn("会碰到桌上的其他东西", reply["message"])
        self.assertEqual(s.turn("放回原位")["status"], "ready")

    def test_impossible_layouts_and_things_in_the_tray_are_refused_with_the_reason(self):
        for row, words in ((dict(kind="box", x=350, y=20, h=50), "第 1 件东西和杯子重叠"), (dict(kind="can", x=300, y=-190, h=50), "和托盘重叠"),
                           (dict(kind="box", x=385, y=65, h=100), "周围空出约 2 cm|第 1 件东西和杯子重叠")):
            with self.assertRaisesRegex(ValueError, words):
                self.session([row]).observe()
        with self.assertRaisesRegex(ValueError, "第 2 件东西和第 1 件东西重叠"):
            self.session([BESIDE, dict(BESIDE, kind="box")]).observe()

    def test_scene_editor_bounds(self):
        for bad in ([dict(BLOCK, x=900)], [dict(BLOCK, h=True)], [dict(BLOCK, kind="cat")], [BLOCK] * (MAX_THINGS + 1), "box", [3]):
            with self.assertRaises(ValueError):
                solids(bad)
        self.assertEqual(solids([BLOCK]), (("box", .265, 0., .05, .020, .025, .05, 0.),))

    def test_console_marks_the_named_thing(self):
        demo, events = Demo(), []
        scene = dict(POSE, things=[BESIDE, BLOCK])
        demo.handle(dict(action="reset", scene=scene), events.append)
        self.assertEqual(len(events[-1]["observation"]["things"]), 2)
        self.assertEqual(events[-1]["take"], [])
        demo.handle(dict(action="ask", token=demo.token, text=ASK, scene=scene), events.append)
        self.assertEqual((events[-1]["status"], events[-1]["take"]), ("blocked", [1]))
        self.assertIn("image", events[-2])
        demo.handle(dict(action="scene", token=demo.token, scene=dict(POSE, things=[BESIDE])), events.append)
        self.assertEqual(events[-1]["take"], [])
        demo.handle(dict(action="ask", token=demo.token, text="重新观察", scene=dict(POSE, things=[BESIDE])), events.append)
        self.assertTrue(events[-1]["ready"], events[-1]["message"])

    def test_astra_input_is_unchanged(self):
        calls = []

        def infer(text, context):
            calls.append(context)
            return dict(text="搬杯|托盘|未提|受阻", eos=True)

        s = MugSession(infer, 45, tray=TrayScene((.355, -.12)), continuous_heading=True, staged=True, tolerant=True, clutter=True, contextual=True)
        s.things = solids([BLOCK])
        reply = s.turn("把杯子放到托盘里")
        self.assertNotIn("things", calls[0]["observation"])
        self.assertEqual(reply["status"], "blocked", reply["message"])
        self.assertIn("请拿走", reply["message"])


if __name__ == "__main__":
    unittest.main()
