"""Staged lift-and-hold continuation in the console. Offline only, no network inference or hardware."""
import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
AVAILABLE = all(importlib.util.find_spec(pkg) for pkg in ("mujoco", "numpy", "PIL"))
if AVAILABLE:
    from first_robots import mug_hold
    from first_robots.mug_demo import Demo
    from first_robots.mug_session import STEP, MugSession, TrayScene

POSE = dict(cupX=355, cupY=0, yaw=30, trayX=355, trayY=-120, missing=False)


@unittest.skipUnless(AVAILABLE, "Requires simulation dependencies")
class HoldInstructionTests(unittest.TestCase):
    def parse(self, text, tray=True):
        return mug_hold.instruction(text, None, {}, "body", tray)

    def test_one_direction_and_one_distance_only(self):
        goal, delta = self.parse("向上移 2 厘米")
        self.assertEqual(goal, "移动")
        self.assertAlmostEqual(delta[2], .02)
        self.assertEqual(delta[:2], (0., 0.))
        goal, delta = self.parse("往前挪三厘米")
        self.assertEqual(goal, "移动")
        self.assertAlmostEqual(delta[0], .03)
        self.assertEqual(self.parse("放回原位"), ("放回", None))
        self.assertEqual(self.parse("放进托盘"), ("托盘", None))
        # A bare put-down, vague, compound, negative or multi-character numeral request is never guessed.
        for text in ("放下", "往前挪一点", "向上移 2 厘米然后放回", "向上移 -2 厘米", "向上移十二厘米",
                     "向上移 2 厘米 向左移 1 厘米", "别动", "松开"):
            self.assertEqual(self.parse(text), ("追问", None), text)


@unittest.skipUnless(AVAILABLE, "Requires simulation dependencies")
class StagedConsoleTests(unittest.TestCase):
    def call(self, action, **values):
        events = []
        req = dict(action=action, scene=POSE, token=self.demo.token, text="", speed=3)
        self.demo.handle({**req, **values}, events.append)
        return events[-1]

    def lift(self):
        self.demo = Demo()
        self.call("reset")
        ready = self.call("ask", text="把杯子拿起来")
        self.assertTrue(ready["ready"])
        self.assertEqual(ready["goal"], "拿起")
        held = self.call("confirm")
        self.assertEqual(held["status"], "holding")
        self.assertTrue(held["holding"])
        self.assertFalse(held["closed"])
        self.assertGreater(held["height_mm"], 100)
        return held

    def test_offline_clarify_names_both_sentences(self):
        self.demo = Demo()
        self.call("reset")
        reply = self.call("ask", text="帮我处理一下杯子")
        self.assertEqual(reply["status"], "clarify")
        self.assertIn("把杯子拿起来", reply["message"])

    def test_lift_move_and_put_back_from_the_held_state(self):
        start = self.lift()
        with self.assertRaisesRegex(ValueError, "按钮"):
            self.call("ask", text="确认执行")
        move = self.call("ask", text="向上移 2 厘米")
        self.assertTrue(move["ready"])
        self.assertEqual(move["goal"], "移动")
        moved = self.call("confirm")
        self.assertEqual(moved["status"], "holding")
        self.assertAlmostEqual(moved["height_mm"] - start["height_mm"], 20, delta=3)
        back = self.call("ask", text="放回原位")
        self.assertTrue(back["ready"])
        done = self.call("confirm")
        self.assertEqual(done["status"], "completed")
        self.assertTrue(done["closed"])
        self.assertFalse(done["holding"])

    def test_lift_without_tray_only_offers_observed_destinations(self):
        session = MugSession(None, 30, tray=TrayScene(None), continuous_heading=True, staged=True)
        ready = session.turn("我只需要你把他拿起来")
        self.assertEqual(ready["status"], "ready")
        held = session.confirm(session.plan)
        self.assertEqual(held["status"], "holding")
        vague = session.turn("向左一点")
        self.assertEqual(vague["status"], "clarify")
        for row in (held, vague):
            self.assertIn("放回原位", row["message"])
            self.assertNotIn("托盘", row["message"])
        self.assertEqual(session.turn("放进托盘")["status"], "unobserved")
        self.assertIsNone(session.plan)
        self.assertIsNotNone(session.held)

    def test_scene_is_locked_while_holding(self):
        self.lift()
        changed = self.call("scene", scene=dict(POSE, trayX=340))
        self.assertEqual(changed["status"], "changed")
        self.assertTrue(changed["holding"])
        self.assertFalse(changed["ready"] or self.demo.session.plan)
        self.assertEqual(self.call("ask", scene=dict(POSE, trayX=340), text="放回原位")["status"], "changed")
        self.assertTrue(self.call("ask", text="放回原位")["ready"])


@unittest.skipUnless(AVAILABLE, "Requires simulation dependencies")
class CompoundRequestTests(unittest.TestCase):
    COMPOUND = ("把杯子拿起来，再往上举高五厘米。", "先把杯子拿起来，然后往左移 3 厘米", "拿起杯子之后放进托盘",
                "把杯子提起来两厘米", "把杯子放进托盘，接着再拿起来")
    SINGLE = ("帮我把杯子拿起来就行，先别放下。", "请把杯子放进托盘里。", "把杯子挪一下。", "别把杯子拿起来。",
              "只能夹杯把，把杯子拿起来。", "请把杯子放进托盘，把手留给我，不要碰杯把。", "把杯子拿起来，先别放下。")

    def test_step_pattern(self):
        for text in self.COMPOUND:
            self.assertTrue(STEP.search(text), text)
        for text in self.SINGLE:
            self.assertFalse(STEP.search(text), text)

    def test_truncated_lift_answer_is_not_planned(self):
        # 041 found no program guard here: a plain 拿起 answer to a compound request became a lift-only plan.
        session = MugSession(lambda *_: dict(text="搬杯|拿起|未提|杯身", eos=True), 30, tray=TrayScene((.355, -.12)),
                             contextual=True, continuous_heading=True, staged=True)
        reply = session.turn(self.COMPOUND[0])
        self.assertEqual(reply["status"], "clarify")
        self.assertIn("一次只做一步", reply["message"])
        self.assertIsNone(session.plan)
        self.assertFalse(reply["motion_started"] or session.trace)


if __name__ == "__main__":
    unittest.main()
