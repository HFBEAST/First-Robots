"""Product integration checks. No network inference or hardware."""
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
AVAILABLE = all(importlib.util.find_spec(pkg) for pkg in ("mujoco", "numpy", "PIL"))
if AVAILABLE:
    import numpy as np
    from first_robots.mug_demo import Demo, build_id, console_port, fixture
    from first_robots.mug_session import MugSession, TrayScene

POSE = dict(cupX=355, cupY=0, yaw=30, trayX=355, trayY=-120, missing=False)
TEXT = "把带把手的杯子放到托盘里"


@unittest.skipUnless(AVAILABLE, "Requires simulation dependencies")
class DemoTests(unittest.TestCase):
    def call(self, action, **values):
        events = []
        req = dict(action=action, scene=POSE, token=self.demo.token, text=TEXT)
        self.demo.handle({**req, **values}, events.append)
        return events[-1]

    @patch("first_robots.mug_demo.socket.socket")
    @patch("first_robots.mug_demo.HTTPConnection")
    def test_skip_legacy_wrong_build_and_wrong_mode(self, connect, sock):
        probe = sock.return_value.__enter__.return_value
        probe.bind.side_effect = OSError
        response = connect.return_value.getresponse.return_value
        response.status = 200
        response.read.side_effect = [json.dumps(cfg) for cfg in (
            dict(astra=True), dict(build="old", astra=True),
            dict(build=build_id(), astra=False), dict(build=build_id(), astra=True))]
        self.assertEqual(console_port(8765, True), (8768, True))
        probe.bind.side_effect = None
        self.assertEqual(console_port(8765, True), (8765, False))

    def test_input_bounds_and_missing_tray(self):
        self.assertEqual(fixture(dict(POSE, missing=True)), ([.355, 0.], 30, None))
        for key, value in (("cupX", None), ("yaw", 360), ("trayY", float("nan")), ("cupY", True)):
            with self.assertRaises(ValueError):
                fixture(dict(POSE, **{key: value}))

    def test_position_edit_invalidates_confirmation_and_stale_tab(self):
        self.demo = Demo()
        moved = dict(POSE, cupX=352, cupY=4, trayX=345, trayY=-125)
        self.call("reset")
        ready = self.call("ask")
        self.assertTrue(ready["ready"])
        self.assertEqual(ready["part"], "杯身")
        changed = self.call("confirm", scene=moved)
        self.assertEqual(changed["status"], "changed")
        self.assertFalse(changed["ready"] or self.demo.session.trace)
        obs = changed["observation"]
        self.assertEqual([round(x * 1000) for x in obs["center_xy_m"]], [352, 4])
        self.assertEqual([round(x * 1000) for x in obs["tray"]["center_xy_m"]], [345, -125])
        self.assertTrue(self.call("ask", scene=moved)["ready"])
        new = self.demo.shown
        with self.assertRaisesRegex(ValueError, "过期"):
            self.call("confirm", token=ready["token"], scene=moved)
        self.assertIs(self.demo.session.plan, new)
        self.assertFalse(self.demo.session.trace)
        self.assertFalse(self.call("cancel", scene=moved)["ready"])

    def test_no_automatic_inference_or_plain_text_confirmation(self):
        calls = []

        def infer(text, context):
            calls.append((text, context))
            return dict(text="搬杯|托盘|未提|杯身", eos=True)

        self.demo = Demo(infer)
        self.call("reset", astra=True)
        self.call("scene", view="top")
        self.assertFalse(calls)
        first = self.call("ask", text="麻烦把杯子搬进托盘。")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1]["previews"]["托盘"], first["previews"])
        self.assertTrue(first["previews"]["杯身"]["passed"])
        self.assertFalse(first["previews"]["杯把"]["passed"])
        with self.assertRaisesRegex(ValueError, "按钮"):
            self.call("ask", text="确认执行")
        self.assertFalse(self.demo.session.trace)
        self.call("reset", astra=True, scene=dict(POSE, missing=True))
        lost = self.call("ask", scene=dict(POSE, missing=True))
        self.assertEqual(lost["status"], "unobserved")
        self.assertFalse(lost["ready"])
        self.assertEqual(len(calls), 1)

    def test_live_frames_only_during_execution_preserve_motion(self):
        self.demo = Demo()
        self.call("reset")
        frames = []
        with patch("first_robots.mug_demo.time.sleep"):
            self.demo.handle(dict(action="ask", token=self.demo.token, text=TEXT, scene=POSE), frames.append)
            self.assertEqual(len(frames), 1)
            self.assertTrue(frames.pop()["ready"])
            self.demo.handle(dict(action="confirm", token=self.demo.token, scene=POSE, speed=3), frames.append)
        done = frames.pop()
        self.assertEqual(done["status"], "completed")
        self.assertTrue(done["released"] and done["support_n"] > 0)
        self.assertTrue({"close", "lift", "transfer", "release", "final_settle"} <= {f["phase"] for f in frames})
        self.assertNotEqual(frames[0]["image"], frames[-1]["image"])
        self.assertGreater(max(f["height_mm"] for f in frames), frames[0]["height_mm"])
        self.assertTrue(all(a["seconds"] < b["seconds"] for a, b in zip(frames, frames[1:])))
        control = MugSession(None, 30, tray=TrayScene((.355, -.12)), continuous_heading=True, tolerant=True, clutter=True)
        self.assertEqual(control.turn(TEXT)["status"], "ready")
        self.assertTrue(control.confirm(control.plan)["completed"])
        self.assertEqual(self.demo.session.trace.keys(), control.trace.keys())
        for key, values in control.trace.items():
            np.testing.assert_array_equal(self.demo.session.trace[key], values)
