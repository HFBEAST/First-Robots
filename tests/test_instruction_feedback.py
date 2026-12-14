from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from first_robots.feedback import instruction_feedback

AVAILABLE = importlib.util.find_spec("mujoco") is not None and importlib.util.find_spec("numpy") is not None
if AVAILABLE:
    from first_robots.visual_grasping import simulate_scene_instruction


class FeedbackTests(unittest.TestCase):
    def test_success_requires_both_placement_checks_and_real_task_motion(self) -> None:
        report = {"controller_invoked": True, "motion_started": True, "completed": True, "reason": "pick_place_completed",
                  "region_b_contains_cylinder": True, "released_on_support": True}
        for key in ("region_b_contains_cylinder", "released_on_support", "motion_started", "controller_invoked"):
            feedback = instruction_feedback({**report, key: False})
            self.assertFalse(feedback["completed"])
            self.assertNotIn("搬运完成", feedback["message"])

    def test_unresolved_geometry_does_not_become_an_unreachable_claim(self) -> None:
        result = instruction_feedback({"controller_invoked": True, "motion_started": False, "completed": False,
                                       "reason": "endpoint_preflight_unresolved:transfer"})
        self.assertEqual(result["status"], "unresolved")
        self.assertIn("无法确定", result["message"])
        self.assertIn("搬运", result["message"])
        self.assertNotIn("超出", result["message"])


@unittest.skipUnless(AVAILABLE, "Install requirements-simulation.txt for the instruction simulation")
class SceneInstructionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context, self.task, self.observation, self.binding = [
            json.loads((ROOT / "config" / file).read_text(encoding="utf-8")) for file in
            ("sim_instruction_grounding.json", "sim_pick_place.json", "sim_depth_observation.json", "sim_depth_grasp.json")]

    def simulate(self, text: str = "把圆柱放到B区") -> tuple[dict, dict]:
        report, trace = simulate_scene_instruction(text, self.context, ROOT / self.task["model"], self.task, self.observation, self.binding)
        return instruction_feedback(report), trace

    def test_ambiguous_missing_and_negated_text_never_render_or_move(self) -> None:
        with patch("first_robots.visual_grasping.capture_scene_depth") as capture, patch("first_robots.visual_grasping.simulate_pick_place") as controller:
            self.context["objects"].append({"object_id": "other", "aliases": ["圆柱体"]})
            for text, status, reply in (("把圆柱体放到B区", "needs_clarification", "多个物体"),
                                        ("把圆柱放到", "needs_clarification", "放到哪里"),
                                        ("把杯子放到B区", "needs_clarification", "物体"),
                                        ("不要把圆柱放到B区", "rejected", "无法")):
                feedback, trace = self.simulate(text)
                self.assertEqual(feedback["status"], status)
                self.assertIn(reply, feedback["message"])
                self.assertFalse(feedback["motion_started"])
                self.assertFalse(trace)
            capture.assert_not_called()
            controller.assert_not_called()

    def test_stale_scene_and_missing_frames_return_observation_feedback_without_dispatch(self) -> None:
        with patch("first_robots.visual_grasping.capture_scene_depth", return_value=[]) as capture, patch("first_robots.visual_grasping.simulate_pick_place") as controller:
            missing, _ = self.simulate()
            self.observation["scene_version"] = "stale"
            stale, _ = self.simulate()
            capture.assert_called_once()
            controller.assert_not_called()
            for feedback in (missing, stale):
                self.assertEqual(feedback["status"], "observation_failed")
                self.assertFalse(feedback["controller_invoked"])
                self.assertFalse(feedback["motion_started"])
            self.assertNotEqual(missing["detail"], stale["detail"])

    def test_x290_explains_specific_limitation_without_reporting_execution(self) -> None:
        self.task["cylinder"]["initial_center_world_m"][0] = .290
        feedback, trace = self.simulate()
        self.assertEqual(feedback["status"], "blocked")
        self.assertIn("水平侧抓", feedback["message"])
        self.assertIn("腕关节", feedback["message"])
        self.assertEqual(feedback["reason"], "endpoint_preflight_blocked:descend")
        self.assertTrue(feedback["controller_invoked"])
        self.assertFalse(feedback["motion_started"])
        self.assertFalse(trace)

    def test_contact_failure_and_missed_region_use_different_physical_evidence(self) -> None:
        self.task["closed_gripper_command_rad"] = .8
        grip, trace = self.simulate()
        self.assertEqual(grip["reason"], "no_opposed_jaw_contact:close")
        self.assertIn("两侧夹爪", grip["message"])
        self.assertNotIn("lift", trace["phase"])
        self.task["closed_gripper_command_rad"] = .7
        self.task["placement_region"]["radius_m"] = self.task["cylinder"]["radius_m"]
        placement, _ = self.simulate()
        self.assertEqual(placement["reason"], "placement_postcondition_failed")
        self.assertIn("B 区", placement["message"])
        self.assertNotIn("松开", placement["message"])
        for feedback in (grip, placement):
            self.assertEqual(feedback["status"], "execution_failed")
            self.assertTrue(feedback["motion_started"])
            self.assertFalse(feedback["completed"])

    def test_cli_success_and_request_for_clarification_are_distinct(self) -> None:
        environment = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8"}
        for text, code, status in (("请将圆柱体移动到B区域。", 0, "completed"), ("把圆柱放到", 2, "needs_clarification")):
            result = subprocess.run([sys.executable, "-m", "first_robots.cli", "instruct", "--instruction", text],
                                    cwd=ROOT, env=environment, capture_output=True, text=True, encoding="utf-8", timeout=30)
            self.assertEqual(result.returncode, code, result.stderr)
            output = json.loads(result.stdout)
            self.assertEqual(output["status"], status)
            self.assertEqual(output["completed"], code == 0)
            self.assertEqual(output["motion_started"], code == 0)
            self.assertEqual("夹爪已松开" in output["message"], code == 0)


if __name__ == "__main__":
    unittest.main()
