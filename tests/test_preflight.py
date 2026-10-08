from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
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
    from first_robots.grasping import build_cylinder_scene, simulate_pick_place
    from first_robots.reachability import preflight_pick_place_endpoints


@unittest.skipUnless(AVAILABLE, "Install requirements-simulation.txt to verify endpoint preflight")
class PreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        self.task = json.loads((ROOT / "config/sim_pick_place.json").read_text(encoding="utf-8"))
        self.model_path = ROOT / self.task["model"]

    def test_nominal_checks_all_positions_with_phase_jaw_and_no_state_or_config_changes(self) -> None:
        model, data = build_cylinder_scene(self.model_path, self.task)
        before_task = copy.deepcopy(self.task)
        before = {key: getattr(data, key).copy() for key in ("qpos", "qvel", "ctrl")}
        with patch("mujoco.mj_step") as step, patch("first_robots.grasping.solve_side_pose") as iterative:
            report = preflight_pick_place_endpoints(model, self.task)
            step.assert_not_called()
            iterative.assert_not_called()
        self.assertEqual(report["status"], "ready")
        self.assertEqual([item["phase"] for item in report["queries"]], ["pregrasp", "descend", "lift", "transfer", "lower", "retreat"])
        self.assertEqual(report["not_checked_phases"], [])
        for item, jaw in zip(report["queries"], [1, 1, .7, .7, .7, 1], strict=True):
            self.assertEqual(item["query"]["status"], "endpoint_reachable")
            for candidate in item["query"]["candidates"]:
                self.assertEqual(candidate["qpos_rad"][5], jaw)
        self.assertEqual(self.task, before_task)
        self.assertEqual(data.time, 0)
        for key, value in before.items():
            np.testing.assert_array_equal(getattr(data, key), value)

    def test_x290_and_later_transfer_reject_before_any_physics_or_numerical_ik(self) -> None:
        for condition in ("X290", "far_transfer"):
            with self.subTest(condition=condition):
                task = copy.deepcopy(self.task)
                if condition == "X290":
                    for key in ("pregrasp_site_world_m", "grasp_site_world_m", "lift_site_world_m"):
                        task[key][0] = .29
                    task["cylinder"]["initial_center_world_m"][0] = .29
                    blocking, skipped = "descend", ["lift", "transfer", "lower", "retreat"]
                else:
                    task["transfer_site_world_m"] = [10, 0, 10]
                    blocking, skipped = "transfer", ["lower", "retreat"]
                with patch("mujoco.mj_step") as step, patch("first_robots.grasping.solve_side_pose") as iterative:
                    report, trace = simulate_pick_place(self.model_path, task)
                    step.assert_not_called()
                    iterative.assert_not_called()
                self.assertEqual(report["reason"], "endpoint_preflight_blocked:" + blocking)
                self.assertEqual(report["preflight"]["blocking_phase"], blocking)
                self.assertEqual(report["preflight"]["not_checked_phases"], skipped)
                self.assertFalse(report["motion_started"])
                self.assertFalse(report["completed"])
                self.assertEqual(report["phase_checkpoints"], [])
                self.assertEqual(report["side_pose_solutions"], {})
                self.assertEqual(trace, {})

    def test_unsupported_model_is_unresolved_and_blocks_controller_without_movement(self) -> None:
        model, data = build_cylinder_scene(self.model_path, self.task)
        model.jnt_axis[model.joint("elbow_flex").id] = [1, 0, 0]
        with patch("first_robots.grasping.build_cylinder_scene", return_value=(model, data)), patch("mujoco.mj_step") as step, patch("first_robots.grasping.solve_side_pose") as iterative:
            report, trace = simulate_pick_place(self.model_path, self.task)
            step.assert_not_called()
            iterative.assert_not_called()
        self.assertEqual(report["reason"], "endpoint_preflight_unresolved:pregrasp")
        self.assertEqual(report["preflight"]["status"], "unresolved")
        self.assertFalse(report["preflight"]["queries"][0]["query"]["geometry_supported"])
        self.assertFalse(report["motion_started"])
        self.assertEqual(trace, {})

    def test_both_fresh_import_orders_support_real_model_query(self) -> None:
        for modules in (("grasping", "reachability"), ("reachability", "grasping")):
            code = "import sys,json; from pathlib import Path; "
            code += f"root=Path({str(ROOT)!r}); sys.path.insert(0,str(root/'src')); "
            code += "; ".join(f"import first_robots.{name}" for name in modules) + "; "
            code += "from first_robots.grasping import build_cylinder_scene; from first_robots.reachability import preflight_pick_place_endpoints; "
            code += "task=json.loads((root/'config/sim_pick_place.json').read_text(encoding='utf-8')); model,data=build_cylinder_scene(root/task['model'],task); "
            code += "assert preflight_pick_place_endpoints(model,task)['status']=='ready'"
            result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
