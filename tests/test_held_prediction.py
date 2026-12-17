"""Opt-in held-object precheck (PD-20261217-12). Simulation only; default behaviour must not change."""
import json
import math
import unittest
from pathlib import Path

try:
    import mujoco
    import numpy as np

    from first_robots import grasping, held_prediction, mug
    from first_robots.feedback import instruction_feedback
    from first_robots.mug_session import MugSession, TrayScene, held_explanation, preview_explanation
except ImportError:  # The default interpreter may lack simulation dependencies.
    mujoco = None

ROOT = Path(__file__).resolve().parents[1]
# Paired-depth estimates of the 032 layout (tray at y = +120 mm), as recorded by research run 045.
TRAY_EST = [0.35500825148810666, 0.1200065634068886]
CASES = {
    285: dict(center=[0.3551987339590512, -0.00022687884969171956], heading=285.31651267453276),
    165: dict(center=[0.35481970125872725, 6.107366264804237e-05], heading=165.02770471678423),
}


def preview(yaw, part, held):
    base = json.loads((ROOT / "config/sim_pick_place.json").read_text(encoding="utf8"))
    styles = json.loads((ROOT / "config/sim_mug.json").read_text(encoding="utf8"))["fixture"]
    case = CASES[yaw]
    fixture = dict(body=styles["body"], handle=styles["handle"], source_xy_m=case["center"],
                   destination_xy_m=[TRAY_EST[0], TRAY_EST[1]], heading_compensation=True)
    task = dict(base, tray_xy_m=TRAY_EST, tile=None)
    if held:
        task["held_check"] = True
    path = ROOT / base["model"]
    task = mug.configure(task, case["heading"], part, fixture, model=mujoco.MjModel.from_xml_path(str(path)))
    task["model"] = str(path)
    model, data = mug.scene(path, task, case["heading"])
    report, _ = grasping._simulate_scene(model, data, task, lambda m, d: mug.contacts(m, d, part))
    return report


@unittest.skipIf(mujoco is None, "simulation dependencies missing")
class HeldPredictionTests(unittest.TestCase):
    def test_members_exclude_nominal_physics(self):
        self.assertEqual(len(held_prediction.MEMBERS), 4)
        self.assertNotIn((1.0, 1.0), held_prediction.MEMBERS)

    def test_perturbed_copy_leaves_the_model(self):
        task = json.loads((ROOT / "config/sim_pick_place.json").read_text(encoding="utf8"))
        model, _ = mug.scene(ROOT / task["model"], dict(task, tray_xy_m=TRAY_EST, tile=None), 30)
        friction, mass = model.geom_friction.copy(), model.body_mass.copy()
        other = held_prediction.perturbed(model, 0.5, 2.0)
        cup = model.body("task_cylinder").id
        self.assertTrue(np.array_equal(model.geom_friction, friction) and np.array_equal(model.body_mass, mass))
        self.assertAlmostEqual(other.body_mass[cup], 2 * mass[cup])

    def test_default_frozen_check_still_blocks_the_285_lift(self):
        report = preview(285, "body", held=False)
        self.assertEqual(report["reason"], "forbidden_sampled_penetration:lift")

    def test_opt_in_passes_the_285_lift_and_places(self):
        report = preview(285, "body", held=True)
        self.assertEqual(report["reason"], "pick_place_completed")
        self.assertTrue(report["released_on_support"] and report["region_b_contains_cylinder"])

    def test_opt_in_stops_the_165_handle_before_motion_contact(self):
        frozen = preview(165, "handle", held=False)
        self.assertEqual(frozen["reason"], "forbidden_actual_penetration:lift")  # contact already happened
        held = preview(165, "handle", held=True)
        self.assertTrue(held["reason"].startswith("held_contact_predicted:"))
        stop = held["phase_checkpoints"][-1]["held_prediction"]
        self.assertIn((stop["friction"], stop["mass"]), held_prediction.MEMBERS)

    def test_flag_must_be_boolean(self):
        task = json.loads((ROOT / "config/sim_pick_place.json").read_text(encoding="utf8"))
        model, data = mug.scene(ROOT / task["model"], dict(task, tray_xy_m=TRAY_EST, tile=None), 30)
        with self.assertRaisesRegex(ValueError, "held_check"):
            grasping._simulate_scene(model, data, dict(task, tray_xy_m=TRAY_EST, held_check="yes"),
                                     lambda m, d: mug.contacts(m, d, "body"))


@unittest.skipIf(mujoco is None, "simulation dependencies missing")
class SessionOptionTests(unittest.TestCase):
    def test_session_flag_is_off_by_default(self):
        plain = MugSession(None, 30, tray=TrayScene((.355, -.12)), continuous_heading=True, staged=True)
        held = MugSession(None, 30, tray=TrayScene((.355, -.12)), continuous_heading=True, staged=True, held_check=True)
        self.assertNotIn("held_check", plain.task)
        self.assertFalse(plain.held_check)
        self.assertIs(held.task["held_check"], True)

    def test_chinese_explanations(self):
        self.assertEqual(held_explanation("held_contact_predicted:lift"), "持物预测显示抬升时可能碰撞")
        self.assertIsNone(held_explanation("forbidden_sampled_penetration:lift"))
        self.assertEqual(held_explanation("held_contact_predicted:close"), "持物预测显示夹紧时可能碰撞")
        self.assertEqual(preview_explanation("forbidden_sampled_penetration:descend"), "下探路径有碰撞")
        self.assertEqual(preview_explanation("forbidden_sampled_penetration:lift"), "抬升路径预检有碰撞")
        self.assertEqual(preview_explanation("endpoint_preflight_blocked:lower"), "endpoint_preflight_blocked:lower")
        feedback = instruction_feedback(dict(reason="held_contact_predicted:close", completed=False,
                                             controller_invoked=True, motion_started=True))
        self.assertIn("持物预测发现可能碰撞", feedback["message"])


if __name__ == "__main__":
    unittest.main()
