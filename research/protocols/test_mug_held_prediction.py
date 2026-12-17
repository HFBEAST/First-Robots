"""047 bookkeeping and model-copy checks. Compiles one scene, no simulator steps."""
import json
import unittest
from pathlib import Path

import numpy as np

from first_robots import mug
from research.protocols import mug_held_prediction as hp

ROOT = Path(__file__).resolve().parents[2]


def sample(sid, label, **verdicts):
    return dict(id=sid, label=label, verdict=dict(dict(frozen="pass", rigid="pass", ensemble="pass"), **verdicts))


class SelectionTests(unittest.TestCase):
    def test_only_runs_that_started_a_gripping_phase(self):
        self.assertTrue(hp.reached_gripping("no_opposed_jaw_contact:close"))
        self.assertTrue(hp.reached_gripping("forbidden_actual_penetration:transfer"))
        self.assertTrue(hp.reached_gripping("pick_place_completed"))
        self.assertFalse(hp.reached_gripping("forbidden_sampled_penetration:descend"))
        self.assertFalse(hp.reached_gripping("endpoint_preflight_unreachable:lift"))
        self.assertEqual(hp.GRIPPING, ("close", "lift", "transfer", "lower"))

    def test_single_axis_fixture(self):
        styles = dict(body=dict(xy_offset_m=[0, .015]), handle=dict(xy_offset_m=[0, -.006]))
        est = dict(center_xy_m=[.35, 0], tray=dict(center_xy_m=[.35, .12], landing_x_m=[.35]))
        self.assertAlmostEqual(hp.fixture_for(styles, est, "body", 0, -2)["body"]["xy_offset_m"][1], .013)
        self.assertAlmostEqual(hp.fixture_for(styles, est, "handle", 6, 0)["handle"]["xy_offset_m"][0], .006)
        with self.assertRaises(ValueError):
            hp.fixture_for(styles, est, "body", 2, 2)


class DecisionTests(unittest.TestCase):
    def test_counts_and_rule(self):
        rows = [sample("a", "collide", frozen="block", rigid="block", ensemble="block"),
                sample("b", "collide", ensemble="block"),
                sample("c", "clear", frozen="block"),
                sample("d", "clear", ensemble="block"),
                sample("e", "invalid", rigid="block", ensemble="block"),
                sample("f", "clear")]
        table = hp.confusion(rows)
        self.assertEqual(table["frozen"]["false_release"], ["b", "e"])
        self.assertEqual(table["frozen"]["false_rejection"], ["c"])
        self.assertEqual(table["ensemble"]["false_release"], [])
        self.assertEqual(table["ensemble"]["false_rejection"], ["d"])
        self.assertEqual((table["rigid"]["must_block"], table["rigid"]["clear"]), (3, 3))
        self.assertEqual(hp.decide(table), "ensemble")
        self.assertIsNone(hp.decide_draft(table))  # equal false rejections, the draft rule rejects

    def test_no_choice_when_any_release_remains(self):
        rows = [sample("a", "collide"), sample("b", "clear", frozen="block")]
        self.assertIsNone(hp.decide(hp.confusion(rows)))


class ModelCopyTests(unittest.TestCase):
    def test_perturbed_copy_leaves_nominal_model(self):
        task = json.loads((ROOT / "config/sim_pick_place.json").read_text(encoding="utf8"))
        task = dict(task, tray_xy_m=[.355, .12], tile=None)
        model, _ = mug.scene(ROOT / task["model"], task, 30)
        friction, mass = model.geom_friction.copy(), model.body_mass.copy()
        other = hp.perturbed(model, 0.5, 2.0)
        cup = model.body("task_cylinder").id
        self.assertTrue(np.array_equal(model.geom_friction, friction) and np.array_equal(model.body_mass, mass))
        self.assertTrue(np.allclose(other.geom_friction[:, 0], 0.5 * friction[:, 0]))
        self.assertAlmostEqual(other.body_mass[cup], 2.0 * mass[cup])


if __name__ == "__main__":
    unittest.main()
