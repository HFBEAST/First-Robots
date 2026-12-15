import importlib.util
import json
from pathlib import Path
import sys
import unittest
from dataclasses import replace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
AVAILABLE = importlib.util.find_spec("mujoco") and importlib.util.find_spec("numpy")
if AVAILABLE:
    import numpy as np
    from first_robots.mug_vision import capture_mug_depth, estimate_mug


@unittest.skipUnless(AVAILABLE, "Requires simulation dependencies")
class MugVisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = json.loads(Path("config/sim_pick_place.json").read_text())
        cls.pairs = capture_mug_depth(cls.task, [.355, 0], 180)

    def test_estimation_reads_both_depth_streams(self):
        first = estimate_mug(self.pairs)
        self.assertEqual(first["yaw"], 180)
        self.assertEqual(first, estimate_mug(self.pairs[::-1]))
        moved = estimate_mug(capture_mug_depth(self.task, [.355, .020], 180))
        self.assertGreater(moved["center_xy_m"][1], first["center_xy_m"][1])
        turned = estimate_mug(capture_mug_depth(self.task, [.355, 0], 0))
        self.assertEqual(turned["yaw"], 0)

    def test_incomplete_or_unregistered_observations_do_not_guess(self):
        a, b = self.pairs
        before, current, calibration = a
        corrupted = current.depth_m.copy()
        corrupted[0, 0] = np.nan
        for pairs in ([a], [a, a], [(before, before, calibration), b],
                      [(before, replace(current, scene_version="old"), calibration), b],
                      [(before, replace(current, depth_m=corrupted), calibration), b],
                      capture_mug_depth(self.task, [.355, 0], 45)):
            with self.assertRaises(ValueError):
                estimate_mug(pairs)
