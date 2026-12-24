import json
from pathlib import Path
import unittest

import numpy as np

from first_robots import mug_vision
from research.protocols import depth_noise as dn
from research.protocols import trust_ready as one
from research.protocols.turn_advice_check import TRAY


class DepthNoiseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        task = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
        cls.xy, cls.yaw = [.350, .010], 30.
        cls.pairs = mug_vision.capture_mug_depth(dict(task, tray_xy_m=TRAY, tile=None), cls.xy, cls.yaw)

    def test_fit_survives_noise_that_the_console_recognition_refuses(self):
        shots = dn.shoot(self.pairs, np.random.default_rng(3))
        with self.assertRaises(ValueError):
            mug_vision.estimate_handle_heading(shots, with_tray=True)
        seen = dn.look(shots)
        dx, dy, turn = dn.error(seen, np.array(self.xy), self.yaw)
        self.assertLess(max(abs(dx), abs(dy)), 1)
        self.assertLess(abs(turn), 1)
        self.assertLess(np.abs(np.array(seen["tray"]["center_xy_m"]) - TRAY).max(), .001)

    def test_table_removes_height_and_tilt_but_not_sideways_error(self):
        lifted = [(b, a, dn.replace(c, position_world_m=c.position_world_m + [.003, 0, .005])) for b, a, c in self.pairs]
        for (_, _, fixed), (_, _, true) in zip(dn.level_table(lifted), self.pairs):
            np.testing.assert_allclose(fixed.position_world_m - true.position_world_m, [.003, 0, 0], atol=2e-4)

    def test_bound_and_minimum_count(self):
        self.assertAlmostEqual(one.upper(0, 22), 1 - .1 ** (1 / 22), places=6)
        self.assertEqual(one.upper(3, 3), 1.)
        rows = lambda passed, done, n: [dict(plans=[dict(part="a", passed=passed, done=done)])] * n
        self.assertEqual(one.choose(rows(16, True, 5) + rows(15, True, 30) + rows(14, False, 9))[0], 15)
        self.assertIsNone(one.choose(rows(16, True, 20) + rows(16, False, 10))[0])


if __name__ == "__main__":
    unittest.main()
