import json
from pathlib import Path
import random
import unittest

import numpy as np

from first_robots import mug
from research.protocols import cup_types as ct
from research.protocols import depth_noise as dn
from research.protocols import grasp_finder as gf
from research.protocols import new_cups_check as nc

PRODUCT_SCENE, BOXES = mug.scene, dn.MUG_BOXES.copy()


class CupTypeTests(unittest.TestCase):
    def tearDown(self):
        ct.use(ct.REFERENCE)
        mug.scene = PRODUCT_SCENE

    def test_reference_cup_is_the_product_mug(self):
        task = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
        a, _ = PRODUCT_SCENE(task["model"], task, 30)
        b, _ = ct.scene_for(ct.REFERENCE)(task["model"], task, 30)
        for name in ("geom_pos", "geom_quat", "geom_size", "geom_friction", "body_mass", "body_inertia"):
            np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=1e-12)
        ct.use(ct.REFERENCE)
        np.testing.assert_allclose(dn.MUG_BOXES, BOXES, atol=1e-12)

    def test_new_cup_is_recognised_under_noise(self):
        cup = ct.draw(random.Random(5))
        seen = nc.see(cup, (350, 10, 30), None, np.random.default_rng(1))
        dx, dy, turn = dn.error(seen, np.array([.350, .010]), 30)
        self.assertLess(max(abs(dx), abs(dy), abs(turn)), 1)

    def test_advice_is_the_middle_of_the_good_headings(self):
        self.assertEqual(gf.middle({h: 1. for h in range(0, 61, 10)})[0], 30)
        self.assertLess(gf.middle({170: .3, 180: .4})[1], .5)

    def test_unreliable_part_is_not_offered(self):
        grasp = dict(body=dict(style="b", finished=40, failed=0, scenes=48), handle=dict(style="h", finished=6, failed=5, scenes=48))
        way = nc.ways_for(ct.REFERENCE, dict(grasp=grasp, advice_deg=dict(body=20)))["found"]
        self.assertEqual(way, ({"body": "b"}, ("杯身",), (20,)))


if __name__ == "__main__":
    unittest.main()
