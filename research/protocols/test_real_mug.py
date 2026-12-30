import json
from pathlib import Path
import unittest

import numpy as np

from first_robots import mug
from research.protocols import cup_types as ct
from research.protocols import depth_noise as dn
from research.protocols import real_mug as rm
from research.protocols import real_mug_trust as rt

TASK = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
SCENE, BOXES = mug.scene, dn.MUG_BOXES.copy()


class RealMugTests(unittest.TestCase):
    def tearDown(self):
        ct.use(ct.REFERENCE)
        mug.scene = SCENE
        np.testing.assert_allclose(dn.MUG_BOXES, BOXES, atol=1e-12)

    def test_measured_size_and_open_handle(self):
        cup = rm.RealMug()
        task = ct.fit_task(json.loads(json.dumps(TASK)), cup)
        model, _ = ct.scene_for(cup)(task["model"], task, 0)
        names = [model.geom(g).name for g in range(model.ngeom)]
        self.assertIn("handle_link_1", names)
        self.assertNotIn("handle_link_-1", names)
        self.assertAlmostEqual(float(model.body("task_cylinder").mass[0]), cup.mass, places=6)
        bar = model.geom("handle_grip")
        self.assertAlmostEqual(float(bar.pos[0] + bar.size[0]), .0475 + .040, places=6)

    def test_other_cups_and_product_grasps_are_untouched(self):
        task = json.loads(json.dumps(TASK))
        a, _ = rm.BASE_SCENE(ct.REFERENCE)(task["model"], task, 30)
        b, _ = ct.scene_for(ct.REFERENCE)(task["model"], task, 30)
        np.testing.assert_array_equal(a.geom_pos, b.geom_pos)
        fixture = dict(json.loads(Path("config/sim_mug.json").read_text(encoding="utf-8"))["fixture"], destination_xy_m=[.355, .1])
        self.assertEqual(rm.CONFIGURE(TASK, 30, "body", fixture), mug.configure(TASK, 30, "body", fixture))

    def test_landing_correction_moves_only_the_landing(self):
        fixture = dict(source_xy_m=[.355, .045], destination_xy_m=[.355, -.12], body=rt.CENTRED)
        plain = dict(fixture, body={k: v for k, v in rt.CENTRED.items() if k != "land_shift_m"})
        a, b = (mug.configure(TASK, 0, "body", f) for f in (fixture, plain))
        self.assertEqual(a["grasp_site_world_m"], b["grasp_site_world_m"])
        np.testing.assert_allclose(np.subtract(a["place_site_world_m"], b["place_site_world_m"]), [-.015, -.004, 0], atol=1e-12)

    def test_layouts_keep_the_mug_off_the_tray(self):
        for x, y, yaw, _ in rt.layouts(1, 5):
            self.assertGreater(ct.gap_mm(rm.RealMug(), x, y, yaw), 2)


if __name__ == "__main__":
    unittest.main()
