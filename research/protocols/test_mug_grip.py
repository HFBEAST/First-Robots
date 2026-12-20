import unittest
from unittest.mock import patch

import numpy as np

from research.protocols import mug_approach, mug_grip


class GripTests(unittest.TestCase):
    def test_transient_grip_differs_from_never_gripped(self):
        trace = dict(phase=np.array(["via", "descend", "close", "close"]),
                     fixed_jaw_force_n=np.array([0., 1., 2., 1.]),
                     moving_jaw_force_n=np.array([0., 0., 3., 0.]),
                     cylinder_center_m=np.array([[0, 0, 0], [.003, .004, .006], [0, 0, 0], [0, 0, 0]]))
        transient = mug_grip.contact_history(trace)
        trace["moving_jaw_force_n"][2] = 0
        missed = mug_grip.contact_history(trace)
        self.assertEqual(transient["first_phase"], "descend")
        self.assertAlmostEqual(transient["before_close_mm"], 5.)
        self.assertEqual(transient["end_forces_n"], missed["end_forces_n"])
        self.assertEqual((transient["opposed_steps"], missed["opposed_steps"]), (1, 0))

    def test_rotate_released_entry_and_stop_after_execution(self):
        task = dict(grasp_site_world_m=[.3, 0, .065], cylinder=dict(radius_m=.035),
                    heading_compensation=dict(applied=True, place_heading_deg=90, grasp_heading_deg=0),
                    place_site_world_m=[.3, -.1, .069], transfer_site_world_m=[.3, -.1, .16])
        planner = dict(axis_radii=[0, -.25, .5], tangent_radii=[1.75], dz_mm=[0])
        sites = list(mug_approach.entries(task, 90, dict(planner, tangent_radii=[1.25])))
        hits = [dict(reached=["close"]), dict(reached=["release"], path=dict(entry=sites[1]),
                                             site_m=task["grasp_site_world_m"])]
        control = dict(selection=dict(selected=dict(sites=sites, radii=1.25)),
                       adaptive=dict(attempts=hits, observation={}))
        summary = dict(first_entry=control)

        def preview(base, styles, grid, config, case, row):
            route = next(mug_approach.exits(task, 90, config["exit"]))
            np.testing.assert_allclose(route["withdraw"], [.3+.25*.035, -.1-1.25*.035, .069])
            row.update(attempts=hits + [route], observation={}, decision="landed", execution={})

        with patch.object(mug_grip, "evaluate", side_effect=preview) as call:
            mug_grip.reverse_exit({}, dict(body={}), dict(grid={}), dict(planner=planner, exit=planner), (),
                                  dict(fractions=[["first", .5], ["second", 1]]), summary, lambda k: None)
        call.assert_called_once()
        self.assertEqual(summary["second_exit"]["decision"], "not_attempted_after_execution")
