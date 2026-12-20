import unittest

import numpy as np

from first_robots.depth import CameraCalibration
from research.protocols.mug_pixel_recovery import check_path, failure_feedback, offsets


class PixelTests(unittest.TestCase):
    def setUp(self):
        self.cals = [CameraCalibration(str(i), "test", 640, 480, 400., 500., 319.5, 239.5,
                                       np.zeros(3), np.eye(3)) for i in (1, 2)]

    def test_projection_uses_metric_depth_and_axis_focal_length(self):
        rows = list(offsets(self.cals, [.35, 0], .5))
        self.assertEqual(len(rows), 8)
        np.testing.assert_allclose(rows[0]["delta_m"], [-.000625, 0])
        np.testing.assert_allclose(rows[3]["delta_m"], [0, .0005])

    def test_one_failed_copy_blocks_without_retry(self):
        calls = []

        def simulate(base, styles, est, path, pose):
            calls.append(pose)
            return dict(landed=len(calls) != 2, reason="forbidden_actual_penetration:withdraw",
                        blocking=[["handle_grip", "tray_y1", -.0001]], checkpoints=[])

        log = []
        base = dict(cylinder=dict(half_height_m=.055))
        est = dict(center_xy_m=[.35, 0], heading_deg=98, tray=dict(center_xy_m=[.34, -.12]))
        self.assertFalse(check_path(simulate, base, {}, est, {}, self.cals, log))
        self.assertEqual(len(log), 2)
        self.assertEqual(calls[1][1:], (98, [.34, -.12]))
        self.assertEqual(est["center_xy_m"], [.35, 0])
        msg = failure_feedback([dict(samples=log, passed=False)], True)
        self.assertIn("盘心", msg)
        self.assertIn("退出", msg)
        self.assertIn("未启动", msg)
