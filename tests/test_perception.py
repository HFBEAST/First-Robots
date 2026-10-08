from __future__ import annotations

import importlib.util
import sys
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
AVAILABLE = importlib.util.find_spec("mujoco") is not None and importlib.util.find_spec("numpy") is not None
if AVAILABLE:
    import numpy as np
    from first_robots.depth import CameraCalibration, DepthFrame
    from first_robots.perception import depth_foreground, estimate_upright_cylinder, fit_upright_cylinder_points


@unittest.skipUnless(AVAILABLE, "Install requirements-simulation.txt to verify perception")
class PerceptionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.calibration = CameraCalibration("d1", "v1", 5, 5, 4, 4, 2, 2, np.zeros(3), np.eye(3))
        self.reference = DepthFrame("d1", "v1", "synthetic", np.full((5, 5), 2, dtype=np.float32))

    def test_foreground_counts_every_component_and_ignores_only_roundoff(self) -> None:
        depth = self.reference.depth_m.copy()
        depth[0, :2] = 1
        depth[4, 4] = 1
        depth[2, 2] = np.nextafter(np.float32(2), np.float32(0))
        mask, components = depth_foreground(self.reference, replace(self.reference, depth_m=depth), self.calibration)
        self.assertEqual(int(mask.sum()), 3)
        self.assertEqual(components, [{"pixel_count": 2, "bbox_xywh": [0, 0, 2, 1]}, {"pixel_count": 1, "bbox_xywh": [4, 4, 1, 1]}])

    def test_empty_depth_has_no_detection_and_cannot_supply_a_center(self) -> None:
        mask, components = depth_foreground(self.reference, self.reference, self.calibration)
        self.assertFalse(mask.any())
        self.assertEqual(components, [])
        second = replace(self.reference, frame_id="d2")
        with self.assertRaisesRegex(ValueError, "got 0"):
            estimate_upright_cylinder([(self.reference, self.reference, self.calibration), (second, second, replace(self.calibration, frame_id="d2"))], .055, 0)

    def test_analytic_off_center_circle_recovers_geometry_and_follows_translation(self) -> None:
        angles = np.linspace(-2.5, 2.5, 40)
        side = np.column_stack((.31 + .035 * np.cos(angles), -.07 + .035 * np.sin(angles), np.full(40, .025)))
        # Top points deliberately do not lie on the side circle; the upright prior excludes them.
        top = np.column_stack((np.linspace(.29, .33, 40), np.full(40, -.07), np.full(40, .11)))
        points = np.vstack((side, top))
        fit = fit_upright_cylinder_points(points, .055, 0)
        np.testing.assert_allclose(fit["center_world_m"], [.31, -.07, .055], rtol=0, atol=1e-14)
        self.assertAlmostEqual(fit["fitted_radius_m"], .035, places=14)
        self.assertLess(fit["circle_radial_rms_m"], 1e-14)
        translated = fit_upright_cylinder_points(points + [.12, .08, .02], .055, .02)
        np.testing.assert_allclose(translated["center_world_m"], [.43, .01, .075], rtol=0, atol=1e-14)
        self.assertEqual(fit["side_point_count"], 40)

    def test_invalid_contracts_and_data_reject_instead_of_skipping(self) -> None:
        for frame in (replace(self.reference, scene_version="v0"), replace(self.reference, encoding="uint16_mm"), replace(self.reference, depth_m=np.full((5, 5), np.nan, dtype=np.float32))):
            with self.assertRaises(ValueError):
                depth_foreground(self.reference, frame, self.calibration)
        line = np.column_stack((np.arange(8), np.zeros(8), np.arange(8)))
        for points in (line, np.zeros((8, 3)), np.full((8, 3), np.inf), np.zeros((2, 3))):
            with self.assertRaises(ValueError):
                fit_upright_cylinder_points(points, .055, 0)
        with self.assertRaisesRegex(ValueError, "distinct"):
            estimate_upright_cylinder([(self.reference, self.reference, self.calibration)] * 2, .055, 0)
        depth = self.reference.depth_m.copy()
        depth[0, 0] = depth[4, 4] = 1
        with self.assertRaisesRegex(ValueError, "got 2"):
            second = replace(self.reference, frame_id="d2")
            estimate_upright_cylinder([(self.reference, replace(self.reference, depth_m=depth), self.calibration), (second, second, replace(self.calibration, frame_id="d2"))], .055, 0)


if __name__ == "__main__":
    unittest.main()
