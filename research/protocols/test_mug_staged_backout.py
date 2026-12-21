"""079 way-back geometry and second-half target shift. No simulator steps."""
import unittest

from research.protocols import mug_staged_backout as backout


class BackoutTests(unittest.TestCase):
    def test_reverse_path_leaves_through_the_entry(self):
        path = dict(entry=[.294, .011, .075], via=[.285, .015, .16], destination=[.355, -.138])
        rev = backout.reverse_path(path, dict(center_xy_m=[.355, 0.]), .16)
        self.assertEqual(rev["destination"], [.355, 0.])
        self.assertEqual(rev["withdraw"], [.294, .011, .075])
        self.assertEqual(rev["clear"], [.294, .011, .16])
        self.assertEqual(path["destination"], [.355, -.138])  # route untouched

    def test_shift_moves_only_second_half_targets(self):
        task = dict(grasp_site_world_m=[.3, 0, .075], transfer_site_world_m=[.35, -.1, .16],
                    place_site_world_m=[.35, -.1, .079], withdraw_site_world_m=[.33, -.09, .079])
        out = backout.shifted(task, [.001, -.002])
        self.assertEqual(out["grasp_site_world_m"], [.3, 0, .075])
        self.assertAlmostEqual(out["transfer_site_world_m"][0], .351)
        self.assertAlmostEqual(out["place_site_world_m"][1], -.102)
        self.assertEqual(out["place_site_world_m"][2], .079)
        self.assertNotIn("clear_site_world_m", out)
        self.assertEqual(task["transfer_site_world_m"], [.35, -.1, .16])


if __name__ == "__main__":
    unittest.main()
