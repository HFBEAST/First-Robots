"""104 change generation and wording. No simulator steps."""
import unittest

from research.protocols import mug_repair_advice as advice

RULE = dict(levels=2, turn_deg=5, shift_mm=10, margin_mm=3, margin_deg=3)


class AdviceTests(unittest.TestCase):
    def test_smallest_changes_come_first_and_only_one_thing_changes(self):
        levels = list(advice.moves(RULE))
        self.assertEqual([n for n, _ in levels], [1, 2])
        for n, options in levels:
            self.assertEqual(len(options), 6)
            for c in options:
                self.assertEqual(sum(bool(v) for v in c), 1)
                self.assertEqual(max(abs(c[0]) / 10, abs(c[1]) / 10, abs(c[2]) / 5), n)

    def test_moved_scene_leaves_the_tray_and_the_input(self):
        scene = [[0.355, 0.0], 2.0, [0.355, -0.12]]
        out = advice.moved(scene, (0, 10, -5))
        self.assertEqual((out[1], out[2]), (357.0, [0.355, -0.12]))
        self.assertAlmostEqual(out[0][1], 0.01)
        self.assertEqual(scene[0], [0.355, 0.0])
        self.assertEqual(len(advice.around((0, 0, 5), RULE)), 6)

    def test_wording_matches_the_direction(self):
        self.assertIn("顺时针转约 5 度", advice.say((0, 0, -5)))
        self.assertIn("逆时针", advice.say((0, 0, 5)))
        self.assertIn("往机械臂左侧挪约 10 毫米", advice.say((0, 10, 0)))
        self.assertIn("靠近机械臂挪约 20 毫米", advice.say((-20, 0, 0)))
        self.assertIn("还没有启动搬运", advice.say((0, 0, 5)))


if __name__ == "__main__":
    unittest.main()
