import unittest

import numpy as np

from research.protocols import clutter as c
from research.protocols import clutter_check as k

POSE = [350., 5., 45.]
CAN = ("can", .30, .16, .03, .02, .02, .03, 0.)  # Beside the mug, out of the way.


def seen(things):
    calibration = [(np.zeros(3), np.zeros(3))] * 2
    return c.look(c.capture(POSE, things, calibration, np.random.default_rng(1)))


class Clutter(unittest.TestCase):
    def test_groups_and_patches(self):
        self.assertEqual(sorted(map(len, c.groups({(0, 0), (1, 1), (5, 5)}))), [1, 2])
        points = np.array([[.001, .001, .02]] * 20 + [[.051, .001, .3]])
        self.assertEqual(c.patches(points), {(0, 0): .02})
        self.assertEqual(c.patches(points[:0]), {})

    def test_columns_cover_a_thing_with_a_gap_and_a_margin(self):
        boxes, owner = c.owned([{(0, 0): .03, (1, 0): .05, (3, 0): .02}, {(9, 9): .04}])
        self.assertEqual((len(boxes), owner), (3, [0, 0, 1]))
        _, x, y, z, a, b, h, _ = max(boxes[:2], key=lambda r: r[4])
        self.assertTrue(np.allclose([x - a, x + a, y - b, y + b, z + h], [-.004, .024, -.004, .014, .054]))

    def test_sees_things_and_names_only_the_one_in_the_way(self):
        clear = seen([CAN])
        self.assertEqual(len(clear["things"]), 1)
        self.assertLess(np.linalg.norm(c.middle(clear["things"][0]) - CAN[1:3]), .01)
        self.assertAlmostEqual(max(clear["things"][0].values()), .06, delta=.004)
        self.assertTrue(c.preview(clear, clear["things"])[0])
        block = ("box", .27, -.01, .05, .015, .02, .05, 0.)  # Between the arm and the mug.
        view = seen([CAN, block])
        self.assertEqual(len(view["things"]), 2)
        best, runs = c.preview(view, view["things"])
        self.assertIsNone(best)
        advice = c.advise(view, view["things"])
        self.assertEqual((len(advice["take"]), advice["turn"]), (1, 0.))
        self.assertLess(np.linalg.norm(c.middle(view["things"][advice["take"][0]]) - block[1:3]), .015)
        self.assertRegex(c.say(view, view["things"], advice), r"^请拿走杯子前面约 \d+ cm 处、高约 10 cm 的东西。$")
        pose, left, taken = k.follow(POSE, [CAN, block], view, advice, [3, 3, 4])
        self.assertEqual((pose, left, taken), (POSE, [CAN], 1))
        self.assertEqual(k.advice_of("touched", view, runs)["take"], advice["take"])

    def test_scene_function_is_restored(self):
        plain = c.mug.scene
        with self.assertRaises(ValueError):
            c.capture([350., 5., 45.], [("box", .35, .005, .05, .02, .02, .05, 0.)], [(np.zeros(3), np.zeros(3))] * 2, np.random.default_rng(1))
        self.assertIs(c.mug.scene, plain)

    def test_summary(self):
        ways = {w: dict(steps=["x"], taken=1, turned=0, think_s=1., end="ready", done=w == "ours") for w in k.WAYS}
        out = k.summary([dict(ways=ways, blind=(True, "")), dict(ways={}, ready=(False, "hit"), blind=None), dict(ways={}, unseen="no")])
        self.assertEqual((out["refused"], out["ours"]["done_after_one"], out["said_yes"]), (1, 1, dict(count=2, failed=1, share=.5, upper95=out["said_yes"]["upper95"])))
        self.assertAlmostEqual(k.above(0, 29), 1 - .05 ** (1 / 29), 3)


if __name__ == "__main__":
    unittest.main()
