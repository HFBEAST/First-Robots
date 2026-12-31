import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import numpy as np

from first_robots import mug
from research.protocols import cup_types as ct
from research.protocols import real_mug_chain as chain
from research.protocols import real_mug_console as console

SCENE = mug.scene
COLOUR = dict(turn=[[1, 0, 0], [0, -1, 0], [0, 0, -1]], shift=[0, 200, 600], lens=[1000, 0])      # straight down, 600 mm above (0, 200)
SMALL = dict(photo="a", mug=True, colour=COLOUR, cup="small", x=10., y=304., handle_deg=120., other=False, other_points=0)


class ChainTests(unittest.TestCase):
    def tearDown(self):
        ct.use(ct.REFERENCE)
        mug.scene = SCENE

    def test_photo_and_arm_directions(self):
        np.testing.assert_allclose(chain.to_table(*chain.to_arm(30, 300, 140)), (30, 300, 140))
        x, y, yaw = chain.to_arm(30, 300, 90)
        self.assertGreater(y, chain.to_arm(40, 300, 90)[1])        # further right in the photo is further to the arm's right
        self.assertLess(x, chain.to_arm(30, 310, 90)[0])           # further up in the photo is further from the arm
        self.assertEqual(yaw, 0)                                   # a handle pointing up points away from the arm

    def test_advice_in_the_words_of_the_photo(self):
        self.assertEqual(chain.advice((289.5, -94.7, 87), (335, 25, 45)), "把杯子往左挪约 12 厘米、往上挪约 5 厘米，把手顺时针转约 42°")
        self.assertEqual(chain.advice((380, 30, 350), (380, 30, 15)), "把手逆时针转约 25°")

    def test_a_passing_preview_at_the_edge_is_not_enough(self):
        yes = lambda pose: ("plan", "")
        self.assertTrue(chain.judge((370, 80, 30), yes)["go"])
        for pose, why in (((290, 80, 30), "near"), ((440, 80, 30), "far"), ((370, 170, 30), "side"), ((370, 80, 80), "handle"), ((370, 80, 276), "handle")):
            got = chain.judge(pose, yes)
            self.assertEqual((got["go"], got["why"]), (False, why))
            self.assertIsNone(chain.edge(got["target"]))
        self.assertEqual(chain.judge((370, 80, 30), lambda pose: (None, "tray"))["why"], "tray")
        self.assertIsNone(chain.judge((370, 80, 30), lambda pose: (None, "x"))["target"])       # never advise what does not pass

    def test_advice_leaves_room_for_a_careless_hand(self):
        for (a, b), (lo, hi), off in zip(chain.EASY, chain.SAFE, (chain.HAND[0], chain.HAND[0], chain.HAND[1])):
            self.assertGreaterEqual(a - lo, off)
            self.assertGreaterEqual(hi - b, off)

    def test_the_simulator_agrees(self):
        self.assertTrue(chain.preview(chain.MIDDLE)[0])
        self.assertIsNone(chain.preview((370, 80, 180))[0])
        self.assertEqual(chain.preview((355, -100, 30)), (None, "tray"))


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        """The page's log goes to an empty folder, not beside the real photos."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.log = Path(folder.name) / "page-log.jsonl"
        away = mock.patch.object(console, "REAL", Path(folder.name))
        away.start()
        self.addCleanup(away.stop)

    def look(self, seen, passes=True):
        table, out = console.Table(random.Random(1)), []
        with mock.patch.object(console, "photos", lambda: [dict(name="a", at="")]), mock.patch.object(console, "see", lambda name: seen), \
                mock.patch.object(console, "marked", lambda *a: "jpg"), mock.patch.object(console, "simulated", lambda *a: "jpg"), \
                mock.patch.object(chain, "judge", lambda pose: dict(go=passes, why="near", plan="p", target=None if passes else chain.MIDDLE)):
            table.handle(dict(action="look", photo="a"), out.append)
        return table, out

    def test_what_it_refuses(self):
        for change, word in ((dict(mug=False), "没有认出"), (dict(other=True), "别的东西"), (dict(cup="steel"), "大钢杯"), (dict(handle_deg=None), "把手")):
            table, out = self.look({**SMALL, **change})
            self.assertEqual(out[-1]["status"], "refused")
            self.assertIn(word, out[-1]["message"])
            with self.assertRaisesRegex(ValueError, "不能动手"):
                table.handle(dict(action="confirm", token=table.token), out.append)

    def test_no_motion_without_a_fresh_go_ahead(self):
        table, out = self.look(SMALL, passes=False)
        with self.assertRaisesRegex(ValueError, "不能动手"):
            table.handle(dict(action="confirm", token=table.token), out.append)
        table, out = self.look(SMALL)
        self.assertEqual(out[-1]["status"], "ready")
        for request in (dict(action="confirm", token="old"), dict(action="look", photo="../secret"), dict(action="open")):
            with self.assertRaises(ValueError):
                table.handle(request, out.append)

    def test_every_answer_is_kept_without_pictures_or_tokens(self):
        table, out = self.look(SMALL, passes=False)
        with self.assertRaises(ValueError):
            table.handle(dict(action="confirm", token=table.token), out.append)
        rows = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["action"], r["photo"], r["status"]) for r in rows], [("look", "a", "change"), ("confirm", "a", "error")])
        self.assertEqual(tuple(rows[0]["target"]), chain.MIDDLE)
        self.assertEqual(tuple(rows[0]["pose"]), table.pose)
        self.assertFalse({"token", "simulation"} & set(rows[0]))

    def test_the_simulated_mug_is_not_exactly_where_it_was_seen(self):
        table, _ = self.look(SMALL)
        self.assertGreater(math.dist(table.true[:2], table.pose[:2]), .1)
        self.assertLess(math.dist(table.true[:2], table.pose[:2]), 20)

    def test_same_viewpoint(self):
        lens = console.Lens(COLOUR)
        np.testing.assert_allclose(lens([[0, 200, 0], [60, 200, 0], [0, 260, 0]]), [[639.5, 359.5], [739.5, 359.5], [639.5, 259.5]])
        tilted = dict(COLOUR, turn=[[1, 0, 0], [0, -.6, -.8], [0, .8, -.6]], shift=[0, 480, 360])          # over the origin, 600 mm up, looking ahead
        cam, fovy = console.Lens(tilted).viewpoint()
        np.testing.assert_allclose(cam.lookat, [(800 - chain.BASE[1]) / 1000, chain.BASE[0] / 1000, 0], atol=1e-9)
        self.assertAlmostEqual(cam.distance, 1.)
        self.assertAlmostEqual(cam.azimuth, 0)
        self.assertAlmostEqual(cam.elevation, -math.degrees(math.asin(.6)))
        self.assertAlmostEqual(fovy, 2 * math.degrees(math.atan(.3595)))

    def test_only_complete_photos_are_listed(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(console, "REAL", Path(folder)):
            for name, kinds in (("b", ("ir.npy", "depth.npy", "colour.png")), ("c", ("ir.npy",)), ("empty1", ("ir.npy", "depth.npy", "colour.png"))):
                (Path(folder) / name).mkdir()
                for k in kinds:
                    (Path(folder) / name / f"{name}-{k}").write_bytes(b"x")
            (Path(folder) / "b/b.json").write_text(json.dumps(dict(at="2026-12-31T11:16:34")), encoding="utf-8")
            self.assertEqual(console.photos(), [dict(name="b", at="12-31 11:16")])


if __name__ == "__main__":
    unittest.main()
