"""The learned policy's surroundings, without the network itself: these tests need no PyTorch."""
import importlib.util
import unittest
from unittest.mock import patch

AVAILABLE = all(importlib.util.find_spec(pkg) for pkg in ("mujoco", "numpy"))
if AVAILABLE:
    import mujoco
    import numpy as np
    from research.protocols import act_check as ac, act_demos as ad, act_eyes as ae, act_model as am

POSE = (355., 0., 45.)


@unittest.skipUnless(AVAILABLE, "Requires simulation dependencies")
class ActTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = ad.demo((POSE, "杯身"))

    def play(self, things=(), eyes=False, **options):
        """The recorded commands of one demonstration through rollout()."""
        seen, actions = [], self.demo["action"]

        def act(_q, _row, pictures=None):
            at = am.CHUNK * len(seen)
            seen.append(pictures)
            return actions[np.minimum(np.arange(at, at + am.CHUNK), len(actions) - 1)]
        act.eyes = eyes
        xy = (POSE[0] / 1000, POSE[1] / 1000)
        return am.rollout(act, (xy, POSE[2]), "杯身", (xy, POSE[2]), things, **options), seen

    def test_a_demonstration_replayed_tick_by_tick_ends_in_the_tray(self):
        self.assertIsNone(self.demo["reason"])
        self.assertEqual(self.demo["qpos"].shape, (len(self.demo["action"]), 13))
        r, seen = self.play()
        self.assertTrue(r["ok"], r["reason"])
        self.assertEqual((len(seen), seen[0]), (am.TICKS // am.CHUNK, None))

    def test_a_thing_in_the_way_stops_the_run_and_is_named(self):
        r, _ = self.play((("box", .265, 0., .05, .02, .025, .05, 0.),))
        self.assertEqual((r["ok"], r["reason"], r["touched"]), (False, "contact", ["thing_0"]))

    def test_a_policy_with_eyes_gets_both_pictures_with_colours_and_camera_error(self):
        box = (("box", .43, .15, .03, .02, .025, .03, 0.),)
        _, plain = self.play(box, eyes=True)
        self.assertEqual((plain[0].shape, plain[0].dtype), ((2, 3, *ae.SIZE), np.uint8))
        _, red = self.play(box, eyes=True, colours=[[.9, .1, .1]])
        _, moved = self.play(box, eyes=True, shift=ae.draw_shift(np.random.default_rng(0)))
        self.assertTrue((plain[0] != red[0]).any() and (plain[0] != moved[0]).any())

    def test_camera_error_moves_the_cameras_by_what_was_drawn(self):
        model, _, _ = ae.table()
        home = model.cam_pos.copy(), model.cam_quat.copy()
        shift = ae.draw_shift(np.random.default_rng(1))
        ae.move(model, shift, home)
        for name, (offset, turn) in zip(ae.cameras(), shift):
            k = model.camera(name).id
            np.testing.assert_allclose(model.cam_pos[k] - home[0][k], offset, atol=1e-12)
            between = np.zeros(3)
            mujoco.mju_subQuat(between, model.cam_quat[k], home[1][k])
            self.assertAlmostEqual(float(np.linalg.norm(between)), float(np.linalg.norm(turn)), places=9)

    def test_layouts_are_reproducible_and_never_overlap_the_tray(self):
        self.assertEqual(ad.poses(5, 3), ad.poses(5, 3))
        rows = ac.layouts(8, 11)
        self.assertEqual([r["count"] == 0 for r in rows], [False, False, False, True] * 2)

    def test_the_advice_is_the_smallest_that_passes(self):
        seen, tried = dict(yaw=100., things=[{(0, 0): .1}, {(5, 5): .1}, {(9, 9): .1}]), []

        def runner(good):
            def run(part, turn, things):
                tried.append((turn, len(things), part))
                return good(turn, [min(t)[0] for t in things], part), None
            return lambda *_: run
        self.enterContext(patch.object(ac, "passed_by", lambda *_: {0}))
        with patch.object(ac, "runner", runner(lambda turn, left, part: 5 not in left)):
            self.assertEqual(ac.advise("policy", "x", seen), dict(turn=0., take=[1], part="杯身", only_confusing=1))
        with patch.object(ac, "runner", runner(lambda turn, left, part: abs(turn - 80) <= 6 and 0 not in left and part == "杯把")):
            self.assertEqual(ac.advise("policy", "x", seen), dict(turn=80., take=[0], part="杯把", only_confusing=0))
        with patch.object(ac, "runner", runner(lambda turn, left, part: 5 not in left)):
            self.assertEqual(ac.advise("clear", "x", seen)["take"], [0, 1, 2])
        with patch.object(ac, "runner", runner(lambda *_: False)):
            self.assertIsNone(ac.advise("policy", "x", seen))
        self.assertIn((0., 0, "杯把"), tried)

    def test_limits_compare_the_ways_on_the_same_tables(self):
        def row(planner, touched, clear, policy, hands=(1, 1, 4, 2)):
            """1 finished, 0 failed, None never ran."""
            return dict(ways={w: dict(end="no advice" if v is None else "ran", run=dict(ok=bool(v)), taken=n, turned=0)
                              for w, v, n in zip(ac.WAYS, (planner, touched, clear, policy), hands)})
        got = ac.limits([row(0, None, 1, 1)] * 8 + [dict(unseen="x"), row(1, 1, 1, 1)])
        self.assertEqual([v["met"] for v in got.values()], [True, True, True])
        first, second, third = got.values()
        self.assertEqual((first["only_first"], first["only_second"], second["both"], third["hands_clear"]), (8, 0, 1, 36))
        got = ac.limits([row(0, 1, 1, 0)] * 8 + [row(1, 1, 1, 1)])
        self.assertEqual([v["met"] for v in got.values()], [False, False, False])


if __name__ == "__main__":
    unittest.main()
