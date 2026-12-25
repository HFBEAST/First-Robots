"""Painting things over in the policy's pictures. No PyTorch needed."""
import importlib.util
import unittest
from unittest.mock import patch

AVAILABLE = all(importlib.util.find_spec(pkg) for pkg in ("mujoco", "numpy"))
if AVAILABLE:
    import mujoco
    import numpy as np
    from research.protocols import act_check as ac, act_demos as ad, act_erase as er, act_eyes as ae, act_model as am

TOLD = (.355, 0.), 45.
BOX = ("box", .43, .15, .03, .02, .025, .03, 0.)  # Stands clear of the arm, the mug and the tray.
BEHIND = ("box", .20, .0, .05, .02, .025, .05, 0.)  # Between the arm's base and the mug, under the arm.


def pictures(things, colours=None, qpos=None):
    model, data, _ = ae.table(*TOLD, things, colours=colours)
    if qpos is not None:
        data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    eyes = ae.Eyes(model)
    out = eyes(data)
    eyes.close()
    return out, data.qpos.copy()


@unittest.skipUnless(AVAILABLE, "Requires simulation dependencies")
class EraseTests(unittest.TestCase):
    def wiped(self, seen, qpos, things=(BOX,), step=0, **options):
        wipe = er.Wipe(TOLD, things, ad.TRAY, **options)
        self.addCleanup(wipe.close)
        return wipe(seen, qpos, step), np.stack(wipe.look(qpos, step)[0])

    def test_the_thing_is_gone_and_everything_else_is_untouched(self):
        red, qpos = pictures((BOX,), [[.9, .1, .1]])
        empty, _ = pictures(())
        out, masks = self.wiped(red, qpos)
        self.assertTrue(masks.any(axis=(1, 2)).all())
        for v in range(2):
            np.testing.assert_allclose(out[v][:, masks[v]].astype(int), empty[v][:, masks[v]], atol=1)  # The renderer rounds.
            np.testing.assert_array_equal(out[v][:, ~masks[v]], red[v][:, ~masks[v]])
        far = lambda a: np.abs(a.astype(int) - empty).sum()
        self.assertLess(far(out), .1 * far(red))

    def test_the_arm_in_front_of_a_thing_stays(self):
        _, qpos = pictures((BEHIND,))
        reach = qpos.copy()
        reach[:6] = ad.demo(((355., 0., 45.), "杯身"))["qpos"][100, :6]
        seen, _ = pictures((BEHIND,), [[.9, .1, .1]], reach)
        empty, _ = pictures((), None, reach)
        out, masks = self.wiped(seen, reach, (BEHIND,))
        self.assertTrue(masks.any())
        for v in range(2):
            np.testing.assert_allclose(out[v][:, masks[v]].astype(int), empty[v][:, masks[v]], atol=1)  # The renderer rounds.

    def test_the_mug_is_painted_where_the_preview_had_it(self):
        _, qpos = pictures((BOX,))
        lifted = qpos.copy()
        lifted[8] += .05
        wipe = er.Wipe(TOLD, (BOX,), ad.TRAY, path=np.stack([qpos, lifted]))
        self.addCleanup(wipe.close)
        for step in (0, 1, 99):  # After its end the last moment of the preview counts.
            wipe.look(qpos, step)
            np.testing.assert_allclose(wipe.data.qpos[6:], (qpos if step == 0 else lifted)[6:])
            np.testing.assert_allclose(wipe.data.qpos[:6], qpos[:6])

    def test_a_mask_grows_by_whole_pixels(self):
        one = np.zeros((9, 9), bool)
        one[4, 4] = one[0, 0] = True
        big = er.grown(one, 2)
        self.assertEqual((big[4].sum(), big[:, 4].sum(), big[0].sum()), (5, 5, 3))
        self.assertEqual(one.sum(), 2)

    def test_an_erased_thing_still_stops_the_arm(self):
        demo, seen = ad.demo(((355., 0., 45.), "杯身")), []

        def act(_q, _row, picture):
            at = am.CHUNK * len(seen)
            seen.append(picture)
            return demo["action"][np.minimum(np.arange(at, at + am.CHUNK), len(demo["action"]) - 1)]
        act.eyes = True
        thing = (("box", .265, 0., .05, .02, .025, .05, 0.),)
        r = am.rollout(act, TOLD, "杯身", TOLD, thing, wipe=er.Wipe(TOLD, thing, ad.TRAY))
        self.assertEqual((r["ok"], r["touched"]), (False, ["thing_0"]))
        plain, _ = pictures(())
        self.assertLess(np.abs(seen[0].astype(int) - plain).mean(), 1.)

    def test_erasing_and_plain_previews_are_kept_apart_and_shared_on_an_empty_table(self):
        seen, calls = dict(yaw=0., center_xy_m=TOLD[0], tray_xy_m=ad.TRAY), []

        def rollout(*_a, wipe=None, **_k):
            calls.append(wipe)
            return dict(ok=True, trace=dict(qpos=np.zeros((1, 13))))
        thing = {(40, 15): .05}
        with patch.object(am, "rollout", rollout), patch.object(am, "policy", lambda _: None), patch.object(er, "Wipe", lambda *a: a):
            for way in ("policy", "erased", "erased_every"):
                ac.runner(way, "x", seen)("杯身", 0., [thing])
            self.assertEqual([w is None for w in calls], [True] * ac.VARIANTS + [False] * ac.VARIANTS)
            self.assertEqual([w[3] is None for w in calls[ac.VARIANTS:]], [True] + [False] * (ac.VARIANTS - 1))
            for way in ("policy", "erased_every"):
                ac.runner(way, "x", seen)("杯身", 0., [])
            self.assertEqual(len(calls), 3 * ac.VARIANTS)

    def test_limits_count_people_failures_and_trust(self):
        def row(mine, before, blind, planner=(1, 1), hands=(1, 4)):
            """1 finished, 0 failed, None never ran. `planner`: with and without erasing."""
            log = lambda v, n=0: dict(dict(end="no advice") if v is None else dict(end="ran", run=dict(ok=bool(v))), taken=n, turned=0)
            return dict(erased_blind=dict(ok=bool(blind)), ways=dict(erased_every=log(mine, hands[0]), policy=log(before, hands[1]),
                                                                      erased_planner=log(planner[0]), planner=log(planner[1])))
        got = er.limits([row(1, 1, 0, (1, 0))] * 9 + [row(0, 1, 1), dict(unseen="x")])
        self.assertEqual([v["met"] for v in got.values()], [False, True, True, True])  # One of ten lost is more than 5 %.
        one, two, three, four = got.values()
        self.assertEqual((one["hands"], one["hands_before"], two["only_other"], two["only_mine"], three["said_yes"], four["failed_other"]), (10, 40, 9, 1, 10, 9))
        got = er.limits([row(1, None, 1, hands=(3, 4))] * 7 + [row(0, 1, 1, hands=(3, 4)), row(None, None, 0, (0, 1), (3, 4))])
        self.assertEqual([v["met"] for v in got.values()], [True, False, False, False])
        crude = [dict(ways=dict(erased_every=dict(end="no advice"), erased_planner=dict(end="ran", run=dict(ok=False))))] * 6
        self.assertTrue(er.limits(crude, crude=True)["previewing_the_policy_notices_a_bad_filling"]["met"])


if __name__ == "__main__":
    unittest.main()
