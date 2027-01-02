"""Needs OpenCV, so it is skipped in the simulator's Python. Run it with the camera's: python -m unittest research.protocols.test_see_mug"""
import importlib.util
import unittest

import numpy as np

HAS_CV = importlib.util.find_spec("cv2") is not None
if HAS_CV:
    from research.camera import see_mug as sm

# Camera 600 mm above the origin, looking 25 degrees away from straight down.
A = np.radians(25)
FRAME_AXES = np.array([1., 0, 0]), np.array([0, -np.cos(A), np.sin(A)]), np.array([0, -np.sin(A), -np.cos(A)])


@unittest.skipUnless(HAS_CV, "OpenCV is only in the camera's Python")
class SeeMugTests(unittest.TestCase):
    def setUp(self):
        self.frame = (-600 * FRAME_AXES[2], *FRAME_AXES)

    def wall(self, x, y, r, h, extra=()):
        """Points on the side of a mug that faces the camera, as uneven as in the photos. A perfect wall would leave many places tied."""
        rng = np.random.default_rng(0)
        to_camera = np.arctan2(-y, -x)
        t, z = to_camera + rng.uniform(-1.2, 1.2, 4000), rng.uniform(15, h - 3, 4000)
        r = r + rng.normal(0, .9, 4000)
        W = np.stack([x + r * np.cos(t), y + r * np.sin(t), z], -1)
        W = np.vstack([W, *extra])[None]
        return np.ones(W.shape[:2]), W

    def test_place_after_the_fixed_correction(self):
        z, W = self.wall(60., 300., 39., 87.)
        got = sm.fit("small", z, W, self.frame)
        self.assertTrue(got["mug"])
        true = np.array([60., 300.])
        np.testing.assert_allclose([got["x"], got["y"]], true - sm.FIXED * true / np.linalg.norm(true), atol=1.)

    def test_the_wrong_size_does_not_fit(self):
        z, W = self.wall(60., 300., 39., 87.)
        self.assertFalse(sm.fit("steel", z, W, self.frame)["mug"])
        z, W = self.wall(60., 300., 47.5, 135.)
        self.assertTrue(sm.fit("steel", z, W, self.frame)["mug"])
        self.assertFalse(sm.fit("small", z, W, self.frame)["mug"])

    def test_other_things_only_count_in_the_working_area(self):
        thing = lambda x: np.tile([x, 300., 60.], (500, 1))
        work = (-80, 290, 184, 394)
        for x, count in ((200., 500), (400., 0), (70., 0)):
            z, W = self.wall(60., 300., 39., 87., [thing(x)])
            self.assertEqual(len(sm.others("small", 60., 300., z, W, work)), count)

    def picture(self, inside, high, measured=True):
        """(depth, points, depth of the empty table) with one upright thing: `inside` says which places of the table it stands on."""
        c, ex, ey, n = self.frame
        far = (c @ n) / (sm.RAY @ n)
        q = sm.RAY * far[..., None] - c
        W, hit = np.stack([q @ ex, q @ ey, 0 * far], -1), np.zeros(far.shape, bool)
        for h in np.arange(high, 0, -1.):                          # a ray comes from above: the highest place where it is inside is the one that is seen
            t = ((c + h * n) @ n) / (sm.RAY @ n)
            q = sm.RAY * t[..., None] - c
            x, y = q @ ex, q @ ey
            new = ~hit & (t > 0) & inside(x, y)
            W[new], hit = np.stack([x, y, h + 0 * x], -1)[new], hit | new
        z = np.where(hit & ((W[..., 2] > high - 15) | (not measured)), 0, far)      # no match near its top edge, as with the two mugs, or none at all
        cut = np.s_[sm.Y0:sm.Y1, sm.X0:sm.X1]
        return z[cut].astype(np.float32), W[cut], far.astype(np.float32)

    def test_a_thing_gets_its_floor_plan_and_its_height(self):
        for inside, high, kind, sides in ((lambda x, y: np.hypot(x + 60, y - 290) < 40, 100, "can", (40, 40)), (lambda x, y: (abs(x + 60) < 60) & (abs(y - 280) < 30), 60, "box", (60, 30))):
            z, W, empty = self.picture(inside, high)
            (t,) = sm.patches("small", 150., 300., 90., z, W, self.frame, empty)
            self.assertEqual(t["kind"], kind)
            self.assertAlmostEqual(t["high"], high, delta=8)
            at = -60, 290 if kind == "can" else 280
            self.assertLess(np.hypot(t["x"] - at[0], t["y"] - at[1]), 14, t)                     # its back is not seen: rather too far back than too short
            for got, true in zip(sorted((t["a"], t["b"])), sorted(sides)):
                self.assertTrue(-3 < got - true < 16, t)

    def test_a_thing_without_depth_has_no_height_and_an_unchanged_place_is_no_thing(self):
        z, W, empty = self.picture(lambda x, y: np.hypot(x + 60, y - 290) < 30, 60, measured=False)
        (t,) = sm.patches("small", 150., 300., 90., z, W, self.frame, empty)
        self.assertIsNone(t["high"])
        self.assertEqual(sm.patches("small", 150., 300., 90., z, W, self.frame, empty, np.zeros(empty.shape)), [])
        self.assertEqual(sm.patches("small", -60., 290., None, z, W, self.frame, empty), [])           # what the mug hides is the mug's

    def test_a_moved_camera_is_noticed(self):
        self.assertEqual(sm.moved(self.frame, self.frame), (0., 0.))
        b = np.radians(29)
        axes = np.array([1., 0, 0]), np.array([0, -np.cos(b), np.sin(b)]), np.array([0, -np.sin(b), -np.cos(b)])
        self.assertEqual(sm.moved((-612 * axes[2], *axes), self.frame), (4., 12.))

    def test_bare_table_things_and_the_edge(self):
        c, _, _, n = self.frame
        z = (c @ n) / (sm.RAY @ n)
        box = (0., 100., 200., 300.)
        self.assertEqual(sm.areas(z, self.frame, [box]), [dict(bare=1., off=0.)])
        u, _ = sm.project(np.array([[50., 250., 0.]]), self.frame)
        gone, low = z.copy(), z.copy()
        gone[:, int(u[0]):], low[:, int(u[0]):] = 0, 1200
        thing, edge = sm.areas(gone, self.frame, [box])[0], sm.areas(low, self.frame, [box])[0]
        self.assertAlmostEqual(thing["bare"], .5, delta=.06)
        self.assertEqual(thing["off"], 0.)
        self.assertAlmostEqual(edge["off"], .5, delta=.06)
        self.assertGreater(sm.areas(z, self.frame, [(500., 900., 200., 300.)])[0]["off"], .9)

    def test_a_strip_beside_visible_table_is_no_handle(self):
        """A long strip on one side, as at the edge of a mat, and a small handle on another."""
        def slab(a):
            m = np.zeros((200, 200), np.uint8)
            p = [100 + 30 * np.cos(np.radians(a)), 100 + 30 * np.sin(np.radians(a))]
            cv = sm.cv2.circle(m, (int(round(p[0])), int(round(p[1]))), 10, 1, -1)
            return cv
        strip = np.zeros((200, 200), np.uint8)
        strip[40:160, 64:72] = 1
        real = slab(90)
        left = (strip | real).astype(bool)
        a, cover = sm.direction(slab, [strip, real], left, ~left)
        self.assertAlmostEqual(a, 90, delta=3)
        self.assertGreater(cover, .8)
        self.assertIsNone(sm.direction(slab, [strip], strip.astype(bool), strip == 0)[0])

    def test_projection_matches_the_rays(self):
        u, v = sm.project(np.array([[30., 250., 0.]]), self.frame)
        ray = np.array([(u[0] - 319.5) / sm.F, (v[0] - 239.5) / sm.F, 1.])
        c, ex, ey, n = self.frame
        hit = ray * (c @ n) / (ray @ n) - c
        np.testing.assert_allclose([hit @ ex, hit @ ey, hit @ n], [30, 250, 0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
