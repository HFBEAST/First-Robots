"""What may leave the computer. Needs OpenCV, so it is skipped in the simulator's Python. Run it with the camera's: python -m unittest research.protocols.test_cut_out"""
import importlib.util
import unittest

import numpy as np

HAS_CV = importlib.util.find_spec("cv2") is not None
if HAS_CV:
    import cv2
    from research.camera import cut_out as co

COLOUR = dict(turn=[[1, 0, 0], [0, -.9, -.436], [0, .436, -.9]], shift=[-90, 260, 700], lens=[1000, 0])
PAPER = [(-120, 150, 0), (300, 150, 0), (300, 440, 0), (-120, 440, 0)]              # two A4 sheets side by side, mm
MAT = [(-112, 158, 0), (292, 158, 0), (292, 432, 0), (-112, 432, 0)]
SEEN = dict(cup="small", x=60., y=300., colour=COLOUR)


@unittest.skipUnless(HAS_CV, "OpenCV is only in the camera's Python")
class CutOutTests(unittest.TestCase):
    """A room of coloured noise, two sheets of paper, a mug whose light handle sticks out over the edge of the paper."""

    def scene(self, mug=True, mat=False, paper=True):
        rng = np.random.default_rng(2)
        room = cv2.resize(rng.integers(0, 120, (90, 160, 3), np.uint8), (1280, 720), interpolation=cv2.INTER_NEAREST)
        room[..., 0] //= 3                                                     # brown, as a wooden floor
        at = lambda points: np.round(co.on_photo(points, COLOUR)).astype(np.int32)
        if paper:
            cv2.fillConvexPoly(room, at(PAPER), (205, 200, 200))
        if mat:
            cv2.fillConvexPoly(room, at(MAT), (70, 100, 20))
        self.handle = at([(60, 300, 60)])[0]
        if mug:
            cv2.fillConvexPoly(room, cv2.convexHull(at(co.reach(SEEN, 0))), (150, 150, 150))
        return room

    def test_the_room_is_gone_and_paper_and_mug_are_there(self):
        empty, photo = self.scene(mug=False), self.scene()
        for look in (photo, self.scene(mat=True)):                             # under a mat the outline comes from the empty picture
            picture, told = co.cut(look, empty, SEEN)
            small = cv2.resize(picture, None, fx=1 / co.SCALE, fy=1 / co.SCALE, interpolation=cv2.INTER_AREA)
            away = np.ones(look.shape[:2], bool)
            around = cv2.dilate(co.filled(look.shape[:2], co.on_photo(PAPER, COLOUR)) | co.filled(look.shape[:2], co.on_photo(co.reach(SEEN, 4), COLOUR)), np.ones((9, 9), np.uint8))
            away[around > 0] = False
            box = away[told["top"]:told["top"] + small.shape[0], told["left"]:told["left"] + small.shape[1]]
            self.assertTrue((np.abs(small[box].astype(int) - co.GREY) <= 3).all())
            middle = self.handle - [told["left"], told["top"]]
            self.assertGreater(np.abs(small[middle[1], middle[0]].astype(int) - co.GREY).max(), 15)          # the mug is there

    def test_the_handle_stays_and_a_light_spot_beside_it_goes(self):
        seen = dict(SEEN, y=195.)                                              # at the edge of the paper, the handle over the table
        at = lambda points: np.round(co.on_photo(points, COLOUR)).astype(np.int32)
        empty, photo = self.scene(mug=False), self.scene(mug=False)
        handle, spot = at([(60, 150, 40), (60, 131, 40)]), at([(102, 134, 0)])[0]
        cv2.line(photo, tuple(map(int, handle[0])), tuple(map(int, handle[1])), (190, 200, 205), 16)
        cv2.circle(photo, tuple(map(int, spot)), 6, (230, 230, 230), -1)
        cv2.fillConvexPoly(photo, cv2.convexHull(at(co.reach(seen, 0))), (150, 150, 150))
        sheet = co.filled(photo.shape[:2], co.on_photo(PAPER, COLOUR))
        inside = co.filled(photo.shape[:2], co.on_photo(co.reach(seen, 4), COLOUR))
        for x, y in (handle[1], spot):                                         # both lie beside the paper, where a handle can be
            self.assertEqual((sheet[y, x], inside[y, x]), (0, 255))
        picture, told = co.cut(photo, empty, seen)
        look = lambda p: picture[int((p[1] - told["top"]) * co.SCALE), int((p[0] - told["left"]) * co.SCALE)].astype(int)
        self.assertGreater(np.abs(look(handle[1]) - co.GREY).max(), 40)
        low = int((spot[1] - told["top"]) * co.SCALE)
        self.assertTrue(low >= picture.shape[0] or np.abs(look(spot) - co.GREY).max() <= 3)

    def test_nothing_is_made_when_the_paper_is_not_found(self):
        bare = self.scene(mug=False, paper=False)
        with self.assertRaisesRegex(ValueError, "no paper"):
            co.cut(self.scene(paper=False), bare, SEEN)

    def test_nothing_is_made_when_too_much_would_be_shown(self):
        white = np.full((720, 1280, 3), 210, np.uint8)
        with self.assertRaises(ValueError):
            co.cut(white, white, SEEN)


if __name__ == "__main__":
    unittest.main()
