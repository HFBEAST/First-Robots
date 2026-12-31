"""Only the paper and the mug from a colour photo; everything else is painted grey. The only form in which a photo may leave this computer.

    python cut_out.py PHOTO_FOLDER EMPTY_TABLE_FOLDER OUT.png < the JSON that see_mug.py printed for this photo
Decision PD-20261231-40: nothing but the paper and the mug, the room cut away. Runs in the camera's own Python.
1. The paper is the large bright area without colour or pattern. When a mat covers it, its outline comes from the picture of the empty table.
2. Outside the paper the mug is kept, and of the rest only what is light, differs from the empty table and lies where the handle can be: the
   handles of both mugs are light, the chair and the bag beside the table are dark. It must also hang on the mug: on 31 December 2026 a few
   spots of light on the wooden table passed the first three tests and were sent.
Prints JSON: left, top and scale (photo px = picture px / scale + left, top), and share, the part of the photo that is still to be seen.
No paper found, or too much of the photo left: an error, and no picture.
"""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

CUPS = {"small": (39., 87., 40.), "steel": (47.5, 135., 40.)}
GREY, SCALE = 128, 1.5
SHEET = 15000                                   # px, least size of a sheet
LEAST, MOST = .12, .45                          # share of the photo that paper and mug may take; nine photos: see the report


def on_photo(points, colour):
    q = np.asarray(points, float) @ np.array(colour["turn"]).T + np.array(colour["shift"])
    q = q[:, :2] / q[:, 2:]
    f, bend = colour["lens"]
    return q * (1 + bend * (q ** 2).sum(1, keepdims=True)) * f + [639.5, 359.5]


def filled(shape, points):
    out = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(out, cv2.convexHull(np.round(points).astype(np.int32)), 255)
    return out


def paper(photo, seen):
    """Outline of the paper, or None when less than two thirds of it can be seen as such."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(photo, (5, 5), 0), cv2.COLOR_BGR2HSV)
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32)
    table = filled(photo.shape[:2], on_photo([(x, y, 0) for x in (-120, 310) for y in (150, 440)], seen["colour"]))
    inside = hsv[table > 0]
    white = inside[inside[:, 1] < 60][:, 2]
    if len(white) < 2000:
        return None
    wood = cv2.GaussianBlur((grey - cv2.GaussianBlur(grey, (0, 0), 4)) ** 2, (0, 0), 6) ** .5          # grain: about 2 on paper, 9 and more on wood
    mask = ((hsv[..., 1] < 60) & (hsv[..., 2] > .72 * np.percentile(white, 60)) & (wood < 6)).astype(np.uint8)
    n, label, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)))
    keep = [i for i in range(1, n) if stats[i, 4] > SHEET and ((label == i) & (table > 0)).sum() > .6 * stats[i, 4]]
    if not keep:
        return None
    mask = cv2.dilate(np.isin(label, keep).astype(np.uint8), np.ones((9, 9), np.uint8))                # the grain test eats into the edge
    y, x = np.nonzero(mask)
    sheet = filled(photo.shape[:2], np.c_[x, y])
    return cv2.erode(sheet, np.ones((7, 7), np.uint8)) if (mask > 0).sum() > .66 * (sheet > 0).sum() else None


def flat_map(photo, empty):
    """The empty picture laid over the photo: the camera may have turned a little in between. None if the two cannot be matched."""
    grey = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in (empty, photo)]
    orb = cv2.ORB_create(4000)
    (ka, da), (kb, db) = (orb.detectAndCompute(g, None) for g in grey)
    pairs = [] if da is None or db is None else cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(pairs) < 30:
        return None
    return cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in pairs]), np.float32([kb[m.trainIdx].pt for m in pairs]), cv2.RANSAC, 3)[0]


def changed(photo, empty, turn):
    """Light things that are not in the empty picture."""
    same = cv2.warpPerspective(empty, turn, photo.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
    off = np.abs(cv2.GaussianBlur(photo, (5, 5), 0).astype(int) - cv2.GaussianBlur(same, (5, 5), 0)).max(2)
    return cv2.morphologyEx(((off > 40) & (photo.min(2) > 95)).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def reach(seen, grow):
    """All of the photo that the mug can cover, its handle pointing any way."""
    r, h, handle = CUPS[seen["cup"]]
    t = np.linspace(0, 2 * np.pi, 48)
    ring = lambda q, z: np.c_[seen["x"] + q * np.cos(t), seen["y"] + q * np.sin(t), 0 * t + z]
    return np.r_[ring(r + handle + grow, 8), ring(r + handle + grow, h)] if grow else np.r_[ring(r, 0), ring(r, h)]


def joined(pieces, body):
    """The pieces that hang on the mug, as its handle does. A light spot on the table beside it does not. Up to 10 px may be missing in between:
    a light handle does not show against the white edge of the paper. If more is missing, the end of the handle is lost, not its direction."""
    _, label = cv2.connectedComponents(cv2.dilate(pieces | body, np.ones((11, 11), np.uint8)))
    return np.where(np.isin(label, np.unique(label[body > 0])), pieces, 0).astype(np.uint8)


def cut(photo, empty, seen):
    sheet, turn, size = paper(photo, seen), flat_map(photo, empty), photo.shape[:2]
    if sheet is None and turn is not None:
        sheet = paper(empty, seen)
        sheet = None if sheet is None else cv2.warpPerspective(sheet, turn, size[::-1], flags=cv2.INTER_NEAREST)
    if sheet is None:
        raise ValueError("no paper found")
    body = filled(size, on_photo(reach(seen, 0), seen["colour"]))
    keep = sheet | body
    if turn is not None:
        keep |= joined(filled(size, on_photo(reach(seen, 4), seen["colour"])) & changed(photo, empty, turn), body)
    share = float((keep > 0).mean())
    if not LEAST < share < MOST:
        raise ValueError(f"paper and mug take {share:.0%} of the photo, not between {LEAST:.0%} and {MOST:.0%}")
    out = np.where(keep[..., None] > 0, photo, GREY).astype(np.uint8)
    y, x = np.nonzero(keep)
    left, top, right, low = max(x.min() - 8, 0), max(y.min() - 8, 0), x.max() + 9, y.max() + 9
    return cv2.resize(out[top:low, left:right], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC), dict(left=int(left), top=int(top), scale=SCALE, share=round(share, 3))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    cv2.setRNGSeed(1)
    look, empty, out = map(Path, sys.argv[1:4])
    read = lambda p: cv2.imread(str(p / f"{p.name}-colour.png"))
    picture, told = cut(read(look), read(empty), json.load(sys.stdin))
    out.write_bytes(cv2.imencode(".png", picture)[1].tobytes())
    print(json.dumps(dict(told, width=picture.shape[1], height=picture.shape[0])))
