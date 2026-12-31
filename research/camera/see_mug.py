"""One photo of the real table in, the mug's place out: which of the two known mugs, where, and where its handle points.

Runs in the camera's own Python (needs OpenCV), so the simulation side starts it as a program and reads the JSON it prints:
    python see_mug.py PHOTO_FOLDER EMPTY_TABLE_FOLDER X0 X1 Y0 Y1
    python see_mug.py --empty EMPTY_TABLE_FOLDER X0 X1 Y0 Y1 [X0 X1 Y0 Y1 ...]      (may this picture serve as the empty table?)
X0 to Y1 is the part of the table that the arm uses; only there are other things looked for. Table frame in mm and degrees: origin straight below the depth camera, x to the right of the picture, y away from the camera.

How it works, and where each part was checked (research/reports/20261227-real-camera-first-picture.md):
1. The camera's own depth leaves the mug wall nearly empty, so the infrared dots are matched once more against a picture of the
   empty table, with windows that may lean (Bleyer et al. 2011).
2. A circle of the known radius is fitted to the wall that faces the camera. Both mugs are tried; the wrong size does not fit.
3. The place is moved a fixed 4.2 mm back towards the camera, the mean error of three pictures checked by colour.
4. The handle is found by the table it hides, which needs no depth on the handle. Where bare table is seen there is no handle: on 31
   December the edge of a green mat was taken for a handle, because only the largest hidden patch was looked at. No answer if no patch fits.
   The dots only depend on the camera's height and tilt over the table, so those two are compared with the empty picture every time.
   Sliding the camera or the paper sideways does no harm to this step.
5. Many points above the working area that are not the mug mean that something else stands there. Low or small things are missed.
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import cv2
import numpy as np

CUPS = {"small": (39., 87., 40.), "steel": (47.5, 135., 40.)}     # radius, height, handle reach in mm, measured by the owner
FIXED = 4.2                                                       # mm, wall seen too far away
WIDE, HIGH = 640, 480
F = 320 / np.tan(np.radians(58.59 / 2))
V, U = np.mgrid[:HIGH, :WIDE]
RAY = np.stack([(U - 319.5) / F, (V - 239.5) / F, np.ones((HIGH, WIDE))], -1)
Y0, Y1, X0, X1 = 100, 370, 120, 540                               # the part of the picture that is matched
CROWD = 400                                                       # three photos of the mug alone: 21 to 102, one with a paper roll: 3932
COVER = .3                                                        # least fit of a handle to what is hidden; right answers so far .36 to .84, a wrong one .16
NEAR, FAR, ROWS, LIMIT = -32, 4, 9, .55                           # shift range in px, rows between depth and infrared, least match
# The colour camera seen from the depth camera, fixed in the housing: from push1, checked on small0 and cup2.
RIG_R = np.array([[0.999907, 0.011566, -0.007245], [-0.011528, 0.99992, 0.005201], [0.007304, -0.005117, 0.99996]])
RIG_T = np.array([-17.98, -4.58, 17.5])
LENS = (1011.887, .1722)                                          # focal length in px and bend, 1280 x 720


def infrared(folder):
    return np.load(folder / f"{folder.name}-ir.npy", mmap_mode="r")[:, :, ::-1].astype(np.float32).mean(0)


def depth(folder):
    z = np.load(folder / f"{folder.name}-depth.npy")[:, :, ::-1].astype(np.float32)
    z[z == 0] = np.nan
    with np.errstate(all="ignore"):
        return np.roll(np.nan_to_num(np.nanmedian(z, 0)), -ROWS, 0)


def match(job):
    """One share of the leaning directions: best match and its shift for every point."""
    look, empty, share, shares = job
    cv2.setNumThreads(1)
    right, left = infrared(empty), infrared(look)[Y0:Y1, X0:X1]
    h, w = Y1 - Y0, X1 - X0
    yy, xx = np.mgrid[Y0:Y1, X0:X1].astype(np.float32)
    mean = lambda g: cv2.boxFilter(g, -1, (15, 15))
    ma = mean(left)
    va = mean(left * left) - ma * ma
    best, shift = np.full((h, w), -1, np.float32), np.zeros((h, w), np.float32)
    for ky in np.arange(-.4, .41, .1)[share::shares]:
        for kx in (-.3, -.15, 0, .15, .3):
            tilt = ky * (yy - (Y0 + Y1) / 2) + kx * (xx - (X0 + X1) / 2)
            reach = abs(ky) * h / 2 + abs(kx) * w / 2
            for s in np.arange(NEAR - reach, FAR + reach + .1, .5):
                t = s + tilt
                ok = (t >= NEAR) & (t <= FAR)
                rows = np.nonzero(ok.any(1))[0]
                if len(rows) < 5:
                    continue
                a, b = max(rows[0] - 8, 0), min(rows[-1] + 9, h)
                B = cv2.remap(right, (xx + t)[a:b].astype(np.float32), yy[a:b], cv2.INTER_LINEAR)
                mb = mean(B)
                c = (mean(left[a:b] * B) - ma[a:b] * mb) / np.sqrt(np.maximum(va[a:b] * (mean(B * B) - mb * mb), 1))
                m = ok[a:b] & (c > best[a:b])
                best[a:b][m], shift[a:b][m] = c[m], t[a:b][m]
    return best, shift


def plane(z):
    """The table: centre of its points and the normal towards the camera."""
    rng = np.random.default_rng(0)
    part = np.zeros_like(z, bool)
    part[60:440, 80:560] = True
    at = np.flatnonzero(part & (z > 0))
    if len(at) < 3000:
        raise ValueError("no table in the picture")
    P = (RAY * z[..., None]).reshape(-1, 3)
    Q, best, most = P[rng.choice(at, 2500)], None, 0
    for _ in range(150):
        a, b, c = Q[rng.choice(len(Q), 3, False)]
        n = np.cross(b - a, c - a)
        size = np.linalg.norm(n)
        if size < 2e3:
            continue
        near = abs((Q - a) @ (n / size)) < 6
        if near.sum() > most:
            best, most = near, near.sum()
    if most < 500:
        raise ValueError("no table in the picture")
    for _ in range(3):
        mid = Q[best].mean(0)
        n = np.linalg.svd(Q[best] - mid, full_matrices=False)[2][2]
        best = abs((Q - mid) @ n) < 6
    Q = P[(z > 0).ravel() & (abs((P - mid) @ n) < 12)]
    for limit in (8, 4, 3):
        mid = Q.mean(0)
        n = np.linalg.svd(Q - mid, full_matrices=False)[2][2]
        n = n if n @ mid < 0 else -n
        Q = Q[abs((Q - mid) @ n) < limit]
    c = n * (n @ mid)
    ex = np.array([1., 0, 0]) - n[0] * n
    ex /= np.linalg.norm(ex)
    return c, ex, np.cross(n, ex), n


def project(p, frame):
    c, ex, ey, n = frame
    q = c + p[..., 0:1] * ex + p[..., 1:2] * ey + p[..., 2:3] * n
    return q[..., 0] / q[..., 2] * F + 319.5, q[..., 1] / q[..., 2] * F + 239.5


def colour(frame):
    """Table frame to the colour camera."""
    c, ex, ey, n = frame
    return dict(turn=(RIG_R @ np.stack([ex, ey, n], 1)).round(6).tolist(), shift=(RIG_R @ c + RIG_T).round(3).tolist(), lens=LENS)


def moved(frame, before):
    """How far the camera has turned (degrees) and risen (mm) over the table since the empty picture."""
    return (round(float(np.degrees(np.arccos(min(1., frame[3] @ before[3])))), 2), round(float(before[0] @ before[3] - frame[0] @ frame[3]), 1))


def areas(z, frame, boxes):
    """For every rectangle on the table: the share that is bare table, and the share that lies off the table or outside the picture."""
    c, _, _, n = frame
    out = []
    for x0, x1, y0, y1 in boxes:
        g = np.stack(np.meshgrid(np.arange(x0, x1 + 1, 5.), np.arange(y0, y1 + 1, 5.)), -1).reshape(-1, 2)
        u, v = (np.round(q).astype(int) for q in project(np.c_[g, np.zeros(len(g))], frame))
        seen = (u >= 0) & (u < WIDE) & (v >= 0) & (v < HIGH)
        u, v = u.clip(0, WIDE - 1), v.clip(0, HIGH - 1)
        d = z[v, u]
        h = (RAY[v, u] * d[:, None] - c) @ n
        out.append(dict(bare=round(float((seen & (d > 0) & (abs(h) < 8)).mean()), 3), off=round(float((~seen | (d > 0) & (h < -20)).mean()), 3)))
    return out


def surface(look, empty, pool=None):
    """Points of everything the match could place, in the table frame."""
    jobs = [(look, empty, i, 3) for i in range(3)]
    parts = list(pool.map(match, jobs)) if pool else [match(j) for j in jobs]
    b, s = np.stack([p[0] for p in parts]), np.stack([p[1] for p in parts])
    w = b.argmax(0)[None]
    best, shift = b.max(0), np.take_along_axis(s, w, 0)[0]
    then = depth(empty)                                           # only says how far each dot was when the table was empty
    frame = plane(depth(look))                                    # the table itself comes from the new picture
    yy, xx = np.mgrid[Y0:Y1, X0:X1].astype(np.float32)
    z0 = cv2.remap(then, (xx + shift).astype(np.float32), yy, cv2.INTER_NEAREST)
    z = np.where((best > LIMIT) & (z0 > 0), F * 75 / (F * 75 / np.maximum(z0, 1) - shift), 0)
    c, ex, ey, n = frame
    return z, np.stack([(RAY[Y0:Y1, X0:X1] * z[..., None] - c) @ q for q in (ex, ey, n)], -1), frame


def fit(cup, z, W, frame):
    """Place of one known mug, and whether the points really look like it. Limits fixed on 30 December, before further pictures."""
    R, H, _ = CUPS[cup]
    tall, on = H / 135, z > 0
    p = W[on & (W[..., 2] > 12) & (W[..., 2] < H + 8)]
    if len(p) < 200:
        return dict(mug=False)
    cx, cy = -frame[0] @ frame[1], -frame[0] @ frame[2]

    def parts(x, y):
        dx, dy = p[:, 0] - x, p[:, 1] - y
        return np.hypot(dx, dy), dx * (cx - x) + dy * (cy - y) > 0

    def score(x, y, tol):                                         # hollow mug: points inside or on the far side count against it
        e, front = parts(x, y)
        return ((abs(e - R) < tol) & front).sum() - (e < R - 8).sum() - ((abs(e - R) <= 8) & ~front).sum()

    lo, hi = p.min(0), p.max(0)
    _, x, y = max((score(u, v, 3), u, v) for u in np.arange(lo[0] - 20, hi[0] + 21, 4.) for v in np.arange(lo[1] - 20, hi[1] + 61, 4.))
    _, x, y = max((score(u, v, 2), u, v) for u in np.arange(x - 5, x + 5.1, .5) for v in np.arange(y - 5, y + 5.1, .5))
    e, front = parts(x, y)
    near = (abs(e - R) < 4) & front
    q = W[on]
    over = np.hypot(q[:, 0] - x, q[:, 1] - y)
    higher = ((q[:, 2] > H + 12) & (q[:, 2] < H + 80) & (over < R + 12)).sum()
    wall, inside = near.sum(), (e < R - 8).sum() + ((abs(e - R) <= 8) & ~front).sum()
    ok = (higher <= .15 * wall and wall >= 600 * tall and np.median(abs(e[near] - R)) <= 1.2
          and np.percentile(p[near][:, 2], 98) >= 100 * tall and inside <= .1 * wall)
    v = np.array([x - cx, y - cy])
    x, y = [x, y] - FIXED * v / np.linalg.norm(v)
    return dict(mug=bool(ok), x=float(x), y=float(y), wall=int(wall))


def hull(points):
    m = np.zeros((HIGH, WIDE), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(points.round().astype(np.int32)), 1)
    return m


def handle(cup, x, y, look, empty, z, W, frame):
    """(direction, how well a handle there covers what is hidden) or (None, 0)."""
    R, H, out = CUPS[cup]
    s = cv2.GaussianBlur(np.minimum(infrared(look), 700), (0, 0), 2.5)
    whole, up = np.zeros((HIGH, WIDE)), np.full((HIGH, WIDE), np.nan)
    whole[Y0:Y1, X0:X1], up[Y0:Y1, X0:X1] = z, W[..., 2]
    table = (whole > 0) & (abs(up) < 12)
    t = np.linspace(0, 2 * np.pi, 90)
    body = np.zeros((HIGH, WIDE), np.uint8)
    for h in np.linspace(0, H, 12):
        u, v = project(np.stack([x + (R + 3) * np.cos(t), y + (R + 3) * np.sin(t), 0 * t + h], -1), frame)
        cv2.fillConvexPoly(body, np.stack([u, v], -1).round().astype(np.int32), 1)
    c, ex, ey, n = frame
    X = RAY * ((c @ n + .55 * H) / (RAY @ n))[..., None] - c
    X = np.stack([X @ ex, X @ ey], -1) - [x, y]
    r = np.hypot(X[..., 0], X[..., 1])
    paper = np.median(s[table & (r < R + 90)])
    known = cv2.dilate((depth(empty) > 900).astype(np.uint8), np.ones((9, 25), np.uint8)) == 0      # not beyond the table's edge
    left = (r < R + out + 8) & (body == 0) & ~table & known & (s > .6 * paper)
    left[:Y0], left[Y1:] = 0, 0
    count, label = cv2.connectedComponents(cv2.morphologyEx(left.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))[:2]
    patches = [hull(np.argwhere(label == i)[:, ::-1].astype(np.float32)) * (body == 0) for i in range(1, count)
               if (label == i).sum() >= 60 and np.percentile(np.hypot(*X[label == i].T), 95) - R > .5 * out]

    def slab(a):                                                  # upright, 15 mm thick, where the handle would be seen
        q, w, h = np.meshgrid([R, R + out], [-7.5, 7.5], [.2 * H, .88 * H])
        ca, sa = np.cos(np.radians(a)), np.sin(np.radians(a))
        u, v = project(np.stack([x + q * ca - w * sa, y + q * sa + w * ca, h], -1).reshape(-1, 3), frame)
        return hull(np.stack([u, v], -1)) * (body == 0)

    return direction(slab, patches, left, table)


def direction(slab, patches, left, table):
    """The direction whose handle fits one hidden patch best, among those where less bare table is seen than hidden. (None, best fit) if poor."""
    best, coarse = (0., None), {a: slab(a) for a in range(-180, 180, 6)}
    free = {a: (m & table).sum() < (m & left).sum() for a, m in coarse.items()}
    for hidden in patches:
        cover = lambda m: (m & hidden).sum() / max((m | hidden).sum(), 1)
        a = max(coarse, key=lambda t: cover(coarse[t]))
        if free[a]:
            a = max(np.arange(a - 6, a + 6.1, 1.), key=lambda t: cover(slab(t)))
            best = max(best, (float(cover(slab(a))), float(a)))
    return (best[1] if best[0] >= COVER else None), best[0]


def others(cup, x, y, z, W, work):
    """Points well above the working area and away from the mug and its handle: something else stands there."""
    R, _, out = CUPS[cup]
    q = W[(z > 0) & (W[..., 2] > 20) & (W[..., 2] < 250)]
    q = q[(q[:, 0] > work[0]) & (q[:, 0] < work[1]) & (q[:, 1] > work[2]) & (q[:, 1] < work[3])]
    return q[np.hypot(q[:, 0] - x, q[:, 1] - y) > R + out + 15]


def see(look, empty, work, pool=None):
    z, W, frame = surface(look, empty, pool)
    c, n = frame[0], frame[3]
    fits = {cup: fit(cup, z, W, frame) for cup in CUPS}
    named = [cup for cup in CUPS if fits[cup]["mug"]]
    turned, raised = moved(frame, plane(depth(empty)))
    out = dict(photo=look.name, empty=empty.name, mug=len(named) == 1, camera_height_mm=round(float(-c @ n), 1), turned_deg=turned, raised_mm=raised,
               colour=colour(frame))
    if len(named) != 1:
        return out
    cup = named[0]
    x, y = fits[cup]["x"], fits[cup]["y"]
    a, cover = handle(cup, x, y, look, empty, z, W, frame)
    rest = others(cup, x, y, z, W, work)
    return dict(out, cup=cup, x=round(x, 1), y=round(y, 1), handle_deg=a, handle_cover=round(cover, 2), other_points=len(rest), other=len(rest) > CROWD)


if __name__ == "__main__":
    if sys.platform == "win32":                                   # keep off the faulty core of this machine
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype, k.SetProcessAffinityMask.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t]
        k.SetProcessAffinityMask(k.GetCurrentProcess(), 0xFFFCFFF)
    if sys.argv[1] == "--empty":
        picture, numbers = depth(Path(sys.argv[2])), [float(v) for v in sys.argv[3:]]
        table = plane(picture)
        print(json.dumps(dict(camera_height_mm=round(float(-table[0] @ table[3]), 1), colour=colour(table), areas=areas(picture, table, zip(*[iter(numbers)] * 4)))))
        sys.exit()
    with ProcessPoolExecutor(3) as workers:
        print(json.dumps(see(Path(sys.argv[1]), Path(sys.argv[2]), [float(v) for v in sys.argv[3:7]], workers)))
