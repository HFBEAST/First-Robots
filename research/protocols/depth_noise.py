"""Depth noise for the two virtual cameras, and a mug pose fit that tolerates it. Research only, no product change.

Noise: the last steps of simkinect (github.com/ankurhanda/simkinect, used for ICL-NUIM, Handa et al. 2014, after
Barron and Malik 2013 and Bohg et al. 2014): bilinear look-up shifted by N(0, 0.5 px), then disparity rounding
z = 35130 / round(35130 / z + N(0, 1/6) + 0.5) with z in cm. Left out: its rounding of z to whole centimetres first,
and the dot-pattern filter that produces holes. `level` scales both the shift and the disparity step.
Camera error: `calibration` moves and tilts what each camera reports. Averaging frames cannot remove it.
Pose fit: level each camera on the empty table, then least squares of the measured points on the known mug or tray
surface, Tukey weights.
"""
from dataclasses import replace

import numpy as np

from first_robots import mug, tray
from first_robots.depth import unproject_pixels

FOREGROUND_M = .006  # Measured height change that counts as "something is here"; the tray base is 4 mm, its rim 14 mm.
MUG_ABOVE_M = 2 * tray.TOP
MAX_POINTS = 2500


def noisy(depth_m, rng, level=1.):
    if level <= 0:
        return depth_m.copy()
    h, w = depth_m.shape
    rows, cols = np.mgrid[:h, :w]
    x = np.clip(cols + rng.normal(0, .5 * level, (h, w)), 0, w - 1.001)
    y = np.clip(rows + rng.normal(0, .5 * level, (h, w)), 0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    u, v = x - i, y - j
    z = ((1 - v) * ((1 - u) * depth_m[j, i] + u * depth_m[j, i + 1])
         + v * ((1 - u) * depth_m[j + 1, i] + u * depth_m[j + 1, i + 1]))
    k = 35130 / level
    return (k / np.round(k / (100 * z) + rng.normal(size=(h, w)) / 6 + .5) / 100).astype(np.float32)


def shoot(pairs, rng, level=1., frames=1, calibration=None):
    """`frames` noisy pictures of the same still scene, combined by the per-pixel median."""
    out = []
    for k, (before, after, cal) in enumerate(pairs):
        median = lambda f: replace(f, depth_m=np.median([noisy(f.depth_m, rng, level) for _ in range(frames)], axis=0).astype(np.float32))
        if calibration is not None:
            shift, turn = calibration[k]
            cal = replace(cal, position_world_m=cal.position_world_m + shift, world_from_optical=rotation(turn) @ cal.world_from_optical)
        out.append((median(before), median(after), cal))
    return out


def rotation(vector):
    angle = float(np.linalg.norm(vector))
    if angle == 0:
        return np.eye(3)
    a, b, c = np.asarray(vector) / angle
    k = np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def draw_calibration(rng, shift_m, turn_deg):
    """One fixed error per camera: independent normal offsets along and tilts about each world axis."""
    return [(rng.normal(0, shift_m, 3), np.radians(rng.normal(0, turn_deg, 3))) for _ in range(2)]


def _boxes():
    rows = [(mug.WALL_RADIUS * np.cos(t), mug.WALL_RADIUS * np.sin(t), .003, mug.WALL_HALF_WIDTH, .035 * np.tan(np.pi / 24), .052, t)
            for t in np.pi * np.arange(24) / 12]
    rows.append((mug.HANDLE_OFFSET, 0, 0, *mug.HANDLE_HALF_SIZE, 0))
    rows += [(.050, 0, .041 * s, .017, .007, .005, 0) for s in (1, -1)]
    return np.array(rows)


def _tray_boxes():
    (a, b), z, h = tray.HALF, (tray.TOP + tray.BED) / 2, (tray.TOP - tray.BED) / 2
    rows = [(0, 0, tray.BED / 2, a, b, tray.BED / 2, 0)]
    for s in (-1, 1):
        rows += [(s * (a - tray.WALL / 2), 0, z, tray.WALL / 2, b, h, 0), (0, s * (b - tray.WALL / 2), z, a - tray.WALL, tray.WALL / 2, h, 0)]
    return np.array(rows)


MUG_BOXES, TRAY_BOXES = _boxes(), _tray_boxes()
CENTER_Z = .055  # Body origin of the standing mug above the table.


def distance(points, pose, boxes, z0):
    """Signed distance in m from world points to a union of boxes at pose (x, y, heading in rad)."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    x, y = points[:, 0] - pose[0], points[:, 1] - pose[1]
    p = np.stack([c * x + s * y, -s * x + c * y, points[:, 2] - z0], axis=1)[:, None]
    d = p - boxes[None, :, :3]
    ct, st = np.cos(boxes[:, 6]), np.sin(boxes[:, 6])
    q = np.abs(np.stack([ct * d[..., 0] + st * d[..., 1], -st * d[..., 0] + ct * d[..., 1], d[..., 2]], axis=-1)) - boxes[:, 3:6]
    outside = np.linalg.norm(np.maximum(q, 0), axis=-1)
    return (outside + np.minimum(q.max(axis=-1), 0)).min(axis=1)


def refine(points, pose, boxes, z0, free=3):
    """Gauss-Newton with Tukey weights on the first `free` pose values. Returns (mean capped distance, pose)."""
    pose, step = np.array(pose, float), np.array([1e-5, 1e-5, 1e-4])[:free]
    for _ in range(25):
        r = distance(points, pose, boxes, z0)
        jac = np.stack([(distance(points, pose + d * e, boxes, z0) - r) / d for e, d in zip(np.eye(3), step)], axis=1)
        cut = 4.685 * np.clip(1.4826 * np.median(np.abs(r)), .0003, .008)
        w = np.clip(1 - (r / cut) ** 2, 0, None)
        delta = np.linalg.lstsq(jac * w[:, None], -r * w, rcond=None)[0]
        pose[:free] += np.clip(delta, -np.array([.01, .01, .2])[:free], np.array([.01, .01, .2])[:free])
        if np.all(np.abs(delta) < np.array([1e-6, 1e-6, 1e-5])[:free]):
            break
    return float(np.mean(np.minimum(np.abs(distance(points, pose, boxes, z0)), .005))), pose


def level_table(pairs):
    """Correct each camera's height and tilt with the empty table it sees. Sideways errors remain."""
    out = []
    for before, after, cal in pairs:
        v, u = np.mgrid[4:cal.height:9, 4:cal.width:9]
        points = unproject_pixels(before, cal, np.column_stack([u.ravel(), v.ravel()]))
        near = points[(np.abs(points[:, 0] - .33) < .2) & (np.abs(points[:, 1]) < .3) & (np.abs(points[:, 2]) < .03)]
        if len(near) < 200:
            raise ValueError("看到的桌面太少")
        for _ in range(4):
            mid = near.mean(axis=0)
            normal = np.linalg.svd(near - mid, full_matrices=False)[2][2]
            normal *= np.sign(normal[2])
            off = np.abs((near - mid) @ normal)
            near = near[off <= max(3 * 1.4826 * np.median(off), .0005)]
        turn = np.cross(normal, [0, 0, 1])
        size = np.linalg.norm(turn)
        turn = rotation(turn / size * np.arcsin(size)) if size > 1e-12 else np.eye(3)
        position = turn @ (cal.position_world_m - mid) + [mid[0], mid[1], 0]
        out.append((before, after, replace(cal, position_world_m=position, world_from_optical=turn @ cal.world_from_optical)))
    return out


def clouds(pairs):
    """World points above the empty background, one cloud per camera. Pixels on depth jumps are dropped."""
    out = []
    for before, after, cal in pairs:
        z = after.depth_m
        jump = np.zeros(z.shape, bool)
        for axis in (0, 1):
            step = np.abs(np.diff(z, axis=axis)) > .02
            a, b = [slice(None)] * 2, [slice(None)] * 2
            a[axis], b[axis] = slice(None, -1), slice(1, None)
            jump[tuple(a)] |= step
            jump[tuple(b)] |= step
        keep = (before.depth_m - z > FOREGROUND_M) & ~jump
        out.append(unproject_pixels(after, cal, np.column_stack(np.nonzero(keep)[::-1])))
    return out


def thin(cloud, count, rng):
    return cloud[rng.permutation(len(cloud))[:count]]


def fit_mug(views, seed=0, near=None):
    """Pose of the known standing mug. One or two clouds. Raises when the shape does not explain the points.

    The 4 mm wall has two faces, so a start a few millimetres off can lock one face onto the other. Several starts avoid it.
    """
    rng = np.random.default_rng(seed)
    parts = [v[(v[:, 2] > MUG_ABOVE_M) & (v[:, 2] < .13)] for v in views]
    if min(map(len, parts)) < 200:
        raise ValueError("杯子上的点太少")
    few = np.vstack([thin(p, 300 // len(parts), rng) for p in parts])
    points = np.vstack([thin(p, MAX_POINTS // len(parts), rng) for p in parts])
    best = lambda starts, use: min((refine(use, p, MUG_BOXES, CENTER_Z) for p in starts), key=lambda s: s[0])
    if near is None:
        middle = np.median(points[:, :2], axis=0)
        near = best([[*middle, a] for a in np.arange(8) * np.pi / 4], few)[1]
    around = [np.add(near, [dx, dy, 0]) for dx, dy in ((0, 0), (.006, 0), (-.006, 0), (0, .006), (0, -.006), (0, .012), (0, -.012))]
    cost, pose = refine(points, best(around, few)[1], MUG_BOXES, CENTER_Z)
    return dict(center_xy_m=pose[:2].tolist(), yaw=float(np.degrees(pose[2]) % 360), mean_residual_m=cost)


def fit_tray(views, mug_xy, seed=0):
    """Centre of the known axis-aligned tray from its rim and bed, away from the mug."""
    rng = np.random.default_rng(seed)
    parts = [v[(v[:, 2] > .001) & (v[:, 2] < .022) & (np.linalg.norm(v[:, :2] - mug_xy, axis=1) > .08)] for v in views]
    if min(map(len, parts)) < 200:
        raise ValueError("托盘上的点太少")
    points = np.vstack([thin(p, MAX_POINTS // len(parts), rng) for p in parts])
    rim = points[points[:, 2] > (tray.BED + tray.TOP) / 2, :2]
    if len(rim) < 50:
        raise ValueError("没有看清托盘边沿")
    start = (np.percentile(rim, 3, axis=0) + np.percentile(rim, 97, axis=0)) / 2
    cost, pose = refine(points, [*start, 0.], TRAY_BOXES, 0., free=2)
    return dict(center_xy_m=pose[:2].tolist(), mean_residual_m=cost)


def look(pairs):
    """Everything the decision may use: levelled pose of mug and tray, and each camera's own mug pose."""
    views = clouds(level_table(pairs))
    seen = fit_mug(views)
    seen["tray"] = fit_tray(views, np.array(seen["center_xy_m"]))
    start = [*seen["center_xy_m"], np.radians(seen["yaw"])]
    single = [fit_mug([v], near=start) for v in views]
    seen["cameras_apart"] = error(single[0], np.array(single[1]["center_xy_m"]), single[1]["yaw"])
    return seen


def error(seen, xy, yaw):
    dx, dy = 1000 * (np.array(seen["center_xy_m"]) - xy)
    return [round(float(dx), 3), round(float(dy), 3), round(float((seen["yaw"] - yaw + 180) % 360 - 180), 3)]
