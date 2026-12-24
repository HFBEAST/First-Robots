"""Pose of the known mug and tray from two depth cameras that are noisy or slightly misplaced.

Each camera is first levelled on the empty table it sees. Then the known shapes are fitted to the measured points by
Gauss-Newton with Tukey weights, so a few bad points do not move the result. mug_vision.py reads outlines instead and
needs clean depth. Adopted for the console by PD-20261224-28.
The limits below only decide whether to believe a fit. They are not sensor or safety limits, and they only add refusals.
"""
from dataclasses import replace

import numpy as np

from . import mug, tray
from .depth import unproject_pixels
from .mug_vision import HEADING_MAX_DISAGREEMENT_DEG, HEADING_MIN_POINTS, TRAY_VERSION, VERSION

METHOD = "mug-shape-fit-v1"
FOREGROUND_M = .006  # Height change that counts as "something is here". The tray bed is 4 mm high, its rim 14 mm.
MUG_ABOVE_M = 2 * tray.TOP
CENTER_Z = .055  # Body origin of the standing mug above the table.
MAX_POINTS = 2500
NEAR_M = .010  # Farther than this from every fitted shape: something else. Also how far the two cameras may disagree.
APART_M = .015  # Two views farther apart than this mean a camera was moved or the scene changed between them.
MISFIT_M = .0008  # Mean distance of one camera's points to the mug: under 0.4 mm for this mug, over 1.1 mm for 5 mm wider or narrower ones.
OTHER_PATCHES = 2
CELL_M = .010  # Single pixels are too noisy to judge, so heights are judged per patch of this size.
CELL_PIXELS = 8


def _mug_boxes():
    """Rows of centre, half size and turn, the same solids as mug.scene."""
    walls = [(mug.WALL_RADIUS * np.cos(t), mug.WALL_RADIUS * np.sin(t), .003,
              mug.WALL_HALF_WIDTH, mug.BASE_RADIUS * np.tan(np.pi / 24), .052, t) for t in np.pi * np.arange(24) / 12]
    links = [(.050, 0, .041 * s, .017, .007, .005, 0) for s in (1, -1)]
    return np.array(walls + [(mug.HANDLE_OFFSET, 0, 0, *mug.HANDLE_HALF_SIZE, 0)] + links)


def _tray_boxes():
    (a, b), z, h = tray.HALF, (tray.TOP + tray.BED) / 2, (tray.TOP - tray.BED) / 2
    rows = [(0, 0, tray.BED / 2, a, b, tray.BED / 2, 0)]
    for s in (-1, 1):
        rows += [(s * (a - tray.WALL / 2), 0, z, tray.WALL / 2, b, h, 0),
                 (0, s * (b - tray.WALL / 2), z, a - tray.WALL, tray.WALL / 2, h, 0)]
    return np.array(rows)


MUG_BOXES, TRAY_BOXES = _mug_boxes(), _tray_boxes()


def _rotation(vector):
    angle = float(np.linalg.norm(vector))
    if angle == 0:
        return np.eye(3)
    a, b, c = np.asarray(vector) / angle
    k = np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def distance(points, pose, boxes, z0):
    """Signed distance in m from world points to a union of boxes at pose (x, y, heading in rad)."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    x, y = points[:, 0] - pose[0], points[:, 1] - pose[1]
    p = np.stack([c * x + s * y, -s * x + c * y, points[:, 2] - z0], axis=1)[:, None]
    d = p - boxes[None, :, :3]
    ct, st = np.cos(boxes[:, 6]), np.sin(boxes[:, 6])
    q = np.abs(np.stack([ct * d[..., 0] + st * d[..., 1], -st * d[..., 0] + ct * d[..., 1], d[..., 2]], axis=-1)) - boxes[:, 3:6]
    return (np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(axis=-1), 0)).min(axis=1)


def refine(points, pose, boxes, z0, free=3):
    """Gauss-Newton on the first `free` pose values. Returns (mean distance capped at 5 mm, pose)."""
    pose, step = np.array(pose, float), np.array([1e-5, 1e-5, 1e-4])[:free]
    reach = np.array([.01, .01, .2])[:free]
    for _ in range(25):
        r = distance(points, pose, boxes, z0)
        jac = np.stack([(distance(points, pose + d * e, boxes, z0) - r) / d for e, d in zip(np.eye(3), step)], axis=1)
        cut = 4.685 * np.clip(1.4826 * np.median(np.abs(r)), .0003, .008)
        w = np.clip(1 - (r / cut) ** 2, 0, None)
        delta = np.linalg.lstsq(jac * w[:, None], -r * w, rcond=None)[0]
        pose[:free] += np.clip(delta, -reach, reach)
        if np.all(np.abs(delta) < np.array([1e-6, 1e-6, 1e-5])[:free]):
            break
    return float(np.mean(np.minimum(np.abs(distance(points, pose, boxes, z0)), .005))), pose


def level_table(pairs):
    """Correct each camera's height and tilt with the empty table it sees. Sideways errors remain."""
    out = []
    for before, after, cal in pairs:
        v, u = np.mgrid[4:cal.height:9, 4:cal.width:9]
        valid = np.isfinite(before.depth_m[v, u]) & (before.depth_m[v, u] > 0)
        v, u = v[valid], u[valid]
        points = unproject_pixels(before, cal, np.column_stack([u, v]))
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
        turn = _rotation(turn / size * np.arcsin(size)) if size > 1e-12 else np.eye(3)
        position = turn @ (cal.position_world_m - mid) + [mid[0], mid[1], 0]
        out.append((before, after, replace(cal, position_world_m=position, world_from_optical=turn @ cal.world_from_optical)))
    return out


def clouds(pairs):
    """Per camera all world points and which of them rose above the empty table. Pixels on depth jumps are dropped."""
    out = []
    for before, after, cal in pairs:
        z = after.depth_m
        keep = np.isfinite(z) & (z > 0) & np.isfinite(before.depth_m) & (before.depth_m > 0)
        for axis in (0, 1):
            step = np.abs(np.diff(z, axis=axis)) > .02
            a, b = [slice(None)] * 2, [slice(None)] * 2
            a[axis], b[axis] = slice(None, -1), slice(1, None)
            keep[tuple(a)] &= ~step
            keep[tuple(b)] &= ~step
        out.append((unproject_pixels(after, cal, np.column_stack(np.nonzero(keep)[::-1])), (before.depth_m - z)[keep] > FOREGROUND_M))
    return out


def _thin(cloud, count, rng):
    return cloud[rng.permutation(len(cloud))[:count]]


def fit_mug(views, near=None):
    """(mean distance, pose) of the standing mug from one or two clouds.

    The 4 mm wall has two faces, so a start a few millimetres off can lock one face onto the other. Several starts avoid it.
    """
    rng = np.random.default_rng(0)
    parts = [v[(v[:, 2] > MUG_ABOVE_M) & (v[:, 2] < .13)] for v in views]
    if min(map(len, parts)) < 200:
        raise ValueError("无法观测杯子，请检查双相机视野")
    few = np.vstack([_thin(p, 300 // len(parts), rng) for p in parts])
    points = np.vstack([_thin(p, MAX_POINTS // len(parts), rng) for p in parts])

    def best(starts):
        return min((refine(few, p, MUG_BOXES, CENTER_Z) for p in starts), key=lambda s: s[0])[1]

    if near is None:
        middle = np.median(points[:, :2], axis=0)
        near = best([[*middle, a] for a in np.arange(8) * np.pi / 4])
    around = [np.add(near, [dx, dy, 0]) for dx, dy in ((0, 0), (.006, 0), (-.006, 0), (0, .006), (0, -.006), (0, .012), (0, -.012))]
    return refine(points, best(around), MUG_BOXES, CENTER_Z)


def fit_tray(views, mug_xy):
    """(mean distance, pose) of the axis-aligned tray from its rim and bed, away from the mug."""
    rng = np.random.default_rng(0)
    parts = [v[(v[:, 2] > .001) & (v[:, 2] < .022) & (np.linalg.norm(v[:, :2] - mug_xy, axis=1) > .08)] for v in views]
    if min(map(len, parts)) < 200:
        raise ValueError("未识别到托盘，请让托盘完整进入两台相机的视野")
    points = np.vstack([_thin(p, MAX_POINTS // len(parts), rng) for p in parts])
    rim = points[points[:, 2] > (tray.BED + tray.TOP) / 2, :2]
    if len(rim) < 50:
        raise ValueError("没有看清托盘边沿")
    start = (np.percentile(rim, 3, axis=0) + np.percentile(rim, 97, axis=0)) / 2
    return refine(points, [*start, 0.], TRAY_BOXES, 0., free=2)


def _cells(xy, values=None):
    """Patches holding at least CELL_PIXELS points: (centres, median value of each)."""
    key = np.floor(xy / CELL_M).astype(int)
    _, first, inverse, count = np.unique(key, axis=0, return_index=True, return_inverse=True, return_counts=True)
    order = np.lexsort((values, inverse.ravel()))
    start = np.cumsum(count) - count
    middle = np.asarray(values, float)[order][start + count // 2]
    full = count >= CELL_PIXELS
    return (key[first][full] + .5) * CELL_M, middle[full]


def other_patches(points, raised, mug_pose, tray_xy=None):
    """Patches mostly covered by raised points that neither the mug nor the tray explains."""
    odd = raised.copy()
    p = points[raised]
    near = np.abs(distance(p, mug_pose, MUG_BOXES, CENTER_Z)) if len(p) else np.zeros(0)
    if tray_xy is not None and len(p):
        near = np.minimum(near, np.abs(distance(p, [*tray_xy, 0.], TRAY_BOXES, 0.)))
    odd[raised] = near > NEAR_M
    return int(np.sum(_cells(points[:, :2], odd)[1] > .5))


def bed_state(views, mug_xy, tray_xy):
    """(highest patch inside the tray in m, whether every patch under the mug's landing place was seen)."""
    highest, seen = 0., []
    for points, _ in views:
        p = points[np.linalg.norm(points[:, :2] - mug_xy, axis=1) > .08] - [*tray_xy, 0.]
        p = p[np.all(np.abs(p[:, :2]) < tray.HALF - 3 * tray.WALL, axis=1)]
        centres, height = _cells(p[:, :2], p[:, 2])
        if len(height):
            highest = max(highest, float(height.max()))
            seen.append(centres)
    grid = (np.arange(-4, 4) + .5) * CELL_M
    want = {(round(x, 4), round(y, 4)) for x in grid for y in grid if np.hypot(x, y) <= mug.BASE_RADIUS}
    have = {(round(x, 4), round(y, 4)) for c in seen for x, y in c}
    return highest, want <= have


def sides_seen(points, mug_xy, tray_xy):
    """Fewest rim points on any of the four tray sides, corners left out."""
    p = points[np.linalg.norm(points[:, :2] - mug_xy, axis=1) > .08] - [*tray_xy, 0.]
    rim = p[(p[:, 2] > (tray.BED + tray.TOP) / 2) & (p[:, 2] < 2 * tray.TOP), :2]
    counts = []
    for axis in (0, 1):
        middle = rim[np.abs(rim[:, 1 - axis]) < tray.HALF[1 - axis] - tray.WALL, axis]
        counts += [int(np.sum(np.abs(sign * middle - tray.HALF[axis]) < 2 * tray.WALL)) for sign in (-1, 1)]
    return min(counts)


def handle_points(points, pose):
    outer = np.linalg.norm(points[:, :2] - pose[:2], axis=1) > mug.HANDLE_OFFSET - mug.HANDLE_HALF_SIZE[0]
    return int(np.sum(np.abs(distance(points[outer], pose, MUG_BOXES[24:25], CENTER_Z)) < tray.WALL))


def _apart_deg(a, b):
    return abs(float((np.degrees(a - b) + 180) % 360 - 180))


def estimate_pose(pairs, *, with_tray=False):
    """Same inputs and result fields as mug_vision.estimate_handle_heading, for depth that is not perfect.

    Raises ValueError with the reason when the known shapes do not explain what both cameras see.
    """
    if len(pairs) != 2 or {cur.frame_id for _, cur, _ in pairs} != {"fixed_depth_01", "fixed_depth_02"}:
        raise ValueError("需要两个不同的固定相机视角")
    version = TRAY_VERSION if with_tray else VERSION
    if any(cur.scene_version != version for _, cur, _ in pairs):
        raise ValueError("杯子场景版本不一致")
    views = clouds(level_table(pairs))
    raised = [points[up] for points, up in views]
    _, pose = fit_mug(raised)
    single = [fit_mug([v], near=pose) for v in raised]
    counts = {}
    for (_, cur, _), v, (cost, own) in zip(pairs, raised, single, strict=True):
        counts[cur.frame_id] = dict(foreground=len(v), handle=handle_points(v, own), fit_mm=1000 * cost,
                                    heading_deg=float(np.degrees(own[2]) % 360))
    if min(c["handle"] for c in counts.values()) < HEADING_MIN_POINTS:
        raise ValueError("缺少杯把观测，请重新观察")
    if max(cost for cost, _ in single) > MISFIT_M:
        raise ValueError("看到的形状与当前杯型不符，或杯子紧挨着别的东西")
    apart = _apart_deg(single[0][1][2], single[1][1][2])
    if apart > HEADING_MAX_DISAGREEMENT_DEG:
        raise ValueError("两台相机的杯把方向不一致")
    if np.linalg.norm(single[0][1][:2] - single[1][1][:2]) > APART_M:
        raise ValueError("两台相机的杯子位置相差太大，请检查相机是否被碰动")
    result = dict(source=version, method=METHOD, center_xy_m=pose[:2].tolist(), heading_deg=float(np.degrees(pose[2]) % 360),
                  camera_disagreement_deg=apart, cameras=counts)
    spots = [None, None]
    if with_tray:
        spot = fit_tray(raised, pose[:2])[1][:2]
        spots = [fit_tray([v], pose[:2])[1][:2] for v in raised]
        top, whole = bed_state(views, pose[:2], spot)
        if top > tray.BED + min(tray.TILE_HEIGHTS) / 2:
            raise ValueError("托盘里有别的东西，请先拿走")
    if max(other_patches(*v, own, xy) for v, (_, own), xy in zip(views, single, spots)) > OTHER_PATCHES:
        raise ValueError("桌上还有杯子和托盘以外的东西，请先拿走")
    if with_tray:
        if not all(sides_seen(v, pose[:2], xy) for v, xy in zip(raised, spots)):
            raise ValueError("托盘边缘受遮挡，请露出四边")
        if np.linalg.norm(spots[0] - spots[1]) > APART_M:
            raise ValueError("双相机的托盘位置不一致，请固定托盘后重新观察")
        if not whole:
            raise ValueError("无法看清杯底所需的托盘底面，请排除遮挡")
        result["tray"] = dict(center_xy_m=spot.tolist(), views=[dict(center_xy_m=xy.tolist()) for xy in spots],
                              bed_height_prior_m=tray.BED, tile=None, landing_x_m=[float(spot[0])])
    return result
