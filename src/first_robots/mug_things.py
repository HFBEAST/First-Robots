"""Other things on the table: see them, plan around them, and say which ones to take away.

Seeing: raised 10 mm patches that neither the known mug nor the known tray explains are kept as columns from the table up to
the height seen. What a thing is stays unknown, and space hidden behind it is not guessed.
Planning: the columns, grown by MARGIN_M, are fixed solids in the same contact preview, where touching them is forbidden.
Advising: run each grasp on the otherwise empty table, note what it would touch, take the choice that asks least of the person,
and name it only after a full preview with everything else in place has passed. The idea is minimum constraint removal
(Hauser 2014), over a few fixed grasps instead of all paths. Adopted for the console by PD-20261225-29.
"""
from collections import deque
from dataclasses import replace
from functools import reduce
import itertools

import mujoco
import numpy as np

from . import mug, tray
from . import mug_pose as mp

MARGIN_M = .004  # Added around every seen column. Not a safety distance.
EDGE_PIXELS = 3
LOW_M = .022  # Taller patches cannot be the tray.
MUG_TOP_M = .098  # The mug is 110 mm high; lower groups are something else.
MUG_PATCHES = 6
THING_PATCHES = 3
STRIDE = 10  # Trace samples between contact checks, 20 ms.


def groups(cells):
    """Connected sets of (i, j) patches, diagonal neighbours included, in a fixed order."""
    left, out = set(cells), []
    for first in sorted(left):
        if first not in left:
            continue
        left.remove(first)
        queue, group = deque([first]), []
        while queue:
            i, j = queue.popleft()
            group.append((i, j))
            for n in itertools.product((i - 1, i, i + 1), (j - 1, j, j + 1)):
                if n in left:
                    left.remove(n)
                    queue.append(n)
        out.append(sorted(group))
    return out


def patches(points):
    """{patch: height} for patches holding enough points. The 95th percentile, so a stray point does not count."""
    if not len(points):
        return {}
    key = np.floor(points[:, :2] / mp.CELL_M).astype(int)
    order = np.lexsort((points[:, 2], key[:, 1], key[:, 0]))
    key, z = key[order], points[order, 2]
    start = np.flatnonzero(np.r_[True, np.any(np.diff(key, axis=0) != 0, axis=1)])
    return {(int(key[a, 0]), int(key[a, 1])): float(np.percentile(z[a:b], 95))
            for a, b in zip(start, np.r_[start[1:], len(key)]) if b - a >= mp.CELL_PIXELS}


def inside(points, cells):
    """Points whose patch is in `cells` or touches it."""
    wide = {(i + a, j + b) for i, j in cells for a in (-1, 0, 1) for b in (-1, 0, 1)}
    key = np.floor(points[:, :2] / mp.CELL_M).astype(int)
    return np.fromiter(((i, j) in wide for i, j in key.tolist()), bool, len(points))


def steady(pairs):
    """Each empty-table pixel takes the nearest depth within EDGE_PIXELS, so the arm's jittering outline does not count as raised."""
    out = []
    for before, after, cal in pairs:
        near = np.pad(np.where(before.depth_m > 0, before.depth_m, np.nan), EDGE_PIXELS, constant_values=np.nan)
        for axis in (0, 1):
            near = reduce(np.fmin, [np.roll(near, k, axis) for k in range(-EDGE_PIXELS, EDGE_PIXELS + 1)])
        cut = slice(EDGE_PIXELS, -EDGE_PIXELS)
        out.append((replace(before, depth_m=near[cut, cut]), after, cal))
    return out


def in_tray(views, mug_xy, spots):
    """Most patches of one camera that stand above the tray bed where that camera sees the tray. Smeared edges raise one or two."""
    most = 0
    for (points, _), spot in zip(views, spots):
        p = points[np.linalg.norm(points[:, :2] - mug_xy, axis=1) > .08] - [*spot, 0.]
        p = p[np.all(np.abs(p[:, :2]) < tray.HALF - 3 * tray.WALL, axis=1)]
        if len(p):
            most = max(most, int(np.sum(mp._cells(p[:, :2], p[:, 2])[1] > tray.BED + min(tray.TILE_HEIGHTS) / 2)))
    return most


def _find_mug(raised, maps):
    """(misfit, pose, single fits, points) of the group that the known mug explains best."""
    best = None
    for group in groups({c for m in maps for c, h in m.items() if h > mp.MUG_ABOVE_M}):
        if (max(m.get(c, 0) for m in maps for c in group) < MUG_TOP_M
                or max(np.ptp(np.array(group), axis=0)) + 1 < MUG_PATCHES):
            continue
        mine = [p[inside(p, group)] for p in raised]
        try:
            _, pose = mp.fit_mug(mine)
            if min(mp.handle_points(v, pose) for v in mine) == 0:
                continue
            # Something close by joins the group. Fit again without the points that are clearly not the mug.
            mine = [v[np.abs(mp.distance(v, pose, mp.MUG_BOXES, mp.CENTER_Z)) < mp.NEAR_M] for v in mine]
            _, pose = mp.fit_mug(mine, near=pose)
            single = [mp.fit_mug([v], near=pose) for v in mine]
        except ValueError:
            continue
        cost = max(c for c, _ in single)
        if best is None or cost < best[0]:
            best = cost, pose, single, mine
    if best is None:
        raise ValueError("没有找到带把的杯子，它可能被挡住，或离别的东西太近。请让杯子周围空出约 2 cm")
    return best


def estimate_scene(pairs, *, with_tray=False):
    """(result fields of mug_pose.estimate_pose plus `things`, the things as {patch: height}). ValueError when mug or tray cannot be trusted."""
    if len(pairs) != 2 or {cur.frame_id for _, cur, _ in pairs} != {"fixed_depth_01", "fixed_depth_02"}:
        raise ValueError("需要两个不同的固定相机视角")
    version = mp.TRAY_VERSION if with_tray else mp.VERSION
    if any(cur.scene_version != version for _, cur, _ in pairs):
        raise ValueError("杯子场景版本不一致")
    views = mp.clouds(steady(mp.level_table(pairs)))
    raised = [p[up] for p, up in views]
    maps = [patches(p) for p in raised]
    cost, pose, single, mine = _find_mug(raised, maps)
    counts = {cur.frame_id: dict(foreground=len(v), handle=mp.handle_points(v, own), fit_mm=1000 * c, heading_deg=float(np.degrees(own[2]) % 360))
              for (_, cur, _), v, (c, own) in zip(pairs, mine, single, strict=True)}
    if min(c["handle"] for c in counts.values()) < mp.HEADING_MIN_POINTS:
        raise ValueError("缺少杯把观测，请重新观察")
    if cost > mp.MISFIT_M:
        raise ValueError("看到的形状与当前杯型不符，或杯子离别的东西太近。请让杯子周围空出约 2 cm")
    apart = mp._apart_deg(single[0][1][2], single[1][1][2])
    if apart > mp.HEADING_MAX_DISAGREEMENT_DEG:
        raise ValueError("两台相机的杯把方向不一致")
    if np.linalg.norm(single[0][1][:2] - single[1][1][:2]) > mp.APART_M:
        raise ValueError("两台相机的杯子位置相差太大，请检查相机是否被碰动")
    result = dict(source=version, method=mp.METHOD, center_xy_m=pose[:2].tolist(), heading_deg=float(np.degrees(pose[2]) % 360),
                  camera_disagreement_deg=apart, cameras=counts)
    spots = [None, None]
    if with_tray:
        tall = [c for m in maps for c, h in m.items() if h > LOW_M]
        low = [p[~inside(p, tall)] for p in raised]
        spot = mp.fit_tray(low, pose[:2])[1][:2]
        spots = [mp.fit_tray([v], pose[:2])[1][:2] for v in low]
        if np.linalg.norm(spots[0] - spots[1]) > mp.APART_M:
            raise ValueError("双相机的托盘位置不一致，请固定托盘后重新观察")
        if in_tray(views, pose[:2], spots) > mp.OTHER_PATCHES:
            raise ValueError("托盘里有别的东西，请先拿走")
        if not mp.bed_state(views, pose[:2], spot)[1]:
            raise ValueError("无法看清杯底所需的托盘底面，请排除遮挡")
        result["tray"] = dict(center_xy_m=spot.tolist(), views=[dict(center_xy_m=xy.tolist()) for xy in spots],
                              bed_height_prior_m=tray.BED, tile=None, landing_x_m=[float(spot[0])])
    left = {}
    for p, (_, own), xy in zip(raised, single, spots):
        near = np.abs(mp.distance(p, own, mp.MUG_BOXES, mp.CENTER_Z))
        if xy is not None:
            near = np.minimum(near, np.abs(mp.distance(p, [*xy, 0.], mp.TRAY_BOXES, 0.)))
        for c, h in patches(p[near > mp.NEAR_M]).items():
            left[c] = max(h, left.get(c, 0.))
    things = [{c: left[c] for c in g} for g in groups(left) if len(g) >= THING_PATCHES]
    result["things"] = [dict(center_xy_m=middle(t).tolist(), height_m=max(t.values())) for t in things]
    return result, things


def middle(thing):
    return (np.mean(list(thing), axis=0) + .5) * mp.CELL_M


def columns(things):
    """(solids for mug.scene, index of the thing each belongs to): runs of neighbouring patches, as high as their highest patch."""
    out, owner = [], []
    for k, thing in enumerate(things):
        for j in sorted({j for _, j in thing}):
            line = sorted(i for i, jj in thing if jj == j)
            for _, run in itertools.groupby(enumerate(line), lambda e: e[1] - e[0]):
                run = [i for _, i in run]
                h = max(thing[i, j] for i in run) + MARGIN_M
                x0, x1 = run[0] * mp.CELL_M - MARGIN_M, (run[-1] + 1) * mp.CELL_M + MARGIN_M
                out.append(("box", (x0 + x1) / 2, (j + .5) * mp.CELL_M, h / 2, (x1 - x0) / 2, mp.CELL_M / 2 + MARGIN_M, h / 2, 0.))
                owner.append(k)
    return tuple(out), owner


def in_the_way(task, center, yaw, trace, things):
    """Things that a run on the otherwise empty table would have touched at any moment."""
    solids, owner = columns(things)
    task = dict(task, things=solids, cylinder=dict(task["cylinder"], initial_center_world_m=[*center, task["cylinder"]["initial_center_world_m"][2]]))
    model, data = mug.scene(task["model"], task, yaw)
    owner = {model.geom(f"thing_{k}").id: owner[k] for k in range(len(solids))}
    hit = set()
    for q in trace["qpos"][::STRIDE]:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        for ct in data.contact:
            if ct.dist < 0:
                hit |= {owner[g] for g in (int(ct.geom1), int(ct.geom2)) if g in owner}
    return hit


def advise(run, touched, things, parts, turns, slack):
    """Fewest changes by a person after which a full preview passes: dict(turn, take, part), or None.

    run(part, turn, things) -> (passed, trace) and touched(turn, trace) -> indices come from the session.
    Taking away goes before turning, because a thing can be put anywhere but a mug has to be turned with care.
    """
    found = []
    for turn in (0., *turns):
        if found and min(found)[0] <= 1:
            break  # One change is the least a person can do.
        for part in parts:
            hit = set()
            for off in (0.,) if turn == 0 else (0., -slack, slack):
                passed, trace = run(part, turn + off, ())
                if not passed:
                    break
                hit |= touched(turn + off, trace)
            else:
                found.append((len(hit) + bool(turn), bool(turn), abs(turn), turn, part, sorted(hit)))
    for _, _, _, turn, part, hit in sorted(found, key=lambda f: f[:3]):
        if run(part, turn, [t for k, t in enumerate(things) if k not in hit])[0]:
            return dict(turn=turn, take=hit, part=part)
    return None


def describe(center, thing):
    """Where a thing stands, for a person looking at the table. Left is the arm's own left, as in the move commands."""
    dx, dy = middle(thing) - center
    side = ("左边" if dy > 0 else "右边") if abs(dy) > abs(dx) else ("远离机械臂的一侧" if dx > 0 else "靠机械臂的一侧")
    return f"杯子{side}约 {100 * np.hypot(dx, dy):.0f} cm 处、高约 {100 * max(thing.values()):.0f} cm 的东西"


def covers(thing, solid):
    """Whether a seen thing is this simulated solid. Only for showing it in the simulator picture."""
    at = np.floor(np.array(solid[1:3]) / mp.CELL_M)
    return bool(np.min(np.abs(np.array(list(thing)) - at).max(axis=1)) <= 1)


def clash(task, center, yaw):
    """Why the simulated layout cannot exist, or None. Checks the solids against the mug, the tray, the arm and each other."""
    if not task.get("things"):
        return None
    task = dict(task, cylinder=dict(task["cylinder"], initial_center_world_m=[*center, task["cylinder"]["initial_center_world_m"][2]]))
    model, data = mug.scene(task["model"], task, yaw)
    solid = {model.geom(f"thing_{k}").id: k for k in range(len(task["things"]))}
    cup, spare = model.body("task_cylinder").id, np.zeros(6)
    for g, k in solid.items():
        for other in range(model.ngeom):
            if (other == g or other == model.geom("floor").id or solid.get(other, -1) > k
                    or not (model.geom_contype[other] or model.geom_conaffinity[other])
                    or mujoco.mj_geomDistance(model, data, g, other, .01, spare) > 0):
                continue
            name = (f"第 {solid[other] + 1} 件东西" if other in solid else "杯子" if model.geom_bodyid[other] == cup
                    else "托盘" if model.geom(other).name.startswith("tray_") else "机械臂")
            return f"第 {k + 1} 件东西和{name}重叠，请挪开"
    return None
