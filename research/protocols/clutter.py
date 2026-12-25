"""Other things on the table: see them, preview around them, and say which one to take away. Research only.

Seeing: raised patches of 10 mm are grouped. The group that the known mug shape explains is the mug, low patches that the known
tray explains are the tray, and what remains is an unknown thing, kept as columns from the table up to the height seen
(an elevation map, no recognition of what it is). Hidden space behind a thing is not guessed.
Previewing: the columns, grown by MARGIN_M, are fixed boxes in the same contact simulation, where touching them is forbidden.
Advising: the smallest change whose preview passes, after minimum constraint removal (Hauser 2014), but checked by the whole
simulated run instead of a collision-free path.
"""
from collections import deque
from dataclasses import replace
from functools import reduce
import itertools
import json
from pathlib import Path
import random

import mujoco
import numpy as np

from first_robots import mug, tray
from first_robots import mug_pose as mp
from research.protocols import depth_noise as dn
from research.protocols import trust_ready as one

TRAY = (.355, -.12)
MARGIN_M = .004
EDGE_PIXELS = 3
LOW_M = .022  # Taller patches cannot be the tray.
PARTS = ("杯把", "杯身")
STRIDE = 10  # Trace samples between contact checks, 20 ms.
AREA = ((.16, .48), (-.26, .22))  # Where things are put, m.
PLAIN = mug.scene


def with_boxes(boxes):
    """A scene function with extra fixed solids. Rows: kind, x, y, z, a, b, c, turn in rad."""
    def scene(path, task, yaw, *, scene_spec=None):
        spec = scene_spec if scene_spec is not None else mujoco.MjSpec.from_file(str(path))
        for k, (kind, x, y, z, a, b, c, turn) in enumerate(boxes):
            g = spec.worldbody.add_geom()
            g.name, g.pos, g.quat = f"thing_{k}", [x, y, z], [np.cos(turn / 2), 0, 0, np.sin(turn / 2)]
            g.type = mujoco.mjtGeom.mjGEOM_BOX if kind == "box" else mujoco.mjtGeom.mjGEOM_CYLINDER
            g.size, g.rgba = ([a, b, c] if kind == "box" else [a, c, 0]), [.86, .67, .22, 1]
        return PLAIN(path, task, yaw, scene_spec=spec)
    return scene


def use(boxes):
    mug.scene = with_boxes(boxes) if boxes else PLAIN


def draw_things(rng, count, pose):
    """Boxes and cans 30-120 mm high that touch nothing: 15 mm clear of the mug, 8 mm of the tray, each other and the arm."""
    task = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
    task["tray_xy_m"] = TRAY
    task["cylinder"]["initial_center_world_m"] = [pose[0] / 1000, pose[1] / 1000, .055]
    things = []
    while len(things) < count:
        c = rng.uniform(.015, .060)
        a, b = rng.uniform(.012, .040), rng.uniform(.012, .040)
        kind = rng.choice(("box", "can"))
        row = (kind, round(rng.uniform(*AREA[0]), 3), round(rng.uniform(*AREA[1]), 3), round(c, 4), round(a, 4),
               round(b if kind == "box" else a, 4), round(c, 4), round(rng.uniform(0, np.pi), 2) if kind == "box" else 0.)
        model, data = with_boxes([*things, row])(task["model"], task, pose[2])
        new = model.geom(f"thing_{len(things)}").id
        near = lambda g: mujoco.mj_geomDistance(model, data, new, g, .05, np.zeros(6))
        body = model.body("task_cylinder").id
        if all(near(g) > (.015 if model.geom_bodyid[g] == body else .008) for g in range(model.ngeom)
               if g not in (new, model.geom("floor").id) and (model.geom_contype[g] or model.geom_conaffinity[g])):
            things.append(row)
    return things


def groups(cells):
    """Connected sets of (i, j) patches, diagonal neighbours included."""
    left, out = set(cells), []
    while left:
        queue, one_group = deque([left.pop()]), []
        while queue:
            i, j = queue.popleft()
            one_group.append((i, j))
            for n in itertools.product((i - 1, i, i + 1), (j - 1, j, j + 1)):
                if n in left:
                    left.remove(n)
                    queue.append(n)
        out.append(one_group)
    return out


def patches(points):
    """{patch: height} for patches holding enough of these points. Height is the 95th percentile, so a stray point does not count."""
    if not len(points):
        return {}
    key = np.floor(points[:, :2] / mp.CELL_M).astype(int)
    order = np.lexsort((points[:, 2], key[:, 1], key[:, 0]))
    key, z = key[order], points[order, 2]
    start = np.flatnonzero(np.r_[True, np.any(np.diff(key, axis=0) != 0, axis=1)])
    out = {}
    for a, b in zip(start, np.r_[start[1:], len(key)]):
        if b - a >= mp.CELL_PIXELS:
            out[int(key[a, 0]), int(key[a, 1])] = float(np.percentile(z[a:b], 95))
    return out


def inside(points, cells):
    """Points whose patch is in `cells` or touches it."""
    wide = {(i + a, j + b) for i, j in cells for a in (-1, 0, 1) for b in (-1, 0, 1)}
    key = np.floor(points[:, :2] / mp.CELL_M).astype(int)
    return np.fromiter(((i, j) in wide for i, j in key.tolist()), bool, len(points))


def steady(pairs):
    """Each empty-table pixel takes the nearest depth within EDGE_PIXELS, so the arm's jittering outline does not count as raised."""
    out = []
    for before, after, cal in pairs:
        z = np.where(before.depth_m > 0, before.depth_m, np.nan)
        near = np.pad(z, EDGE_PIXELS, constant_values=np.nan)
        for axis in (0, 1):
            near = reduce(np.fmin, [np.roll(near, k, axis) for k in range(-EDGE_PIXELS, EDGE_PIXELS + 1)])
        cut = slice(EDGE_PIXELS, -EDGE_PIXELS)
        out.append((replace(before, depth_m=near[cut, cut]), after, cal))
    return out


def in_tray(views, mug_xy, spots):
    """Most patches of one camera that stand above the tray bed where that camera sees the tray. Smeared edges raise one or two, a flat tile covers more."""
    most = 0
    for (points, _), spot in zip(views, spots):
        p = points[np.linalg.norm(points[:, :2] - mug_xy, axis=1) > .08] - [*spot, 0.]
        p = p[np.all(np.abs(p[:, :2]) < tray.HALF - 3 * tray.WALL, axis=1)]
        most = max(most, int(np.sum(mp._cells(p[:, :2], p[:, 2])[1] > tray.BED + min(tray.TILE_HEIGHTS) / 2)))
    return most


def look(pairs):
    """Mug, tray and unknown things. Raises ValueError when mug or tray cannot be trusted."""
    views = mp.clouds(steady(mp.level_table(pairs)))
    raised = [p[up] for p, up in views]
    maps = [patches(p) for p in raised]
    tall = {c for m in maps for c, h in m.items() if h > mp.MUG_ABOVE_M}
    best = None
    for g in groups(tall):
        span = np.ptp(np.array(g), axis=0) + 1
        top = max(m.get(c, 0) for m in maps for c in g)
        if top < .098 or span.max() < 6:
            continue  # Not as high or wide as the mug.
        mine = [p[inside(p, g)] for p in raised]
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
        raise ValueError("没有找到杯子")
    cost, pose, single, mine = best
    if min(mp.handle_points(v, own) for v, (_, own) in zip(mine, single)) < mp.HEADING_MIN_POINTS:
        raise ValueError("缺少杯把观测")
    if cost > mp.MISFIT_M:
        raise ValueError("看到的形状与当前杯型不符，或杯子紧挨着别的东西")
    if mp._apart_deg(single[0][1][2], single[1][1][2]) > mp.HEADING_MAX_DISAGREEMENT_DEG:
        raise ValueError("两台相机的杯把方向不一致")
    if np.linalg.norm(single[0][1][:2] - single[1][1][:2]) > mp.APART_M:
        raise ValueError("两台相机的杯子位置相差太大")
    low = [p[~inside(p, [c for m in maps for c, h in m.items() if h > LOW_M])] for p in raised]
    spot = mp.fit_tray(low, pose[:2])[1][:2]
    spots = [mp.fit_tray([v], pose[:2])[1][:2] for v in low]
    if np.linalg.norm(spots[0] - spots[1]) > mp.APART_M:
        raise ValueError("双相机的托盘位置不一致")
    if in_tray(views, pose[:2], spots) > mp.OTHER_PATCHES:
        raise ValueError("托盘里有别的东西")
    left = {}
    for (points, up), (_, own), xy in zip(views, single, spots):
        p = points[up]
        near = np.minimum(np.abs(mp.distance(p, own, mp.MUG_BOXES, mp.CENTER_Z)), np.abs(mp.distance(p, [*xy, 0.], mp.TRAY_BOXES, 0.)))
        for c, h in patches(p[near > mp.NEAR_M]).items():
            left[c] = max(h, left.get(c, 0.))
    things = [{c: left[c] for c in g} for g in groups(left) if len(g) >= 3]
    return dict(center_xy_m=pose[:2].tolist(), yaw=float(np.degrees(pose[2]) % 360), tray_xy_m=spot.tolist(), things=things)


def columns(things):
    """The seen things as few boxes: runs of neighbouring patches, each as high as its highest patch."""
    out = []
    for t in things:
        for j in {j for _, j in t}:
            line = sorted(i for i, jj in t if jj == j)
            for _, run in itertools.groupby(enumerate(line), lambda e: e[1] - e[0]):
                run = [i for _, i in run]
                h = max(t[i, j] for i in run) + MARGIN_M
                x0, x1 = run[0] * mp.CELL_M - MARGIN_M, (run[-1] + 1) * mp.CELL_M + MARGIN_M
                out.append(("box", (x0 + x1) / 2, (j + .5) * mp.CELL_M, h / 2, (x1 - x0) / 2, mp.CELL_M / 2 + MARGIN_M, h / 2, 0.))
    return out


def middle(thing):
    return (np.mean(list(thing), axis=0) + .5) * mp.CELL_M


def session_for(yaw):
    from first_robots.mug_session import MugSession, TrayScene

    return MugSession(None, float(yaw) % 360, tray=TrayScene(TRAY), continuous_heading=True, staged=True, tolerant=True)


def capture(pose, things, calibration, rng):
    from first_robots import mug_vision

    task = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
    use(things)
    try:
        pairs = mug_vision.capture_mug_depth(dict(task, tray_xy_m=TRAY, tile=None), [pose[0] / 1000, pose[1] / 1000], pose[2])
    finally:
        use([])
    return dn.shoot(pairs, rng, 1., one.FRAMES, calibration)


def run_plan(seen, boxes, part, turn=0.):
    """One simulated run from the estimate: dict of session, plan, ok, reason, touched box names, trace."""
    from first_robots.mug_session import Plan, placed

    session, spot = session_for(seen["yaw"]), seen["tray_xy_m"]
    plan = Plan(session.revision, (seen["yaw"] + turn) % 360, "托盘", part, tuple(seen["center_xy_m"]), tuple(spot), None, spot[0])
    use(boxes)
    try:
        _, report, trace = session.simulate(plan)
    finally:
        use([])
    last = (report["phase_checkpoints"] or [{}])[-1]
    touched = [n for row in last.get("blocking_contacts", []) for n in row[:2] if str(n).startswith("thing_")]
    return dict(session=session, plan=plan, ok=bool(placed(report, part)), reason=report["reason"], touched=touched, trace=trace, facts=report)


def owned(things):
    """(boxes, index of the thing each box belongs to)."""
    parts = [columns([t]) for t in things]
    return [b for p in parts for b in p], [k for k, p in enumerate(parts) for _ in p]


def preview(seen, things, parts=PARTS):
    """(first run that passes with `things` in the way or None, all runs)."""
    runs = []
    for part in parts:
        runs.append(run_plan(seen, columns(things), part))
        if runs[-1]["ok"]:
            return runs[-1], runs
    return None, runs


def in_the_way(seen, things, run):
    """Things that a run on the otherwise empty table would have touched at any moment."""
    if not things:
        return set()
    boxes, owner = owned(things)
    task = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
    task["tray_xy_m"] = tuple(seen["tray_xy_m"])
    task["cylinder"]["initial_center_world_m"][:2] = seen["center_xy_m"]
    model, data = with_boxes(boxes)(task["model"], task, run["plan"].yaw)
    name = {model.geom(f"thing_{k}").id: owner[k] for k in range(len(boxes))}
    hit = set()
    for q in run["trace"]["qpos"][::STRIDE]:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        for ct in data.contact:
            if ct.dist < 0:
                hit |= {name[g] for g in (int(ct.geom1), int(ct.geom2)) if g in name}
    return hit


def turns(seen):
    from first_robots.mug_session import TURN_TARGETS_DEG

    return sorted(((t - seen["yaw"] + 180) % 360 - 180 for t in TURN_TARGETS_DEG), key=abs)


def options(seen, things, turn):
    """[(number of things to take away, part, things)] for one heading, from runs on the empty table."""
    from first_robots.mug_session import TURN_SLACK_DEG

    out = []
    for part in PARTS:
        hit = set()
        for slack in (0,) if turn == 0 else (0, -TURN_SLACK_DEG, TURN_SLACK_DEG):  # Nobody turns a mug exactly.
            run = run_plan(seen, [], part, turn + slack)
            if not run["ok"]:
                break
            hit |= in_the_way(seen, things, run)
        else:
            out.append((len(hit), part, sorted(hit)))
    return out


def advise(seen, things):
    """Fewest changes by a person after which a full preview passes: dict(turn, take) or None. Taking away comes before turning."""
    found = [(n, 0, 0., part, hit) for n, part, hit in options(seen, things, 0.)]
    for turn in turns(seen):
        if found and min(found)[0] <= 1:
            break  # One change is the least a person can do.
        found += [(n + 1, 1, turn, part, hit) for n, part, hit in options(seen, things, turn)]
    for n, _, turn, part, hit in sorted(found, key=lambda f: (f[0], f[1], abs(f[2]))):
        rest = columns([t for k, t in enumerate(things) if k not in hit])
        if run_plan(seen, rest, part, turn)["ok"]:
            return dict(turn=turn, take=hit, part=part)
    return None


def turn_only(seen):
    """What the console says today: a heading that would do on an empty table."""
    for turn in turns(seen):
        if options(seen, [], turn):
            return dict(turn=turn, take=[])
    return None


def say(seen, things, advice):
    """The advice in words, seen from the arm."""
    out = []
    for k in advice["take"]:
        dx, dy = middle(things[k]) - seen["center_xy_m"]
        side = ("左" if dy > 0 else "右") if abs(dy) > abs(dx) else ("后面" if dx > 0 else "前面")
        out.append(f"拿走杯子{side}{'边' if len(side) == 1 else ''}约 {100 * np.hypot(dx, dy):.0f} cm 处、高约 {100 * max(things[k].values()):.0f} cm 的东西")
    if advice["turn"]:
        out.append(f"把杯把{'逆' if advice['turn'] > 0 else '顺'}时针转约 {abs(advice['turn']):.0f}°")
    return "请" + "，再".join(out) + "。"


def carry_out(run, pose, things):
    use(things)
    try:
        return one.trial_in(run["session"], run["plan"], np.array(pose[:2]) / 1000, pose[2], TRAY)
    finally:
        use([])
