"""Other things on the table: what they are, how they stand in the simulated scene, and whether anything happened to them."""
import math

import mujoco
import numpy as np

# What lies on a table beside a mug, a few of each size: kind, width, depth, height in mm, weight in kg. Round numbers from a ruler's point of view, not one product.
THINGS = dict(phone=("box", 75, 155, 9, .2), book=("box", 130, 190, 18, .4), notebook=("box", 150, 210, 8, .25), mouse=("box", 62, 112, 38, .1), glasses=("box", 70, 160, 45, .1),
              bowl=("can", 120, 120, 55, .3), tissue=("box", 115, 230, 60, .2), glass=("can", 70, 70, 95, .25), can=("can", 66, 66, 122, .37), bottle=("can", 66, 66, 210, .55))
SLIDE = .4                                                             # friction on the table, as for the steel mug


def add(spec, things):
    """Rows (kind, x, y, z, a, b, c, turn) in m and rad stand fixed, as in a preview; with a weight as ninth number the thing may be pushed or
    fall; a tenth is its friction."""
    for k, (kind, x, y, z, a, b, c, turn, *kg) in enumerate(things):
        at, quat = [x, y, z], [math.cos(turn / 2), 0, 0, math.sin(turn / 2)]
        body = spec.worldbody
        if kg:
            body = spec.worldbody.add_body()
            body.name, body.pos, body.quat = f"thing_{k}", at, quat
            body.add_freejoint()
            at, quat = [0, 0, 0], [1, 0, 0, 0]
        g = body.add_geom()
        g.name, g.pos, g.quat = f"thing_{k}", at, quat
        g.type, g.size = (mujoco.mjtGeom.mjGEOM_BOX, [a, b, c]) if kind == "box" else (mujoco.mjtGeom.mjGEOM_CYLINDER, [a, c, 0])
        g.rgba = [.86, .67, .22, 1]
        if kg:
            g.mass, g.friction, g.priority, g.condim = kg[0], [kg[1] if len(kg) > 1 else SLIDE, .005, .0001], 1, 4


def gap(t, p):
    """m between the outside of a thing and a point, or an array of them; less than 0 inside."""
    dx, dy = np.moveaxis(np.asarray(p, float), -1, 0)
    dx, dy = dx - t[1], dy - t[2]
    if t[0] == "can":
        return np.hypot(dx, dy) - t[4]
    c, s = math.cos(t[7]), math.sin(t[7])
    u, w = abs(dx * c + dy * s) - t[4], abs(dy * c - dx * s) - t[5]
    return np.where(np.maximum(u, w) > 0, np.hypot(np.maximum(u, 0), np.maximum(w, 0)), np.maximum(u, w))


def edge(t):
    """Points round a thing's foot, no two farther apart than about 30 mm."""
    if t[0] == "can":
        a = np.arange(0, 2 * np.pi, .3)
        return np.array(t[1:3]) + t[4] * np.c_[np.cos(a), np.sin(a)]
    across, along = np.linspace(-t[4], t[4], 2 + int(t[4] / .012)), np.linspace(-t[5], t[5], 2 + int(t[5] / .012))
    ring = np.vstack([np.c_[across, 0 * across + e * t[5]] for e in (-1, 1)] + [np.c_[0 * along + e * t[4], along] for e in (-1, 1)])
    c, s = math.cos(t[7]), math.sin(t[7])
    return np.array(t[1:3]) + ring @ np.array([[c, s], [-s, c]])


def apart(one, two):
    """m between the outsides of two things."""
    return float(min(gap(one, edge(two)).min(), gap(two, edge(one)).min()))


def parted(things, pose, radius, room=.006):
    """What is seen standing in the mug, or all but touching it, stands beside it: both were seen a little wrong. The previews put the mug up to
    5 mm beside where it was seen; there it must not stand in a thing either."""
    at, out = np.array(pose[:2]) / 1000, []
    for t in things:
        for _ in range(4):
            short = radius + room - float(gap(t, at))
            if short <= 0:
                break
            away = np.array(t[1:3]) - at
            away = away / max(float(np.hypot(*away)), 1e-6) * (short + .0005)
            t = (t[0], t[1] + away[0], t[2] + away[1], *t[3:])
        out.append(t)
    return out


class Watch:
    """What the arm or the mug does to the things."""

    def __init__(self, model, data):
        self.model, self.data, self.cup = model, data, model.body("task_cylinder").id
        self.geoms = {g: model.geom(g).name for g in range(model.ngeom) if model.geom(g).name.startswith("thing_")}
        self.still = {model.geom("floor").id} | {g for g in range(model.ngeom) if model.geom(g).name.startswith("tray_")} | set(self.geoms)
        self.start = {g: (data.geom_xpos[g].copy(), data.geom_xmat[g].reshape(3, 3)[:, 2].copy()) for g in self.geoms}
        self.force, self.what, self.meant, self.pressed = 0., "", None, 0.       # meant: the thing that is to be pushed, and how hard it was

    def __call__(self, name):
        each, push = np.zeros(6), 0.
        for i, c in enumerate(self.data.contact):
            one, two = (c.geom1, c.geom2) if c.geom1 in self.geoms else (c.geom2, c.geom1)
            if one in self.geoms and two not in self.still and c.dist < 0:
                mujoco.mj_contactForce(self.model, self.data, i, each)
                if self.geoms[one] == self.meant and self.model.geom_bodyid[two] != self.cup:
                    push += float(np.linalg.norm(each[:3]))
                    continue
                n = max(float(np.linalg.norm(each[:3])), 1e-3)
                if n > self.force:
                    self.force, self.what = n, f"{self.geoms[one]} / {self.model.body(self.model.geom_bodyid[two]).name} ({name})"
        self.pressed = max(self.pressed, push)

    def own(self, pair):
        """Whether these two names are a thing and what it stands on: no business of the arm's."""
        if self.meant in pair:
            return True
        a, b = sorted(pair, key=lambda n: not n.startswith("thing_")) if len(pair) == 2 else (next(iter(pair)),) * 2
        return a.startswith("thing_") and (b == "floor" or b.startswith(("tray_", "thing_")))

    def result(self):
        moved = lambda rest: max((1000 * float(np.linalg.norm(self.data.geom_xpos[g][:2] - p[:2])) for g, (p, _) in self.start.items() if not rest or self.geoms[g] != self.meant), default=0.)
        turn = lambda g: self.data.geom_xmat[g].reshape(3, 3)[:, 0]
        lean = max((math.degrees(math.acos(min(1., abs(float(self.data.geom_xmat[g].reshape(3, 3)[:, 2] @ u))))) for g, (_, u) in self.start.items()), default=0.)
        return dict(thing_n=round(self.force, 1), thing=self.what, pressed_n=round(self.pressed, 1), thing_moved_mm=round(moved(False), 1), knocked_mm=round(moved(True), 1), thing_lean=round(lean, 1),
                    things=[(*map(float, self.data.geom_xpos[g]), math.atan2(turn(g)[1], turn(g)[0])) for g in sorted(self.geoms, key=lambda g: int(self.geoms[g][6:]))])


GROW_MM = 10.                                    # so much wider and higher than seen a thing counts when a way round it is looked for: seeing and the arm's own sway
STEP_RAD = .05
UPS, ROUNDS, SPOTS, OVERS = (30, 60, 90, 120, 150, 190), (0, -40, 40, -80, 80), (0, -30, 30), (0, 40, 80, 130)      # mm: how high it is carried, how far in or out on the way round, where in the tray, how much higher the hand comes and leaves


def grown(things, mm=GROW_MM):
    m = mm / 1000
    return [(kind, x, y, z + m / 2, a + m, b + m, c + m / 2, turn) for kind, x, y, z, a, b, c, turn, *_ in things]


class Clear:
    """Which things the arm, or the mug in its hand, would meet on a way, from their shapes alone: no forces, a thousand times quicker than a preview."""

    def __init__(self, way, seen, things, jaw=None, wider=GROW_MM):
        from research.protocols import gentle as g

        g.use(way)
        self.g, self.way, self.seen = g, way, seen
        task = g.setting(dict(way, others=grown(things, wider)), seen)
        self.model, self.data = g.scene(task, [*g.HOME, way["open"] if jaw is None else jaw], seen[2])
        self.jaw = way["open"] if jaw is None else jaw
        m = self.model
        self.things = {k: int(m.geom(k).name[6:]) for k in range(m.ngeom) if m.geom(k).name.startswith("thing_")}
        mine = lambda k: m.geom_bodyid[k] != 0
        self.arm = {k for k in range(m.ngeom) if mine(k) and m.body(m.geom_bodyid[k]).name != "task_cylinder"}
        self.tray = {k for k in range(m.ngeom) if m.geom(k).name.startswith("tray_") or m.geom(k).name == "floor"}
        self.handle = {k for k in range(m.ngeom) if m.geom(k).name.startswith("handle")}         # the finger may slide along it: that is for the previews to judge
        self.half, self.count = g.CUP.height / 2, 0
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE                       # or a thing that is put elsewhere would be looked for where it was

    def put(self, k, x, y):
        """Thing k stands there from now on."""
        for one, other in self.things.items():
            if other == k:
                self.model.geom_pos[one][:2] = x, y

    def pose(self, q, mug):
        """mug: x, y, height of its foot (m), direction (rad)."""
        d = self.data
        d.qpos[:6] = *q, self.jaw
        d.qpos[6:13] = mug[0], mug[1], mug[2] + self.half, math.cos(mug[3] / 2), 0, 0, math.sin(mug[3] / 2)
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_collision(self.model, d)
        self.count += 1

    def along(self, rows, mugs, free=False):
        """The things met between these joint angles, as a set; -1 stands for the mug or the tray, asked only when the hand is `free`. A mug that
        stands still meets nothing, however near; one that moves may come no nearer to a thing than GROW_MM or than it stood at first."""
        met, still, stood = set(), all(tuple(m) == tuple(mugs[0]) for m in mugs), {}
        if not still:
            self.pose(rows[0], mugs[0])
            for thing, _, dist in self.touching():
                stood[thing] = min(stood.get(thing, 0.), dist)
        for (q0, m0), (q1, m1) in zip(zip(rows, mugs), zip(rows[1:], mugs[1:])):
            q0, q1, m0, m1 = (np.asarray(v, float) for v in (q0, q1, m0, m1))
            n = max(1, math.ceil(float(np.abs(q1 - q0).max()) / STEP_RAD))
            for f in np.arange(1, n + 1) / n:
                self.pose(q0 + f * (q1 - q0), m0 + f * (m1 - m0))
                for thing, two, dist in self.touching():
                    if two in self.arm or not still and dist < stood.get(thing, .002) - .002:
                        met.add(thing)
                if free and any(c.dist < 0 and (c.geom1 in self.arm) != (c.geom2 in self.arm) and not {c.geom1, c.geom2} & (self.handle | set(self.things)) for c in self.data.contact):
                    met.add(-1)
        return met

    def touching(self):
        """(thing, what touches it, how deep) for the arm and the mug as they are now."""
        for c in self.data.contact:
            one, two = (c.geom1, c.geom2) if c.geom1 in self.things else (c.geom2, c.geom1)
            if c.dist < 0 and one in self.things and two not in self.tray and two not in self.things:
                yield self.things[one], two, c.dist


def homeward(reach, clear, start, mug, raised, least=0):
    """From where the arm rests to `start`, the hand free and the mug standing: (joint angles in between, things met), the way with the fewest. `raised`: the hand above
    `start` at growing heights, as far as the arm gets there; at least the first `least` of them are used, straight up."""
    home = clear.g.HOME
    turned = np.array([start[0], *home[1:4], start[4]])
    best = [], {-2}                                              # -2: no such way
    for between in (*(() if least else ([], [turned])), *[[turned, *raised[:k][::-1]] for k in range(1, len(raised) + 1)], *[raised[:k][::-1] for k in range(1, len(raised) + 1)]):
        met = clear.along([home, *between, start], [mug] * (len(between) + 2), free=True)
        if best[1] == {-2} or len(met) < len(best[1]):
            best = between, met
        if not met:
            break
    return best


class Remember:
    """gentle.Reach that answers the same question only once, and nothing more on a way where the mug itself cannot be brought to some place."""

    def __init__(self, reach):
        self.reach, self.known, self.start, self.dead = reach, {}, reach.q.copy(), False
        self.model, self.data, self.frame, self.settings = reach.model, reach.data, reach.frame, reach.settings

    def anew(self):
        self.reach.q, self.reach.first, self.dead = self.start.copy(), None, False

    def __call__(self, centre, z, gap=0., back=0.):
        if self.dead:
            return None
        key = (*(round(float(v), 5) for v in (*centre, z, gap, back)), self.reach.first is None)
        if key not in self.known:
            q = self.reach(centre, z, gap, back) if back else self.reach(centre, z, gap)
            self.known[key] = q, self.reach.first
        q, self.reach.first = self.known[key]
        if q is not None:
            self.reach.q[:5] = q
        elif not gap and not back:
            self.dead = True
        return q


def ways_round(way, seen, things, enough=2, every=False):
    """The cheapest ways to take the mug as `way` does and meet none of the things: as low as possible, little detour. `every`: also those that do meet
    some, with the set of them, to find out what is in the way most."""
    from research.protocols import gentle as g

    clear, out = Clear(way, seen, things), []
    reach = Remember(g.setup(way, seen, seen, None)[0])
    foot, yaw = (seen[0] / 1000, seen[1] / 1000, 0.), math.radians(seen[2])
    base_over = way.get("over", way["up"] + 20)
    there, back = {}, {}

    def poses(**more):
        reach.anew()
        w = dict(way, over=base_over, **more) if "over" not in more else dict(way, **more)
        got = g.route(reach, w, seen)
        return w, got

    def ends(over):
        """Down to the mug, from rest."""
        if over not in there:
            _, (parts, *_rest) = poses(over=base_over + over)
            down = parts[0]
            if any(q is None for q in down):
                there[over] = None
            else:
                mug = [(*foot, yaw)] * len(down)
                met = clear.along(down[:-1], mug[:-1], free=True) | clear.along(down[-2:], mug[-2:])
                raised = lifted(reach, down[0], 3)
                come, more = homeward(reach, clear, down[0], mug[0], raised)
                there[over] = come, met | more
        return there[over]

    def leave(over, spot):
        if (over, spot) not in back:
            _, (parts, _a, b, *_rest) = poses(over=base_over + over, spot=spot)
            off = parts[5]
            if any(q is None for q in [*parts[4], *off]):
                back[over, spot] = None
            else:
                turn = yaw - (parts[5][0][0] - parts[0][-1][0])
                mug = (*b, .004, turn)
                met = clear.along([parts[4][-1], *off], [mug] * (len(off) + 1))
                go, more = homeward(reach, clear, off[-1], mug, lifted(reach, off[-1], 3))
                back[over, spot] = go[::-1], met | more
        return back[over, spot]
    combos = sorted(((up + .5 * abs(aside) + .3 * abs(spot), up, aside, spot) for up in UPS for aside in ROUNDS for spot in SPOTS))
    down = poses()[1][0][0]
    near, held_ = (way["open"],) * 2 if any(q is None for q in down) else g.jaws(reach.model, down, way, seen)
    clear.jaw = near
    seen_low = {over: ends(over) for over in OVERS}
    if not any(x and (every or not x[1]) for x in seen_low.values()):
        return out
    low_enough = {}                                              # for each detour the height at which the arm no longer gets everywhere
    for cost, up, aside, spot in combos:
        if up >= low_enough.get((aside, spot), math.inf):
            continue
        w, (parts, a, b, low, _deep) = poses(up=up, round=aside, spot=spot)
        held = [*parts[1], *parts[2], *parts[3]]
        if any(q is None for q in [parts[0][-1], *held]):
            low_enough[aside, spot] = up if up > UPS[0] else math.inf
            continue
        q0 = parts[0][-1]
        places = [(*a, h) for h in np.linspace(0, up / 1000, 5)[1:]] + [(*c, up / 1000) for c in g.line(a, b, 13, aside / 1000)[1:]] + [(*b, h) for h in np.linspace(up / 1000, .01, 4)[1:]]
        clear.jaw = held_
        met = clear.along([q0, *held], [(*a, 0., yaw)] + [(*p, yaw - (q[0] - q0[0])) for p, q in zip(places, held)])
        clear.jaw = near
        if met and not every:
            continue
        ends_there = [(len(met | x[1] | y[1]), over, x, y) for over in OVERS for x in [seen_low[over]] for y in [leave(over, spot)] if x and y]
        if not ends_there:
            continue
        n, over, x, y = min(ends_there, key=lambda e: e[:2])
        met = met | x[1] | y[1]
        if met and not every:
            continue
        out.append((cost + .2 * over, met, dict(w, over=base_over + over, come=x[0], go=y[0], jaw=near, others=[t[:8] for t in things])))
        if not every and len(out) >= enough:
            break
    return sorted(out, key=lambda e: (len(e[1]), e[0]))


def lifted(reach, q, steps, rise=.05):
    """The hand as at joint angles `q`, higher and higher, as far as the arm gets there with the same slant."""
    from research.protocols import rim_grasp as rg

    d, out = reach.data, []
    d.qpos[:5] = q
    mujoco.mj_forward(reach.model, d)
    at = d.site_xpos[reach.frame].copy()
    last = d.qpos[:6].copy()
    for k in range(1, steps + 1):
        got = rg.solve(reach.model, at + [0, 0, rise * k], last, reach.settings)
        if not got["converged"]:
            break
        last = np.array(got["qpos_rad"])
        out.append(last[:5].copy())
    return out


def on_the_table(move, w, seen):
    """A way that leaves the mug on the table, "push", "haul" or "drag": joint angles of the hand going there, of the mug on its way, of the hand leaving;
    where the mug is meanwhile; and the arm's solver. None where the arm does not get there."""
    from research.protocols import gentle as g
    from research.protocols import mug_moves as mm
    from research.protocols import steel

    yaw, here = math.radians(seen[2]), (seen[0] / 1000, seen[1] / 1000)
    if move == "push":
        found = w.get("route") or steel.swept(w, seen)
        if not found:
            return None
        g.use(w)
        task = g.setting(w, seen)
        reach = g.Reach(steel.arm(str(task["model"])), w, task["side_pose_ik"], [*found[0][0], steel.SHUT], seen[2])
        (away, left, by), (r, out, _) = mm.does(w, seen), steel.polar(seen)
        b = g.BASE + (r + away) / 1000 * math.cos(math.radians(out) + left / r), (r + away) / 1000 * math.sin(math.radians(out) + left / r)
        mugs = [(*(np.array(here) + f * np.subtract(b, here)), 0., yaw + f * math.radians(by)) for f in np.linspace(0, 1, len(found[1]))]
        return *found, mugs, reach
    reach, _ = g.setup(w, seen, seen, None)
    (down, path, off), a, b = steel.haul_route(reach, w, seen) if move == "haul" else g.drag_route(reach, w, seen)
    if any(q is None for q in down + path + off):
        return None
    return down, path, off, [(*p, 0., yaw - (q[0] - down[-1][0])) for p, q in zip(g.line(a, b, len(path) + 1)[1:], path)], reach


def moving_round(move, w, seen, things):
    """(things met, the way with its ends from and to the arm's rest), or None where the arm does not get there."""
    from research.protocols import gentle as g
    from research.protocols import steel

    got = on_the_table(move, w, seen)
    if not got:
        return None
    down, path, off, mugs, reach = got
    first, clear = (seen[0] / 1000, seen[1] / 1000, 0., math.radians(seen[2])), Clear(w, seen, things, steel.SHUT if move == "push" else g.jaws(reach.model, down, w, seen)[0])
    met = clear.along(down, [first] * len(down)) | clear.along([down[-1], *path], [first, *mugs]) | clear.along([path[-1], *off], [mugs[-1]] * (len(off) + 1))
    come, one = homeward(reach, clear, down[0], first, lifted(reach, down[0], 3))
    go, two = homeward(reach, clear, off[-1], mugs[-1], lifted(reach, off[-1], 3))
    return met | one | two, dict(w, come=come, go=go[::-1], jaw=clear.jaw, others=[t[:8] for t in things], **(dict(route=(down, path, off)) if move == "push" else {}))


def whole(move, w, seen):
    """Every place of a way out of ways_round ("lift") or moving_round, from rest to rest: joint angles and where the mug is then."""
    from research.protocols import gentle as g

    if move != "lift":
        down, path, off, mugs, _ = on_the_table(move, w, seen)
        first, last = [g.HOME, *w["come"], *down], [*off, *w["go"], g.HOME]
        return first + [*path] + last, [(seen[0] / 1000, seen[1] / 1000, 0., math.radians(seen[2]))] * len(first) + mugs + [mugs[-1]] * len(last)
    reach, _ = g.setup(w, seen, seen, None)
    (down, lift, over, lower, slow, off), a, b, low, deep = g.route(reach, w, seen)
    yaw, up, q0 = math.radians(seen[2]), w["up"] / 1000, down[-1][0]
    turned = lambda p, q: (*p, yaw - (q[0] - q0))
    first = [g.HOME, *w["come"], *down]
    held = [*zip([(*a, h) for h in np.linspace(0, up, 5)[1:]], lift), *zip([(*c, up) for c in g.line(a, b, 13, w.get("round", 0) / 1000)[1:]], over), *zip([(*b, h) for h in np.linspace(up, .01, 4)[1:]], lower)]
    last = [*slow, *off, *w["go"], g.HOME]
    return first + [q for _, q in held] + last, [(*a, 0., yaw)] * len(first) + [turned(p, q) for p, q in held] + [turned((*b, .004), slow[-1])] * len(last)
