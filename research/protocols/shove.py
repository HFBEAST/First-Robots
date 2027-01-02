"""A thing that stands where the arm has to go is pushed aside, standing, with the closed fingers pointing straight down beside it.

Dogar and Srinivasa (Autonomous Robots 33, 2012) call the room that the arm and the thing in its hand sweep through the negative goal region: whatever
stands in it has to go out of it, no matter where to. Here that room comes from the ways of others.py, and as in Saxena and Likhachev (2023) every push
is first played in the simulator. Finger tips close to the table push low, so that even a tall bottle stays on its foot.

Three limits stood here that were none (2 January 2027). The flat side of the fingers had to face the way they go; the thing had to end where it was meant to, though
only the room has to be free; and a phone or a notebook was held to be too low to be pushed by its side, which had never been tried. In their place was a finger tip
pressed on the middle and drawn along (top-sliding: Hang et al., RA-L 4, 2019). Sent to a fixed depth it pressed with 18 to 26 N, and was taken out again."""
import math
from functools import lru_cache

import mujoco
import numpy as np

from research.protocols import gentle as g
from research.protocols import others as o
from research.protocols import outcome_check as oc
from research.protocols import rim_grasp as rg
from research.protocols.steel import FIST, HOOKS, SHUT

TIP_MM, LEAST_MM, BESIDE_MM, OFF_MM = 6., 3., 14., 14.          # the lowest point of the hand above the table, half the height of a low thing but at least LEAST_MM; so far beside the thing it comes down; so far it goes back from it
SLANTS, SKEWS = (90, 65, 45, 25, 5), (0, 20, -20)          # degrees down: straight down the arm gets 280 mm far, slanted farther; degrees between the flat side of the fingers and the way they go
M_S = .05                                         # quick of the push
BACKS_MM = 40, 80, 120                            # back from the thing before the hand rises
HANDLE_LOW = .01                                 # m, the lowest point of both mugs' handles above the foot
HEIGHTS = .02, .04, .06, .08                     # m of the finger tips at first; then the hand goes down until TIP_MM are left
SETS = 4                                          # so many sets of things in the way are looked into, the smallest first
PLACES, MOST = 9, 90                              # so many places are planned for at a time; so many pushes of one thing are previewed at most
SPARE_MM = 15                                     # a little farther than it must go, if there is room: at the next look it would seem to be in the way again
WRONG_MM = 40                                     # a real push that ends so far from where the previews ended did not go as thought
FAR_MM, TURNS = tuple(range(30, 260, 15)), tuple(range(0, 360, 15))             # how far and which way, from straight away from the arm
TABLE = (100, 575, -330, 350)                     # where things may be put, mm in the arm's frame: table that the photos of the empty table show
LIGHT, HEAVY, DENSE, SLIPPERY, ROUGH = .1, .9, 3000, .24, .56               # kg and friction that a thing nobody knows may have; but it weighs no more than DENSE kg/m3, a little more than glass: no phone weighs .9 kg


def size(thing, u):
    """Half the width of a thing in direction u, m."""
    kind, _, _, _, a, b, _, turn, *_ = thing
    return a if kind == "can" else a * abs(u @ [math.cos(turn), math.sin(turn)]) + b * abs(u @ [-math.sin(turn), math.cos(turn)])


def weights(thing):
    """The four extremes of (kg, friction) that it is previewed with."""
    kind, _, _, _, a, b, c, *_ = thing
    heavy = max(LIGHT, min(HEAVY, DENSE * (math.pi * a * a if kind == "can" else 4 * a * b) * 2 * c))
    return [(kg, mu) for kg in (LIGHT, heavy) for mu in (SLIPPERY, ROUGH)]


def round_(thing):
    return thing[4] if thing[0] == "can" else math.hypot(thing[4], thing[5])


@lru_cache(8)
def shapes(cup, seen, things, wider):
    """others.Clear for the closed hand, made once for all pushes that are thought of after one look."""
    way = next(w for w in (*HOOKS, *g.WAYS) if w.get("cup", "small") == cup)
    return o.Clear(way, seen, things, SHUT, wider)


def swept(clear, rows, mugs, height):
    """Where the arm, or the mug in its hand, is lower than `height` (m) on this way: points on the table, m."""
    points, out, ring = clear.g.points_of(clear.model, whole=True), [], np.arange(0, 2 * np.pi, .3)
    ring, handle = clear.g.CUP.radius * np.c_[np.cos(ring), np.sin(ring)], np.array([(clear.g.CUP.radius + out_, aside) for out_ in np.arange(0, .045, .01) for aside in (-.009, 0., .009)])
    for (q0, m0), (q1, m1) in zip(zip(rows, mugs), zip(rows[1:], mugs[1:])):
        q0, q1, m0, m1 = (np.asarray(v, float) for v in (q0, q1, m0, m1))
        n = max(1, math.ceil(float(np.abs(q1 - q0).max()) / o.STEP_RAD))
        for f in np.arange(1, n + 1) / n:
            at, d = m0 + f * (m1 - m0), clear.data
            d.qpos[:5] = q0 + f * (q1 - q0)
            mujoco.mj_kinematics(clear.model, d)
            for b, p in points.items():
                w = p @ d.xmat[b].reshape(3, 3).T + d.xpos[b]
                out.append(w[w[:, 2] < height][:, :2])
            if at[2] < height:
                out.append(at[:2] + ring)
            if at[2] + HANDLE_LOW < height:                        # the handle turns and slides with the mug
                c, s = math.cos(at[3]), math.sin(at[3])
                out.append(at[:2] + handle @ np.array([[c, s], [-s, c]]))
    return np.unique(np.round(np.vstack(out), 3), axis=0)


@lru_cache(4)
def hand(cup):
    """The arm by itself, read once in each process: (model, its points, how its angles are found)."""
    way = next(w for w in (*HOOKS, *g.WAYS) if w.get("cup", "small") == cup)
    g.use(way)
    task = g.setting(way, (300., 0., 0.))
    model = mujoco.MjModel.from_xml_path(str(task["model"]))
    return model, g.points_of(model, whole=True), task["side_pose_ik"]


class Fist:
    """The closed fingers pointing down, straight or slanted, their flat side, 36 mm wide, towards `turn` (rad) all the way; `side` 1 or -1: which of the two flat sides."""

    def __init__(self, way, turn, side, down=90):
        self.model, self.points, settings = hand(way.get("cup", "small"))
        g.use(way)
        self.data, self.site = mujoco.MjData(self.model), self.model.site("gripperframe").id
        self.settings, self.start = dict(settings, pitch_down_rad=math.radians(down)), np.array([0., -.3, .6, 1.2, 0., SHUT])
        self.yaw, self.middle = turn + side * math.pi / 2, FIST[2] * np.array([math.cos(turn + side * math.pi / 2), math.sin(turn + side * math.pi / 2)])
        self.most = self.model.jnt_range[4, 1] - .02

    def at(self, x, y, z, q=None):
        """Joint angles with the middle of the fingers at x, y, or None."""
        q = np.array(self.start if q is None else np.r_[q, SHUT])
        for _ in range(8):
            got = rg.solve(self.model, np.array([x - self.middle[0], y - self.middle[1], z]), q, dict(self.settings, wrist_roll_rad=q[4]))
            if not got["converged"]:
                return None
            q = np.array(got["qpos_rad"])
            self.data.qpos[:6] = [*q[:5], SHUT]
            mujoco.mj_forward(self.model, self.data)
            turn = self.data.site_xmat[self.site].reshape(3, 3)
            now, steep = math.atan2(turn[1, 2], turn[0, 2]), max(-turn[2, 0], .05)
            if abs((self.yaw - now + math.pi) % (2 * math.pi) - math.pi) < 2e-3:
                return None if self.data.ncon else q[:5].copy()
            across = math.pi / 2 - q[0]                             # level and at right angles to the arm; a slanted wrist turns the flat side less than itself
            rolled = lambda yaw: math.atan2(math.sin(yaw - across), steep * math.cos(yaw - across))
            roll = q[4] + rolled(self.yaw) - rolled(now)
            q[4] = roll - 2 * math.pi * round(roll / (2 * math.pi))
            if abs(q[4]) > self.most:
                return None
        return None

    def front(self, u, height):
        """How far it reaches from its middle in direction u, below `height`; and its lowest point. m"""
        w = np.vstack([p @ self.data.xmat[b].reshape(3, 3).T + self.data.xpos[b] for b, p in self.points.items()])
        here = self.data.site_xpos[self.site][:2] + self.middle
        w = w[np.hypot(*(w[:, :2] - here).T) < .12]
        low = float(w[:, 2].min())
        return float(((w[w[:, 2] < max(height, low + .01)][:, :2] - here) @ u).max()), low


def touched(clear, path, mug):
    """Which share of this way has gone by when the hand first touches the thing."""
    for k, (a, b) in enumerate(zip(path, path[1:])):
        for f in np.arange(1, 6) / 5:
            clear.pose(a + f * (b - a), mug)
            if any(two in clear.arm for _, two, _ in clear.touching()):
                return (k + f - .1) / (len(path) - 1)
    return 1.


def plan(job):
    """Joint angles for pushing thing k by `far` mm in direction `turn`, or None where the arm does not get there or meets something. `skew`: the flat side of
    the fingers is turned so many degrees from the way they go, as the wrist does not get round to every direction."""
    way, seen, things, k, side, turn, far, down, skew, which = job
    thing, a = things[k], math.radians(turn)
    u, n = (np.array([math.cos(b), math.sin(b)]) for b in (a, a + math.radians(skew)))
    at, top, fist, z = np.array(thing[1:3]), thing[3] + thing[6], Fist(way, a + math.radians(skew), side, down), 0.
    beside = at - n * (size(thing, n) + .03)
    for z in HEIGHTS:                                              # a flat hand would lie on the table at the height of a steep one
        if fist.at(*beside, z) is not None:
            break
    for _ in range(3):
        q = fist.at(*beside, z)
        if q is None:
            return None
        front, low = fist.front(n, top)
        z += max(LEAST_MM, min(TIP_MM, 500 * top)) / 1000 - low
    wide = max(front, fist.front(n, top + 1.2 * o.GROW_MM / 1000)[0])         # a part of the hand above the thing may reach farther
    begin, end = at - n * (size(thing, n) + wide) - u * BESIDE_MM / 1000, at - n * (size(thing, n) + front) + u * far / 1000
    if fist.at(*end, z, q) is None:
        return None
    off = end - u * OFF_MM / 1000
    path = [fist.at(*begin, z, q)]
    for p in np.linspace(begin, end, 9)[1:]:
        path.append(None if path[-1] is None else fist.at(*p, z, path[-1]))
    if path[-1] is None:
        return None
    mug = (seen[0] / 1000, seen[1] / 1000, 0., math.radians(seen[2]))
    cup, rows = way.get("cup", "small"), tuple(tuple(t[:8]) for t in things)
    late = touched(shapes(cup, tuple(seen), (rows[k],), 0), path, mug) * np.linalg.norm(end - begin) - BESIDE_MM / 1000       # the part of the hand that touches it may lie behind its foremost part, and a box is not touched at its corner
    if late > .09:
        return None
    for s in np.linspace(0, late, 2 + int(late / .015))[1:] if late > .003 else ():
        path.append(None if path[-1] is None else fist.at(*(end + u * s), z, path[-1]))
    if path[-1] is None:
        return None
    off = off + u * max(late, 0)
    last = fist.at(*off, z, path[-1])
    up = lambda p, q: [r for r in (fist.at(*p, z + h, q) for h in (.05, .1, .15, .2, .25)) if r is not None]
    if last is None:
        return None
    clear, to = shapes(cup, tuple(seen), rows, o.GROW_MM), tuple(at + u * far / 1000)
    for i, t in enumerate(rows):
        clear.put(i, *((9., 9.) if i == k else t[1:3]))
    if clear.along(path, [mug] * len(path), free=True):
        return None

    def home(where, start, q):
        """Straight up and home; or first back from the thing, as the arm does not get high enough everywhere to go over it."""
        clear.put(k, *where)
        got = o.homeward(None, clear, q, mug, up(start, q), least=1)
        for back in BACKS_MM if got[1] else ():
            b = start - u * back / 1000
            beside = fist.at(*b, z, q)
            if beside is not None and not clear.along([beside, q], [mug] * 2, free=True):
                more = o.homeward(None, clear, beside, mug, up(b, beside), least=1)
                if not more[1]:
                    return [*more[0], beside], set()
        return got
    come = home(at, begin, path[0])
    go = None if come[1] else home(to, off, last)
    if not go or go[1]:
        return None
    return dict(kind="shove", thing=k, side=side, skew=skew, down=down, turn=turn, far=far, to=to, which=which, come=come[0], path=path, go=[last, *go[0][::-1]], cup=way["cup"] if "cup" in way else "small", way=way)


def shove(p, seen, true, things, trial="", watch=None, physics=None):
    """Play it. `things`: as they really stand, with weight and friction."""
    from first_robots.held_prediction import perturbed

    way = p["way"]
    g.use(way)
    task = g.setting(dict(way, others=things), true)
    model, data = g.scene(task, [*g.HOME, SHUT], true[2])
    model = perturbed(model, *physics) if physics else model
    reach = g.Reach(mujoco.MjModel.from_xml_path(str(task["model"])), way, task["side_pose_ik"], [*g.HOME, SHUT], seen[2])
    meter = g.Meter(model, data, "body" if way["kind"] == "body" else "handle")
    name = meter.others.meant = f"thing_{p['thing']}"
    moves = [("settle", None, None, .5), ("come", [*p["come"], p["path"][0]], None, g.travel([g.HOME, *p["come"], p["path"][0]])), ("shove", p["path"][1:], None, 1. + p["far"] / 1000 / M_S),
             ("aside", p["go"][:1], None, 1.), ("go", [*p["go"][1:], g.HOME], None, g.travel([*p["go"], g.HOME])), ("look", None, None, .5)]
    why = g.run(model, data, moves, [], meter, reach, watch, trial)
    row, b = g.result(model, data, meter, why, seen[:2]), model.geom(name).id
    at, axis = data.geom_xpos[b][:2].copy(), data.geom_xmat[b].reshape(3, 3)[:, 2]
    rest = [model.geom(f"thing_{i}").id for i in range(len(things)) if i != p["thing"]]
    lean, moved = math.degrees(math.acos(min(1., abs(float(axis[2]))))), max((1000 * float(np.linalg.norm(data.geom_xpos[i][:2] - meter.others.start[i][0][:2])) for i in rest), default=0.)
    off = 1000 * math.dist(at, p["to"])
    ok = not why and lean < 5 and (trial or off < WRONG_MM) and moved < 2 and math.dist(row["pose"][:2], true[:2]) < 2 and not g.fails(meter) and (not trial or meter.others.pressed <= oc.HARD_N)
    return dict(row, ok=ok, why=why or ("" if ok else "fell" if lean >= 5 else "elsewhere"), lean=round(lean, 1), off_mm=round(off, 1), rest_moved_mm=round(moved, 1), at=tuple(map(float, at)), along=round(1000 * float((at - p["to"]) @ [math.cos(math.radians(p["turn"])), math.sin(math.radians(p["turn"]))]), 1), seconds=round(sum(m[3] for m in moves), 1))


def tried(job):
    """Previews of one push: the thing light and heavy, slippery and not, and a little beside where it was seen. It may slide or turn on the way: where it ends
    does not matter as long as it stands, has touched nothing and leaves the room free that the mug needs. None, or the push with the middle of the places where it ends."""
    p, seen, things = job
    g.use(p["way"])
    k, ends, table = p["thing"], [], Table(seen, things, p["thing"])
    for (kg, mu), (dx, dy) in zip(weights(things[k]), ((.004, .004), (-.004, .004), (.004, -.004), (-.004, -.004))):
        rows = [t[:8] for t in things]
        t = rows[k]
        rows[k] = (t[0], t[1] + dx, t[2] + dy, *t[3:], kg, mu)
        row = shove(p, seen, seen, rows, "strict")
        x, y, _, turn = row["things"][k]
        if not row["ok"] or not table.free((*t[:1], x, y, *t[3:7], turn), p["room"]):
            return None
        ends.append((x, y))
    return dict({n: x for n, x in p.items() if n != "room"}, to=tuple(map(float, np.mean(ends, 0))))


class Table:
    """What stands round thing k: the mug, the tray, the other things and the edge of the table."""

    def __init__(self, seen, things, k):
        a = math.radians(seen[2])
        handle = lambda d, r: ("can", seen[0] / 1000 + d * math.cos(a), seen[1] / 1000 + d * math.sin(a), 0., r, r, 0., 0.)
        self.near = [handle(0., g.CUP.radius), handle(g.CUP.radius + .012, .012), handle(g.CUP.radius + .028, .012), ("box", *g.TRAY, 0., .105, .076, 0., 0.), *(t for i, t in enumerate(things) if i != k)]
        self.rings = [o.edge(t) for t in self.near]
        self.least, self.out = np.minimum(self.gaps(things[k]) - .002, o.GROW_MM / 1000), max(self.over(things[k]), 0)          # it comes no nearer to them than GROW_MM, or than it stands already

    def gaps(self, t):
        ring = o.edge(t)
        return np.array([min(o.gap(n, ring).min(), o.gap(t, e).min()) for n, e in zip(self.near, self.rings)])

    def over(self, t):
        """mm that it stands beyond the table."""
        (x0, y0), (x1, y1) = 1000 * o.edge(t).min(0), 1000 * o.edge(t).max(0)
        return max(TABLE[0] - x0, x1 - TABLE[1], TABLE[2] - y0, y1 - TABLE[3])

    def free(self, t, room=None):
        """Whether it may stand there; `room`: points that the mug's way needs."""
        return self.over(t) <= self.out and (room is None or o.gap(t, room).min() >= o.GROW_MM / 1000) and bool((self.gaps(t) >= self.least).all())


def aims(job):
    """Where thing k has to go so that it stands outside the room that way `w` needs: (that room, [(far, turn)], the nearest first)."""
    move, w, seen, things, k = job
    thing, out = things[k], []
    room, table = swept(o.Clear(w, seen, (), w["jaw"]), *o.whole(move, w, seen), thing[3] + thing[6] + o.GROW_MM / 1000), Table(seen, things, k)
    at, straight = np.array(thing[1:3]), math.atan2(thing[2], thing[1] - g.BASE)
    for far in FAR_MM:
        for turn in TURNS:
            a = straight + math.radians(turn)
            way = [(thing[0], *p, *thing[3:]) for p in at + np.linspace(0, far / 1000, 2 + far // 20)[:, None] * [math.cos(a), math.sin(a)]]
            if table.free(way[-1], room) and all((table.gaps(q) >= table.least).all() for q in way[::-1]):
                out.append((far, math.degrees(a) % 360))
    return room, out


def choose(seen, things, ways, each=map, tries=18, kept=()):
    """(push, None) that clears the way for the mug, or (None, the things that a person has to take away, by their numbers) when no push does it.
    `ways`: (cost, things met, move, way) over all ways to go on with the mug. `kept`: things that must not be pushed.
    Where two things are in the way and one of them cannot be pushed, pushing the other is no use yet: a person is asked for that one alone."""
    ways = sorted((w for w in ways if w[1] and min(w[1]) >= 0), key=lambda w: (len(w[1]), w[0]))
    sets = {}
    for w in ways:                                                # a few ways for each set of things, the cheapest first
        if len(w[1]) <= len(ways[0][1]) + 1:
            sets.setdefault(frozenset(w[1]), []).append(w)

    def push(k, some):
        """The first push of thing k that clears one of these ways and passes its previews."""
        places = list(each(aims, [(move, w, seen, things, k) for _, _, move, w in some]))
        found = sorted((far, turn, i) for i, (_, got) in enumerate(places) for far, turn in got)
        todo, known, nearest = [], set(), {}
        for far, turn, _ in found:
            nearest.setdefault(round(turn), far)
        for far, turn, i in sorted(found, key=lambda f: (f[0] < nearest[round(f[1])] + SPARE_MM, f[0])):
            if (far, round(turn)) not in known:
                known.add((far, round(turn)))
                todo.append([(some[i][3], seen, things, k, side, turn, far, down, skew, i) for skew in SKEWS for down in SLANTS for side in (1, -1)])
        plans, seen_ = [], 0
        for i in range(0, len(todo), PLACES):
            plans += [p for p in each(plan, [j for place in todo[i:i + PLACES] for j in place]) if p]
            while len(plans) >= tries or plans and i + PLACES >= len(todo):
                for p in each(tried, [(dict(p, room=places[p["which"]][0]), seen, things) for p in plans[:tries]]):
                    if p:
                        return p
                plans, seen_ = plans[tries:], seen_ + tries
                if seen_ >= MOST:
                    return None
        return None
    asks = []
    for met, some in list(sets.items())[:SETS]:
        got = {k: None if k in kept else push(k, some[:4]) for k in sorted(met)}
        if all(got.values()):
            return min(got.values(), key=lambda p: p["far"]), None
        asks.append({k for k, p in got.items() if not p})
    return None, min(asks, key=len) if asks else None
