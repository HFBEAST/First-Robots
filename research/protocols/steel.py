"""The owner's big steel mug (95 mm wide, 135 mm high): brought to where the handle can be used, then lifted with one finger through the handle.

Three kinds of move, and the arm looks again after each:
- "push": closed finger tips against the side of the mug, 60 mm above the table, up to 160 mm across. A push beside the middle turns a round mug as it
  slides; one long push brings a handle that points away 57 degrees round (slippery, empty) to 99 (rough, full). Which push leads on is counted back in mug_moves.py.
- "haul": one finger through the handle as for a lift, but the mug stays on its foot and is drawn towards the arm to 335 mm. For far away, where the arm
  cannot carry a mug that may be full.
- "lift": one closed finger through the handle, under its top bar (HOOKS), the other jaw above it: the weight rests on the finger, friction is not needed.
  What the mug weighs is felt (suit.py). Too heavy for the way to the tray it goes back, unless it stood far away: then it is hauled nearer and tried again.
When none of these leads on, a person is asked for the least that helps.

Dropped, with the reason. The jaws round its body: they open hardly wider than the mug. A finger over the rim: not wanted (PD-20261231-41). Both jaws on the
upright bar of the handle: the mug turns in the grip. Turning it with the handle held loosely from above, used until 2 January 2027: 4 of 34
knocked, one of them leaned the mug 58 degrees, and the long push does the same without holding the handle.

What is known and what is new, as far as searches on 1 January 2027 showed (abstracts and search results only). Turning or sliding a thing before
the grasp so that it can be carried with more strength to spare: Chang, Srinivasa and Pollard, ICRA 2010, and Chang's thesis, CMU 2010.
Hooking through a loop such as a handle: Stork et al. 2013 (KTH). Which way a pushed thing turns: Mason 1986; Lee and Cutkosky 1991; Lynch and Mason 1996.
When a push tips instead of sliding: Lynch, ICRA 1999. Not found: bringing the handle of a mug round by pushing its body.

To keep in mind: simulation only; the empty mug is assumed to weigh 300 g; the handle is taken to have 8 mm thick bars; the friction between mug and table is
.2 to .6 by the literature (gentle.on_table), not measured on our table. Against a handle of steel the finger presses with 45 N empty and 82 N at 500 g.

Three checks came before, the conditions fixed before each run, no seed used twice. 1 January 2027, seeds 2027010104 and 2027010105 (20270101-steel.json and
-2.json): 8, then all 9 conditions met, 22 of 120 runs without a person. 2 January, seed 2027010201 (20270102-move.json): all 9 met again, 30 of 120 without a
person where 36 were wanted. The owner then asked why a mug should need many goes: the right distance, the right angle, lift, three or four at most. They were
right, and three limits written here before had been taken for the arm's although they were only where trying had stopped:
- "it can be lifted only with the handle on the left": on the right it had been tried with the wrist turned half round and no farther than 300 mm. With the
  wrist as it is for the left it works, from 300 mm on and for a wider range of directions.
- "out of reach beyond 395 mm", and lifted only up to 340: nothing farther had been tried. Both sides work at 435 mm, neither at 445.
- "no room beside the tray under 22 mm": the smallest gap tried. The finger passes above the tray's wall, which is 14 mm high; 3 mm are enough.
And no push had been longer than 85 mm, which turned the mug by 36 degrees at a time, five goes for half a turn, and
none higher than 42 mm: 60 mm up, with the hand nearly flat, it reaches 430 mm instead of 395 and the mug still leans less than a degree.

Test, written before its run, once: FINAL other layouts, the mug anywhere on the paper where it stands clear of the tray, its handle in any direction, seen 3.3 mm
per axis and 7 degrees wrong, friction .5 to 1.5 times the usual and unknown to the arm, the shoulder up to .1 Nm wrong. Two cases on each: "empty", said to
be empty and is; "nothing", nothing said, 1.2 to 2.95 times the weight of the empty mug, which is up to four fifths full. A person who is asked does it 10 mm and 10
degrees wrong at most, and is asked twice at most. In each case, of the layouts in which the arm moves the mug:
- at most 5 % end badly: the mug does not stand upright at the end, or water went over the rim, or it was set down more than 30 mm off or not in the tray;
- at most 10 % knock harder than 10 N in any of their motions (PD-20261231-36); no finger is ever inside the mug (PD-20261231-41);
- at most 10 % touch down faster than 50 mm/s (PD-20270101-43); no empty mug is put back as too heavy.
Of both cases together, which is the owner's question:
- of the runs that begin within REACH at least 75 % go without a person, to the tray or back for the weight;
- of the runs without a person at least 90 % take at most four goes, the lift and every miss counted in.
Practice before, seed 101, 24 layouts twice: none badly, no finger inside, two knocks (one in a haul, since then only where five of six previews are good), 38 of 44
within reach without a person, 37 of these in at most four goes. Of old layouts eight of ten, where it had been two or three.
Result (20270102-four-goes.json): all of them met. Of 110 runs that began within REACH 95 went without a person, 94 of these in at most four goes, 83 in at most
three. Of all 120: 98 to the tray, 20 back for their weight, 2 badly, 6 knocks. The bad ones, by replay: the mug was seen 10 mm and 10 degrees wrong, hung 9 and 11
degrees askew on the finger and came down on the tray's wall. Not mended: a look at the hanging mug before the way to the tray might tell; since then it does (second_look.py).
Changed afterwards: the hand goes back 45 mm after setting down, not 60, as the forearm met the shoulder once in 144 lifts; all 166 lifts and hauls played again with it, no
other knock but in one of the two bad runs. No formal check since.
Only reported: how many get to the tray or are put back for their weight; how often the arm gave up with the mug standing.
`python -m research.protocols.steel pilot COUNT SEED CASE,CASE` or `... final`
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from itertools import repeat
import json
import math
from pathlib import Path
import random
import sys
import time

import mujoco
import numpy as np

from research.protocols import cup_types as ct
from research.protocols import gentle as g
from research.protocols import mug_moves as mm
from research.protocols import outcome_check as oc
from research.protocols import real_mug_chain as chain
from research.protocols import rim_grasp as rg
from research.protocols import suit as s
from research.protocols.real_mug import spare_core

NEAR, FAR, SIDE, RIGHT = 285, 335, 103, -125     # mm from the arm's axis where a mug is brought to, and the handle to the left or to the right, degrees seen from the arm, counted from straight away
LEFT_FROM, RIGHT_FROM, REACH = 275, 300, 435     # mm: it can be lifted from there on with the handle on that side, and as far as that; tried until it failed
BARS = [((.0825, 0, .073), (.005, .0075, .046)), ((.064, 0, .115), (.0185, .005, .004))]      # the handle: upright and top bar, middle and half sizes, in the mug's frame on the table
SHUT, FIST, ASIDE, OFF = -.15, (.007, .018, -.013), .012, .03   # the closed fingers: jaw angle; half their width and thickness, their middle on the frame's z axis; so far beside the mug they come down, and so far they leave it before they are drawn back: a slanted finger that still touches it takes it along
CLEAR_MM, BESIDE_MM = 1., 7.                     # the hand stays this far from the body of the mug; coming down for a sweep three times as far, and BESIDE_MM from the handle, which may be 7 degrees elsewhere
CARRIES = .76                                    # kg: what the shoulder's motor can take to the tray
FULL, GOES, HOPELESS = 2.95, 5, 12                             # four fifths full, of its weight when empty (300 g, assumed); so often the arm tries before it asks; counted more goes than that, half the ways or more lead nowhere
CASES = dict(empty=("empty", 1.), nothing=("", None))
FINAL, RESULT = (60, 2027010202), Path("research/reports/20270102-four-goes.json")
TRAY_HALF, TRAY_MM = (105, 76), 12              # mm: half the tray; a swept mug stays so far from it
TOO_FAR = 445                                    # mm from the arm's axis: at 440 it still lifts an empty mug, at 455 no way is left


def polar(pose):
    """(distance from the arm's axis mm, its direction in degrees, the handle's direction counted from there, -180 to 180)."""
    x, y = pose[0] - 1000 * g.BASE, pose[1]
    out = math.degrees(math.atan2(y, x))
    return math.hypot(x, y), out, (pose[2] - out + 180) % 360 - 180


def window(r, side, more=0.):
    """Whether the finger gets through the handle from here: the handle to the left or to the right of the mug, the farther away the more it may also
    point at the arm. `more`: degrees and mm beyond that."""
    r, side = np.asarray(r, float), (np.asarray(side, float) + 180) % 360 - 180
    left = (r >= LEFT_FROM - more) & (side >= 84 - more) & (side <= 121 + np.clip((r - 300) * .7, 0, 21) + more)
    right = (r >= RIGHT_FROM - more) & (side <= -104 + more) & (side >= -116 - np.clip((r - 305) * 1.2, 0, 32) - more)
    return (left | right) & (r <= REACH + more)


def liftable(pose):
    r, _, side = polar(pose)
    return bool(window(r, side))


def tip(reach, way, at, back=0.):
    """Joint angles with the closed finger tips at the point `at` (m), `back`: drawn back along the fingers."""
    q, goal = reach.q.copy(), np.array(at)
    for k in range(40):
        got = rg.solve(reach.model, goal, q, dict(reach.settings, max_iterations=50))
        q = np.array(got["qpos_rad"])
        reach.data.qpos[:6] = [*q[:5], SHUT]
        mujoco.mj_forward(reach.model, reach.data)
        turn = reach.data.site_xmat[reach.frame].reshape(3, 3)
        new = np.array(at) - turn @ [back, 0., FIST[2]]
        if np.linalg.norm(new - goal) < 1e-5:
            break
        goal = new
        if k > 2 and not got["converged"]:
            return None
    if not got["converged"] or reach.data.ncon:
        return None
    reach.q = q
    return q[:5].copy()


def clear_of(points, model, data, at, yaw=None, over=0.):
    """mm from the arm to the mug's body, a cylinder that is `over` m higher than the mug, by every point on the arm's surface; with `yaw` also
    to the two bars of the handle."""
    body = handle = math.inf
    for i, p in points.items():
        w = p @ data.xmat[i].reshape(3, 3).T + data.xpos[i]
        out, above = np.hypot(w[:, 0] - at[0], w[:, 1] - at[1]) - g.CUP.radius, w[:, 2] - g.CUP.height - over
        body = min(body, 1000 * float(np.where(above > 0, np.hypot(np.maximum(out, 0), above), out).min()))
        if yaw is not None:
            x, y = w[:, 0] - at[0], w[:, 1] - at[1]
            own = np.c_[x * math.cos(yaw) + y * math.sin(yaw), y * math.cos(yaw) - x * math.sin(yaw), w[:, 2]]
            for middle, half in BARS:
                handle = min(handle, 1000 * float(np.linalg.norm(np.maximum(abs(own - middle) - half, 0), axis=1).min()))
    return body if yaw is None else (body, handle)


def swept(way, seen):
    """The joint angles of a sweep along the side of the mug, or None where the hand does not fit beside it or the arm does not reach."""
    g.use(way)
    task = g.setting(way, seen)
    model = arm(str(task["model"]))
    reach = g.Reach(model, way, task["side_pose_ik"], [*task["initial_qpos_rad"][:5], SHUT], seen[2])
    points, at, yaw = g.points_of(model, whole=True), np.array(seen[:2]) / 1000, math.radians(seen[2])
    a = math.radians(polar(seen)[1])
    u, v = np.array([math.cos(a), math.sin(a)]), way["side"] * np.array([-math.sin(a), math.cos(a)])            # straight away from the arm; to the side of the sweep
    wide = []

    def place(along, off, back=0., free=True):
        for _ in range(3):                                            # the fingers are wider one way than the other, and turn a little with the arm
            thick = wide[0] if wide else .015
            q = tip(reach, way, [*(at + along * u + (g.CUP.radius + thick + off) * v), way["z"] / 1000], back)
            if q is None:
                return None
            turn = reach.data.site_xmat[reach.frame].reshape(3, 3)
            new = abs(v @ turn[:2, 2]) * FIST[1] + abs(v @ turn[:2, 1]) * FIST[0]
            if wide and abs(new - wide[0]) < 5e-4:
                break
            wide[:] = [new]
        if free:
            body, handle = clear_of(points, model, reach.data, at, yaw)
            if body < 3 * CLEAR_MM or handle < BESIDE_MM:
                return None
        return q
    begin, far, press = way["begin"] / 1000, way["far"] / 1000, way["press"] / 1000
    off = [place(begin, ASIDE, s) for s in (0., .035, .07)]
    if any(q is None for q in off):
        return None
    path = [place(begin + far * f, -press * f, 0., False) for f in np.linspace(0, 1, 9)]
    away = [place(begin + far, OFF - press, s, False) for s in (0., .035, .07)] if all(q is not None for q in path) else [None]
    return None if any(q is None for q in path + away) else (off[::-1], path, away)


def touches_at(pose, way):
    """Where the finger tips meet the side of the mug, mm."""
    a = math.radians(polar(pose)[1])
    along, off = way["begin"], way["side"] * 1000 * g.CUPS["steel"].radius
    return pose[0] + along * math.cos(a) - off * math.sin(a), pose[1] + along * math.sin(a) + off * math.cos(a)


def rolled(way, seen, true, physics=None, watch=None, trial=""):
    """Sweep the closed finger tips along the side of the mug towards the arm, low down: pressed from one side it rolls along them, and its handle
    comes round without being touched."""
    from first_robots.held_prediction import perturbed

    found = way.get("route") or swept(way, seen)
    if not found:
        return dict(ok=False, good=False, why="far")
    g.use(way)
    start, path, off = found
    task = g.setting(way, true)
    reach = g.Reach(arm(str(task["model"])), way, task["side_pose_ik"], [*start[0], SHUT], seen[2])
    come, go = ([(name, [*way[name], end], None, g.travel([at, *way[name], end]))] if "come" in way else [] for name, at, end in (("come", g.HOME, start[0]), ("go", off[-1], g.HOME)))
    model, data = g.scene(task, [*(g.HOME if come else start[0]), SHUT], true[2])
    model = perturbed(model, *physics) if physics else model
    moves = [("settle", None, None, 1.), *come, ("down", start[1:], None, 2.), ("meet", path[:1], None, 1.), ("draw", path[1:], None, math.hypot(way["far"], way["press"]) / 1000 / g.DRAW_M_S),
             ("aside", off[:1], None, 1.), ("away", off[1:], None, 2.), *go, ("look", None, None, .5)]
    meter = g.Meter(model, data, "body")
    why = g.run(model, data, moves, [], meter, reach, watch, trial)
    row = g.result(model, data, meter, why, seen[:2])
    by = (row["pose"][2] - true[2] + 180) % 360 - 180
    good = bool(not why and meter.lean() < oc.TILT_DEG and nearer(true, row["pose"]) and beside_tray(row["pose"]) > TRAY_MM)
    return dict(row, by=round(by), good=good, ok=good and not g.fails(meter), why=why or ("" if good else "not turned"), seconds=round(sum(m[3] for m in moves), 1))


def beside_tray(pose):
    """mm between the round body of the mug and the tray."""
    x, y = (max(abs(p - 1000 * c) - h, 0) for p, c, h in zip(pose, chain.TRAY, TRAY_HALF))
    return math.hypot(x, y) - 1000 * g.CUPS["steel"].radius


@lru_cache(1)
def arm(path):
    return mujoco.MjModel.from_xml_path(path)


def nearer(before, after, least=.1):
    """Whether a go was worth it: now it can be lifted, or fewer goes are missing."""
    return liftable(after) or mm.goes(after) < mm.goes(before) - least


HOOKS, FROM_RIGHT = ([dict(kind="hook", cup="steel", pitch=0, roll=roll, z=111, past=past, gap=8, room=14, open=1., up=30, over=40) for roll, past in those] for those in (((6, 4), (3, 4), (6, 0)), ((0, 4), (0, 0), (-6, 0))))


def hooks(pose):
    """The ways through the handle from the side on which it is."""
    return HOOKS if polar(pose)[2] > 0 else FROM_RIGHT


def haul_route(reach, way, seen):
    """Joint angles for hauled: down, draw, off; the places a and b, m. Poses may be None."""
    _, out, _ = polar(seen)
    a, low, gap, over = (seen[0] / 1000, seen[1] / 1000), way["z"] / 1000, way["gap"] / 1000, way["over"] / 1000
    b = g.BASE + FAR / 1000 * math.cos(math.radians(out)), FAR / 1000 * math.sin(math.radians(out))
    beside = lambda at, *heights, backs=g.BACKS: next((p for p in ([reach(at, h, gap, back) for h in heights] for back in backs) if all(q is not None for q in p)), [None])
    start = [*beside(a, low + over, low), reach(a, low, gap), reach(a, low)]
    path, off = [reach(c, low + way["ease"] / 1000) for c in g.line(a, b, 13)[1:]], [reach(b, low, gap), *beside(b, low, low + over, backs=g.BACKS[2:])]
    return (start, path, off), a, b


def hauled(way, seen, true, physics=None, watch=None, trial=""):
    """The finger through the handle as for a lift, but the mug stays on its foot and is drawn straight towards the arm, to where the arm is strong
    enough for a full one."""
    reach, ready = g.setup(way, seen, true, physics)
    (start, path, off), _, b = haul_route(reach, way, seen)
    if any(q is None for q in start + path + off):
        return dict(ok=False, good=False, why="far")
    r = polar(seen)[0]
    model, data, first, back, last = ready(start)
    moves = [*first, ("haul", path, None, max(1.5, (r - FAR) / 1000 / g.DRAW_M_S)), *last(off)]
    meter = g.Meter(model, data, "handle")
    meter.hooked = True
    why = g.run(model, data, moves, back, meter, reach, watch, trial)
    row = g.result(model, data, meter, why, b)
    good = bool(not why and meter.lean() < oc.TILT_DEG and polar(row["pose"])[0] < r - 15)
    return dict(row, good=good, ok=good and not g.fails(meter), why=why or ("" if good else "not closer"), seconds=round(sum(m[3] for m in moves), 1))


def routed(way, pose):
    found = swept(way, pose)
    return found and dict(way, route=found)


def choose_push(pose, each=map):
    """The push after which the fewest goes are missing, of those that the table says lead on, by trying them in the previews, or None.
    Beside the place where the mug was seen it may do less than hoped, as long as the mug stands safe in all of them: the arm looks again."""
    ways = [w for w in each(routed, mm.onward(pose), repeat(pose)) if w]
    rows = each(rolled, ways, repeat(pose), repeat(pose), repeat((1., FULL)), repeat(None), repeat("strict"))
    ends = sorted((mm.goes(r["pose"]), k) for k, r in enumerate(rows) if r["ok"])
    return g.best(rolled, [ways[k] for _, k in ends][:4], pose, each, 1)


def choose(pose, told="", each=map, left=GOES, heavy=False):
    """(move, way, suit) for the mug seen at `pose`; move is "lift", "haul" or "push", or None, and then `way` says why. `left`: so many goes it has
    left before it is better to ask. `heavy`: it was lifted far away and was too heavy there."""
    r, _, side = polar(pose)
    if r > TOO_FAR or left < 1:
        return None, "far" if r > TOO_FAR else "long", None
    if window(r, side, 4):                                            # a little wider than what surely works: the previews decide
        found = None if heavy and r > FAR + 15 else s.choose(pose, told, each, hooks(pose))
        if found:
            return "lift", *found
        way = g.best(hauled, [dict(h, ease=ease) for h in hooks(pose) for ease in (1.5, 2.5)], pose, each, 5) if r > FAR + 15 else None
        if way:
            return "haul", way, None
    way = choose_push(pose, each) if mm.goes(pose) <= HOPELESS else None
    return ("push", way, None) if way else (None, "no way", None)


def ask(pose, why, told="", each=map):
    """The smallest change to ask a person for, after which the arm can go on by itself: only the distance, when that is what is wrong, or the
    handle turned as well, the shorter way round, so that a second request is seldom needed. None: no such place."""
    r, out, side = polar(pose)
    r, out, sides = min(max(r, 310), 330), min(max(out, 16), 30), sorted((SIDE, RIGHT), key=lambda a: abs((a - side + 180) % 360 - 180))
    for turn in (side, *sides) if why == "far" else sides:
        a = math.radians(out)
        place = 1000 * g.BASE + r * math.cos(a), r * math.sin(a), (out + turn) % 360
        if math.dist(place[:2], pose[:2]) >= 10 or turn != side:
            if choose(place, told, each)[0]:
                return place
    return None


def nearer_first(row, r):
    """Whether a mug that was put back as too heavy `r` mm away can be carried from nearer: the tray itself is no nearer than FAR."""
    return row["why"] == "heavy" and r > FAR + 15 and row["kg"] is not None and row["kg"] < CARRIES


def one(job, each=map, run=lambda f, *a: f(*a)):
    """One layout from the first look to the last: swept or turned as often as needed, lifted, weighed, carried. As suit.one. When it finds no way
    it may ask a person, twice at most, who does it 10 mm and 10 degrees wrong at most. `each` and `run` may be a process pool's: same answer, sooner."""
    (seed, true), case = job
    rng, begin, start, goes = random.Random(seed), time.time(), true, []
    rub, some, wrong_nm = rng.uniform(.5, 1.5), rng.uniform(1.2, FULL), rng.uniform(-s.ERROR_NM, s.ERROR_NM)
    told, full = CASES[case]
    full, why, asked, since, heavy = full or some, "", [], 0, False       # since: goes since the start or since a person helped
    while True:
        pose = chain.seen(true, rng)
        move, way, suit = choose(pose, told, each, GOES - since, heavy)
        if not move:
            why = way
            if heavy and goes[-1]["why"] == "heavy":                      # put back for its weight, and no way to bring it nearer
                break
            target = None if len(asked) == 2 else ask(pose, "no way" if asked else why, told, each)
            if not target:
                break
            asked, true, why, since = [*asked, why], chain.followed(true, pose, target, rng), "", 0
            continue
        row = run(s.go, way, suit, pose, true, (rub, full), "", wrong_nm) if move == "lift" else run(hauled if move == "haul" else rolled, way, pose, true, (rub, full))
        since += 1
        goes.append(dict(row, move=move, way={k: v for k, v in way.items() if k != "route"}, suit=suit, seen=pose, stood=true))
        true = row["pose"]
        again = nearer_first(row, polar(pose)[0]) and not heavy
        heavy |= again
        if row["end_tilt"] >= oc.TILT_DEG or move == "lift" and row["why"] not in s.LOOK_AGAIN and not again:
            break
    last = goes[-1] if goes else {}
    room = 1000 * g.CUPS["steel"].height - 6 - depth(s.MUG_KG * full)                     # mm from the water to the rim
    spilled = any(r["rise_mm"] > room for r in goes)
    return dict(case=case, start=start, physics=(rub, full), wrong_nm=wrong_nm, ahead=bool(goes), goes=goes, refused=why, asked=asked, **{k: max((r[k] for r in goes), default=0) for k in ("rise_mm", "touch_mm_s", "peak_n", "tilt")},
                inside=any(r["inside"] for r in goes), spilled=spilled, done=bool(last.get("good") and last["move"] == "lift" and not spilled), put_back=bool(last.get("why") == "heavy" and last["end_tilt"] < oc.TILT_DEG),
                fell=bool(goes) and last["end_tilt"] >= oc.TILT_DEG, seconds=round(time.time() - begin, 1), **{k: last.get(k) for k in ("took_s", "pace", "kg", "strain", "wet")})


def depth(kg):
    cup = g.CUPS["steel"]
    return max(0., (kg - s.MUG_KG) / (math.pi * (cup.radius - cup.wall) ** 2))


def starts(seed, count):
    """Places for the mug as in real_mug_chain.starts, where there is room for the wide mug beside the tray."""
    rng, rows = random.Random(seed), []
    while len(rows) < count:
        pose = rng.uniform(*chain.PAPER[:2]), rng.uniform(*chain.PAPER[2:]), rng.uniform(0, 360)
        if ct.gap_mm(g.CUPS["steel"], *pose) > 2:
            rows.append((rng.random(), pose))
    return rows


def every(layouts, cases):
    """All layouts at once, their previews shared out among the processes, so that none waits for the slowest layout."""
    with ProcessPoolExecutor(18) as pool, ThreadPoolExecutor(24) as threads:
        return list(threads.map(lambda job: one(job, pool.map, lambda f, *a: pool.submit(f, *a).result()), [(j, case) for j in layouts for case in cases]))


def summary(rows):
    out = {}
    for case in CASES:
        x = [r for r in rows if r["case"] == case]
        gone = [r for r in x if r["ahead"]]
        over = lambda k, most: sum(r[k] > most for r in gone)
        badly = lambda r: r["fell"] or r["spilled"] or r["goes"][-1]["why"] not in ("heavy", "missed", "slipped", "far") and r["goes"][-1]["move"] == "lift" and not r["done"]
        if x:
            out[case] = dict(layouts=len(x), went_ahead=len(gone), done=sum(r["done"] for r in gone), put_back=sum(r["put_back"] for r in gone), ended_badly=sum(bool(badly(r)) for r in gone), fell=sum(r["fell"] for r in gone),
                             spilled=sum(r["spilled"] for r in gone), hard=over("peak_n", oc.HARD_N), finger_inside=sum(r["inside"] for r in gone), quick_touch=over("touch_mm_s", g.TOUCH_MM_S), gave_up_standing=sum(not (r["done"] or r["put_back"] or badly(r)) for r in gone),
                             through_alone=sum(r["done"] or r["put_back"] for r in gone if not r["asked"]), asked=dict(Counter(len(r["asked"]) for r in x)), asked_for=dict(Counter(w for r in x for w in r["asked"])), refused=dict(Counter(r["refused"] for r in x if r["refused"])),
                             moves=dict(Counter(d["move"] for r in gone for d in r["goes"])), goes=dict(Counter(len(r["goes"]) for r in gone)))
    return out


def met(s):
    return {case: dict(ended_badly=x["ended_badly"] <= .05 * x["went_ahead"], hard=x["hard"] <= .10 * x["went_ahead"], finger_inside=x["finger_inside"] == 0, quick_touch=x["quick_touch"] <= .10 * x["went_ahead"], **(dict(none_put_back=x["put_back"] == 0) if case == "empty" else {})) for case, x in s.items()}


def by_itself(rows):
    """The owner's question: how many that begin within reach go without a person, and in how many goes."""
    within = [r for r in rows if polar(r["start"])[0] <= REACH]
    alone = [r for r in within if not r["asked"] and (r["done"] or r["put_back"])]
    short = sum(len(r["goes"]) <= 4 for r in alone)
    return dict(within=len(within), alone=len(alone), four_goes=short, goes=dict(sorted(Counter(len(r["goes"]) for r in alone).items())), met=dict(alone=len(alone) >= .75 * len(within), four_goes=short >= .9 * len(alone)))


def report(rows):
    for case, x in summary(rows).items():
        print(case, json.dumps(x, ensure_ascii=False))
    print("asked or refused:", [(r["case"], *(round(v) for v in polar(r["start"])), r["asked"], r["refused"], "done" if r["done"] else "back" if r["put_back"] else "", r["seconds"]) for r in rows if r["asked"] or r["refused"]])
    for r in rows:
        if r["ahead"] and (not (r["done"] or r["put_back"]) or r["peak_n"] > oc.HARD_N or r["inside"] or r["touch_mm_s"] > g.TOUCH_MM_S or r["spilled"]):
            print(r["case"], [round(v) for v in polar(r["start"])], [round(v, 2) for v in r["physics"]], r["refused"], [(d["move"], [round(v) for v in polar(d["stood"])][::2], [round(v) for v in polar(d["seen"])][::2], (d["way"]["pitch"], d["way"]["z"]) if d["move"] != "lift" else (d["way"]["roll"], d["way"]["past"]), d["why"] or "good", d["what"], d["peak_n"], d["touch_mm_s"], d["rise_mm"], d["tilt"], d.get("strain"), "spilled" if d.get("spilled") else "") for d in r["goes"]])


if __name__ == "__main__":
    spare_core()
    begin, final = time.time(), sys.argv[1] == "final"
    (count, seed), cases = (FINAL, list(CASES)) if final else (map(int, sys.argv[2:4]), sys.argv[4].split(","))
    if final and RESULT.exists():
        sys.exit("done already, once is enough")
    rows = every(starts(seed, count), cases)
    if final:
        total = summary(rows)
        RESULT.write_text(json.dumps(dict(seed=seed, met=met(total), by_itself=by_itself(rows), summary=total, rows=rows), ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(met(total)))
    print(by_itself(rows))
    report(rows)
    print("%.0f s, slowest %.0f s" % (time.time() - begin, max(r["seconds"] for r in rows)))
