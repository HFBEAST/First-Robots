"""The owner's big steel mug (95 mm wide, 135 mm high): its handle is brought round on the table, then it is lifted with one finger through the handle.

PD-20270101-44, step 3. The jaws do not open wide enough to take it round its body with something to spare, a finger over the rim is not wanted
(PD-20261231-41), and four fifths full it weighs about as much as the arm can lift at half its reach. What was tried in practice, in this order:
- Both jaws on the upright bar of the handle: the mug hangs beside the grip and turns in it. Full and slippery it would need about .49 Nm of
  friction against turning, more than two jaw tips can give. Dropped.
- One closed finger through the handle, under its top bar (HOOKS): the weight rests on the finger, friction is not needed. This is how it is lifted.
  It works while the handle points to the arm's left, 85 to 121 degrees from straight away, 270 to 340 mm from the arm's axis.
- So the handle must be brought there. Where it can be reached from above it is held loosely between the jaws and the mug is turned on its foot
  (turned). From about 82 degrees to the left round the far side to 110 to the right it cannot be reached: the mug is in between.
- Hooking the handle with a finger and pulling: at the height of the top bar this tips the mug. Dropped.
- A sweep with closed finger tips along the side of the mug, 25 mm above the table (swept, rolled): a push through the middle of a round mug
  only moves it, but the friction beside it turns it, so it rolls along the fingers and the handle comes round without being touched, 30 to 70
  degrees at a time. Towards the arm on its left side; the other ways are for when it is nearer or the handle points to the right.
The arm looks again after each of these, which is why none has to be exact. What it weighs it feels when it lifts it (suit.py); when the motor
of the shoulder would have nothing to spare on the way to the tray, the mug goes back to where it stood and the arm says so. When it finds no way, a person is
asked for the least that helps: nearer, then also the handle turned.

What is known and what is new, as far as a search on 1 January 2027 showed (abstracts and search results only). Turning or sliding a thing before
the grasp so that it can be carried with more strength to spare: Chang, Srinivasa and Pollard, ICRA 2010, and Chang's thesis, CMU 2010.
Hooking through a loop such as a handle: Stork et al. 2013 (KTH). Which way a pushed thing turns, and friction on the table as one limit
surface for force and torque: Mason 1986; Lee and Cutkosky 1991; Lynch and Mason 1996. Turning things by pushing round a curve without knowing the friction:
a study from JAIST (Chong). When a push tips instead of sliding: Lynch, ICRA 1999. Not found: bringing the handle of a mug round by rolling its body along the finger.

Practice: seeds 91 to 94. The last one, 30 new layouts twice: of 60 one ended badly (the jaws met the mug in a turn and it stayed leaning on them),
three knocked harder than 10 N, one touched down at 50.5 mm/s, nothing was spilled; 50 came to the tray and 8 were put back as too heavy, 9 of these
58 without a person: in half of the layouts the mug had to be brought nearer first. A large model read the record of two lifts and two sweeps and minded
nothing about the sweeps, and about the lift how hard the bar is pressed (45 N empty, 82 N at 500 g): that is what keeps the mug level, since its
weight hangs 69 mm beside fingers that are 14 mm wide. To keep in mind: simulation only; the empty mug is assumed to weigh 300 g; the handle is taken to have 8 mm thick bars.

Test, written before its run, once: FINAL new layouts, the mug anywhere on the paper where it stands clear of the tray, its handle in any direction, seen 3.3 mm
per axis and 7 degrees wrong, friction .5 to 1.5 times the usual and unknown to the arm, the shoulder up to .1 Nm wrong. Two cases on each: "empty", said to
be empty and is; "nothing", nothing said, 1.2 to 2.95 times the weight of the empty mug, which is up to four fifths full. A person who is asked does it 10 mm and 10 degrees
wrong at most, and is asked twice at most. In each case, of the layouts in which the arm moves the mug:
- at most 5 % end badly: the mug does not stand upright at the end, or water went over the rim, or it was set down more than 30 mm off or not in the tray;
- at most 10 % knock harder than 10 N in any of their motions (PD-20261231-36); no finger is ever inside the mug (PD-20261231-41);
- at most 10 % touch down faster than 50 mm/s (PD-20270101-43); no empty mug is put back as too heavy.
First check, 1 January 2027 (seed 2027010104, 20270101-steel.json): 8 of the 9 conditions met. Of 120, two ended badly, five knocked, four touched
down fast, 102 came to the tray, 14 were put back. Not met: once a jaw was inside the mug, by .1 mm. Cause, found by replay: the handle was seen 16
degrees wrong, and the jaws took it from above where it points about 80 degrees to the left. All four turns from there knocked or failed; of the 23
with the handle on the arm's side none did. Changed: the jaws turn the mug only from the arm's side, elsewhere it is swept; they stay 10 mm above
the rim; and the fourth way to hook the handle is dropped, which was tried only there, worked once in 6 and threw the mug over once.
Practice after that, seed 95, 30 layouts twice: 47 carried, 13 put back, none badly, no finger inside, two knocks, four of the 30 empty ones touched
down fast. Letting go and leaving more slowly was tried on 102 lifts of the first check and changed nothing.
Second and last check: the same conditions, FINAL other layouts.
Its result, 2 January 2027 (seed 2027010105, 20270101-steel-2.json): all 9 met. Of 120, 95 came to the tray, 22 were put back for their weight, two
were given up standing, one ended leaning on the jaws after a turn. But only 23 went without a person: between 270 and 340 mm the arm manages half of
the layouts alone, elsewhere nearly none. It turns the mug but cannot move it nearer. An empty mug was tipped 36 degrees in a turn and came back.
Then the arm was taught to move the mug (2 January 2027, mug_moves.py): in 97 of these 120 a person had been asked, most often with the mug against the
tray, because every sweep rolls it 25 mm that way, or too near or too far. Now it pushes the mug away from the tray or from itself, pulls it nearer by
the handle, and picks the order by counting back how many goes each place is from a lift. Two things came out on the way. The friction between mug and
table had been the simulator's own default, 1, and up to 1.5, which wedges a pushed mug against the table; it is .2 to .6 now (gentle.on_table gives
the sources). And a table with only the average of what a push does led the arm into a corner, the handle where the fingers must come down; with a
slippery and a rough table and a handle seen wrong in the count it goes round that. Of 39 layouts with the mug within reach that had needed a person
16 went without one; of ten that had not, eight still did; a place that the count puts more than 8 goes away is asked for at once.
Check of this, conditions fixed before its run, once: FINAL other layouts, both cases, the conditions above, and at least 36 of the 120 through without a
person (23 before; about 45 expected).
Result: the nine conditions above met again, this one not: 30 of 120, and 22, not 23, had been the number before counted in the same way. 106 to the tray,
14 put back as too heavy, none ended badly. 44 of the 120 began out of reach, where nobody but a person can help; of the 76 within reach 30 went alone.
Once a half empty mug leaned 58 degrees and came down again: turned by its handle from above with the handle to the right rear, a way that was new. With
the handle there, -126 to -144 degrees, 4 of 6 such turns knocked, practice counted in; straight at the arm, -160 or so, none of 3. So it is no longer done beyond HELD. This
was changed after the check; of its layouts only the five runs with such a turn were played again: no lean, one more of them asks. No second check.
Open: once of 153 lifts the forearm met the shoulder on the way back from the tray, 89 N, with nothing in the hand.
Only reported: how many get to the tray or are put back for their weight, with and without a person; how often the arm gave up with the mug standing.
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

NEAR, FAR, SIDE = 285, 335, 103                  # mm from the arm's axis and degrees of the handle, seen from the arm, counted from straight away: where it can be lifted
OVER = .01                                     # so far above the rim the jaws stay when they hold the handle: seen 16 degrees wrong, they once came over the opening
OUT, HALF, BACK = .069, .005, (.035, .07)       # from the axis of the mug to where the top bar is held; half its width; the hand goes in and out along its own fingers, m
BARS = [((.0825, 0, .073), (.005, .0075, .046)), ((.064, 0, .115), (.0185, .005, .004))]      # the handle: upright and top bar, middle and half sizes, in the mug's frame on the table
SHUT, FIST, ASIDE, OFF = -.15, (.007, .018, -.013), .012, .03   # the closed fingers: jaw angle; half their width and thickness, their middle on the frame's z axis; so far beside the mug they come down, and so far they leave it before they are drawn back: a slanted finger that still touches it takes it along
WRIST, SKEW = 2.7, .55                           # rad: as far as the wrist turns; the jaws may stand that much askew on the bar, which they hold loosely
JAW_NM = .4                                      # held loosely: the slanted hand turns about another axis than the mug
CLEAR_MM, BESIDE_MM = 1., 7.                     # the hand stays this far from the body of the mug; coming down for a sweep three times as far, and BESIDE_MM from the handle, which may be 7 degrees elsewhere
FULL, GOES = 2.95, 8                             # four fifths full, of its weight when empty (300 g, assumed); so often the arm tries
CASES = dict(empty=("empty", 1.), nothing=("", None))
FINAL, RESULT, ALONE = (60, 2027010201), Path("research/reports/20270102-move.json"), 36
HELD = -165                                     # degrees: the handle straight at the arm or up to here past that may be held from above to turn the mug; at -126 to -144 4 of 6 knocked
TRAY_HALF, TRAY_MM = (105, 76), 12              # mm: half the tray; a swept mug stays so far from it
TOO_FAR = 395                                    # mm from the arm's axis: nothing tried in practice reached farther


def polar(pose):
    """(distance from the arm's axis mm, its direction in degrees, the handle's direction counted from there, -180 to 180)."""
    x, y = pose[0] - 1000 * g.BASE, pose[1]
    out = math.degrees(math.atan2(y, x))
    return math.hypot(x, y), out, (pose[2] - out + 180) % 360 - 180


def liftable(pose):
    r, _, side = polar(pose)
    return NEAR - 15 <= r <= FAR + 5 and abs(side - SIDE) <= 18


def clamp(reach, way, centre, yaw, z, gap=0., back=0.):
    """Joint angles with the top bar of the handle between the jaws, one on each side, from above. The mug stands at `centre`, its handle to
    `yaw` (rad); z: height of the finger tips; back: so far the hand is drawn back along the fingers, all in m."""
    q, at, slant = reach.q.copy(), np.array([*centre, z]), math.radians(way["pitch"])
    u = np.array([math.cos(yaw), math.sin(yaw)])
    for k in range(40):
        b = yaw + way["side"] * math.pi / 2 + q[0]                                     # to where the jaws open, seen from the arm
        wish = math.atan2(math.sin(b), math.cos(b) / math.sin(slant))
        if reach.started and abs(wish - reach.q[4]) > math.pi or not reach.started and way["flip"]:
            wish -= math.copysign(2 * math.pi, wish)                                     # the same angle the other way round
        roll = min(max(wish, -WRIST), WRIST)
        got = rg.solve(reach.model, at, q, dict(reach.settings, wrist_roll_rad=roll, max_iterations=50))
        q = np.array(got["qpos_rad"])
        reach.data.qpos[:6] = q
        mujoco.mj_forward(reach.model, reach.data)
        turn = reach.data.site_xmat[reach.frame].reshape(3, 3)
        new = np.array([*(np.asarray(centre) + OUT * u - way["side"] * HALF * np.array([-u[1], u[0]])), z]) - turn @ [back, 0., rg.FIXED + gap]
        if np.linalg.norm(new - at) < 1e-5:
            break
        at = new
        if k > 2 and not got["converged"]:
            return None
    if not got["converged"] or reach.data.ncon or abs(wish - roll) > SKEW or abs(roll - reach.q[4]) > 1. and reach.started:
        return None
    reach.q, reach.started = q, True
    return q[:5].copy()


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
    model, data = g.scene(task, [*start[0], SHUT], true[2])
    model = perturbed(model, *physics) if physics else model
    moves = [("settle", None, None, 1.), ("down", start[1:], None, 2.), ("meet", path[:1], None, 1.), ("draw", path[1:], None, math.hypot(way["far"], way["press"]) / 1000 / g.DRAW_M_S),
             ("aside", off[:1], None, 1.), ("away", off[1:], None, 2.), ("look", None, None, .5)]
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


SWEEPS = [(1, 5, -70, 31, (25, 45, 65)), (1, 5, -40, 31, (25, 45)), (-1, 5, -70, 155, (25, 45, 65)), (-1, 5, -40, 155, (25, 45)),
          (1, -25, 90, 31, (25,)), (1, -25, 60, 31, (25,)), (-1, -25, 90, -124, (25,)), (-1, -25, 60, -124, (25,))]      # side, where it begins and how far it goes (mm, away from the arm), wrist, how far it presses in


def rolls(pose):
    """The sweeps worth trying, of 792 tried at 26 places. Pressed in far on a short way, the finger still touches the mug at the end and takes it
    along when it is drawn back. Away from the arm only with flat fingers and lightly: the slanted finger meets the mug higher and higher up
    as its tip passes it, and then tips it."""
    return [dict(kind="roll", cup="steel", pitch=p, roll=roll, z=25, side=side, begin=b, far=far, press=press) for side, b, far, roll, presses in SWEEPS for press in presses for p in (50, 38) if far < 0 or p < 45]


@lru_cache(1)
def arm(path):
    return mujoco.MjModel.from_xml_path(path)


def route(way, seen, clear=CLEAR_MM):
    """The joint angles of a turn, from shapes alone: to the handle, round with it, and off again. It goes as far as the wrist goes and as the
    hand keeps `clear` mm from the body of the mug. None when that is not worth a go."""
    shapes = g.Shapes(way, seen)
    task = g.setting(way, seen)
    reach = g.Reach(arm(str(task["model"])), way, task["side_pose_ik"], [*task["initial_qpos_rad"][:5], way["open"]], seen[2])
    points, jaw = g.points_of(shapes.model, whole=True), way["open"]
    r, out, side = polar(seen)
    goal, out = min(max(r, NEAR + 10), FAR - 10) / 1000, math.radians(out)
    a, b, low, gap = (seen[0] / 1000, seen[1] / 1000), (g.BASE + goal * math.cos(out), goal * math.sin(out)), way["z"] / 1000, way["gap"] / 1000
    yaw, by, n = math.radians(seen[2]), math.radians(way["by"]), max(6, int(abs(way["by"]) / 8))

    def place(f, h, s=0., jaw=None, back=0.):
        at, turn = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f), yaw + by * f
        q = clamp(reach, way, at, turn, h, s, back)
        if q is not None and jaw is not None:
            shapes.pose(q, jaw)
            if clear_of(points, shapes.model, shapes.data, at, over=OVER) < clear:
                return None
        return q
    reach.started = False
    grip = place(0., low)
    found = None if grip is None else shapes.jaws(grip)
    if found is None:
        return None
    near, held = found
    start = [*(place(0., low, gap, near, s) for s in BACK[::-1]), place(0., low, gap, near), grip]
    if any(q is None for q in start):
        return None
    path, off, share, reach.q[:5] = [], None, 0., grip
    for f in np.linspace(0, 1, n)[1:]:                                # as far as it goes: the arm looks again and goes on
        before = reach.q.copy()
        q = place(f, low - g.PRESS_MM / 1000, 0., near)
        after, end = reach.q.copy(), [] if q is None else [place(f, low, gap, near, s) for s in (0., *BACK)]
        if q is None or any(e is None for e in end):
            reach.q = before
            break
        path, off, share, reach.q = path + [q], end, f, after
    end = a[0] + (b[0] - a[0]) * share, a[1] + (b[1] - a[1]) * share
    if not path or not nearer(seen, (1000 * end[0], 1000 * end[1], seen[2] + way["by"] * share)):
        return None
    return start, path, off, (near, held), end, by * share


def nearer(before, after, least=.1):
    """Whether a go was worth it: now it can be lifted, or fewer goes are missing."""
    return liftable(after) or mm.goes(after) < mm.goes(before) - least


def turned(way, seen, true, physics=None, watch=None, trial=""):
    """Turn the mug on its foot, and bring it to a distance where it can be lifted. way["by"]: degrees to turn, positive to the left."""
    found = way.get("route") or route(way, seen)
    if not found:
        return dict(ok=False, good=False, why="far")
    start, path, off, _, b, by = found
    reach, ready = g.setup(way, seen, true, physics)
    model, data, first, back, last = ready(start)
    moves = [*first, ("draw", path, None, max(1.5, (abs(by) * g.CUP.reach + math.dist(seen[:2], (1000 * b[0], 1000 * b[1])) / 1000) / g.DRAW_M_S)), *last(off)]
    meter = g.Meter(model, data, "handle")
    why = g.run(model, data, moves, back, meter, reach, watch, trial)
    row = g.result(model, data, meter, why, b)
    short = (row["pose"][2] - true[2] - math.degrees(by) + 180) % 360 - 180
    good = bool(not why and meter.lean() < oc.TILT_DEG and nearer(true, row["pose"]))
    return dict(row, by=round(math.degrees(by)), short=round(short), good=good, ok=good and not g.fails(meter), why=why or ("" if good else "not turned"), seconds=round(sum(m[3] for m in moves), 1))


def turns(pose):
    """Ways to turn it, the shorter way round first. Where it stands too far away it is pulled nearer as well: with the jaws farther open, which
    forgives a handle seen wrong, and also without turning."""
    r, _, side = polar(pose)
    by = (SIDE - side + 180) % 360 - 180
    bar = dict(kind="bar", cup="steel", on="top", roll=0, room=16, open=1., up=30, jaw_nm=JAW_NM)
    if r > FAR + 5:
        return [dict(bar, pitch=p, side=side, z=104, gap=gap, by=d, flip=False) for d in (by, 0.) for p in (52, 45, 37) for gap in (18, 24) for side in (1, -1)]
    return [dict(bar, pitch=p, side=side, z=z, gap=12, by=d, flip=flip) for d in sorted((by, by - math.copysign(360, by)), key=abs) for z in (97, 104) for p in (70, 60, 52, 45, 37, 30) for side in (1, -1) for flip in (False, True)]


HOOKS = [dict(kind="hook", cup="steel", pitch=0, roll=roll, z=111, past=past, gap=8, room=14, open=1., up=30, over=40) for roll, past in ((6, 4), (3, 4), (6, 0))]


def routed(way, pose):
    found = (swept if way["kind"] == "roll" else route)(way, pose)
    return found and dict(way, route=found)


def choose_turn(pose, each=map):
    """The turn with the handle between the jaws that gets farthest, of those that fit beside the mug by their shapes and hold in the previews, or
    None. From far away, and with the handle on the right, it may close on nothing in half of them: then the mug stands where it stood, and the
    arm looks again."""
    r, _, side = polar(pose)
    far = r > FAR + 5
    for z in (104,) if far else (97, 104):
        ways = [w for w in each(routed, [w for w in turns(pose) if w["z"] == z], repeat(pose)) if w]
        ways.sort(key=lambda w: (round(2 * mm.goes((1000 * w["route"][4][0], 1000 * w["route"][4][1], pose[2] + math.degrees(w["route"][5])))), abs(w["by"]) > 200, abs(w["pitch"] - 60)))
        way = g.best(turned, ways[:6], pose, each, 3 if far or side < 0 else 5)
        if way:
            return way
    return None


def choose_push(pose, each=map):
    """The push or sweep after which the fewest goes are missing, of those that the table says lead on, by trying them in the previews, or None.
    Beside the place where the mug was seen it may do less than hoped, as long as the mug stands safe in all of them: the arm looks again."""
    ways = [w for w in each(routed, mm.onward(pose), repeat(pose)) if w]
    rows = each(rolled, ways, repeat(pose), repeat(pose), repeat((1., FULL)), repeat(None), repeat("strict"))
    ends = sorted((mm.goes(r["pose"]), k) for k, r in enumerate(rows) if r["ok"])
    return g.best(rolled, [ways[k] for _, k in ends][:4], pose, each, 1)


def choose(pose, told="", each=map, left=GOES):
    """(move, way, suit) for the mug seen at `pose`; move is "lift", "turn", "roll" or "push", or None, and then `way` says why. `left`: so many goes
    it has left; when the table says that these are not enough it is better to ask."""
    r, _, side = polar(pose)
    if NEAR - 27 <= r <= FAR + 17 and abs(side - SIDE) <= 24:           # a little wider than what surely works: the previews decide
        found = s.choose(pose, told, each, HOOKS)
        if found:
            return "lift", *found
    if r > TOO_FAR:
        return None, "far", None
    if mm.goes(pose) > left:
        return None, "long", None
    way = choose_turn(pose, each) if r >= NEAR - 15 and (side >= SIDE or side <= HELD) else None          # held from above only on the arm's side of it, where the hand comes away freely
    if way:
        return "turn", way, None
    way = choose_push(pose, each)
    if way:
        return "push" if way["far"] > 0 else "roll", way, None
    return None, "behind" if -100 < side < 75 else "far" if r > FAR else "near" if r < NEAR - 30 else "no way", None


def ask(pose, why, told="", each=map):
    """The smallest change to ask a person for, after which the arm can go on by itself: only the distance, when that is what is wrong, or the
    handle turned as well, so that a second request is seldom needed. None: no such place."""
    r, out, side = polar(pose)
    r, out = min(max(r, 300), 320), min(max(out, 16), 30)               # 16: room beside the tray for the hand and for the mug to roll
    for turn in (side, SIDE) if why in ("far", "near") else (SIDE,):
        a = math.radians(out)
        place = 1000 * g.BASE + r * math.cos(a), r * math.sin(a), (out + turn) % 360
        if math.dist(place[:2], pose[:2]) >= 10 or turn != side:
            if choose(place, told, each)[0]:
                return place
    return None


def one(job, each=map, run=lambda f, *a: f(*a)):
    """One layout from the first look to the last: swept or turned as often as needed, lifted, weighed, carried. As suit.one. When it finds no way
    it may ask a person, twice at most, who does it 10 mm and 10 degrees wrong at most. `each` and `run` may be a process pool's: same answer, sooner."""
    (seed, true), case = job
    rng, begin, start, goes = random.Random(seed), time.time(), true, []
    rub, some, wrong_nm = rng.uniform(.5, 1.5), rng.uniform(1.2, FULL), rng.uniform(-s.ERROR_NM, s.ERROR_NM)
    told, full = CASES[case]
    full, why, asked, since = full or some, "", [], 0                     # since: goes since the start or since a person helped
    while since < GOES:
        pose = chain.seen(true, rng)
        move, way, suit = choose(pose, told, each, GOES - since)
        if not move:
            why = way
            target = None if len(asked) == 2 else ask(pose, "behind" if asked else why, told, each)
            if not target:
                break
            asked, true, why, since = [*asked, why], chain.followed(true, pose, target, rng), "", 0
            continue
        row = run(s.go, way, suit, pose, true, (rub, full), "", wrong_nm) if move == "lift" else run(turned if move == "turn" else rolled, way, pose, true, (rub, full))
        since += 1
        goes.append(dict(row, move=move, way={k: v for k, v in way.items() if k != "route"}, suit=suit, seen=pose, stood=true))
        true = row["pose"]
        if row["end_tilt"] >= oc.TILT_DEG or move == "lift" and row["why"] not in s.LOOK_AGAIN:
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
        alone = sum(x["through_alone"] for x in total.values())
        RESULT.write_text(json.dumps(dict(seed=seed, met=dict(met(total), alone=alone >= ALONE), alone=alone, summary=total, rows=rows), ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(met(total)), "alone", alone)
    report(rows)
    print("%.0f s, slowest %.0f s" % (time.time() - begin, max(r["seconds"] for r in rows)))
