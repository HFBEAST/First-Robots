"""Take the mug as a person would: never a finger inside it, kept level as if it were full, set down slowly as if the table were glass.

PD-20261231-41. The eleven ways used before (pick_a_way.py) all pinch the rim with one finger inside the mug, let it hang askew and let go
2 mm above the tray. The check looked only at how the mug stood in the end. Here the whole way is looked at (class Water, class Meter):
- inside: any part of the jaws within the mug's mouth, touching or not;
- rise: how far water climbs up the wall, mm. The surface is treated as a pendulum with the first sloshing frequency of a round tank
  (Ibrahim, Liquid Sloshing Dynamics, 2005; a pendulum also plans slosh-free motions in Muchacho et al. 2022, arXiv 2210.12614; that a
  cup spills near this frequency: Mayer and Krechetnikov 2012, Phys. Rev. E 85, 046117), hardly damped, driven by how the mug speeds up; the
  mug's own slant is added;
- touch: speed of the lowest point of the mug when it meets the tray or the table, mm/s; hop: how high the foot leaves the table while the
  mug is drawn along it, mm; peak: force where something touches that should not, N.
The jaws hold the mug from outside, level or slanted down over the handle. Before lifting, the arm gives way sideways, so that the mug does
not jump off the table. It goes down at 10 mm/s until a tenth of the weight is left on the arm, waits, and only then opens slowly. People do
the same: they let go only after the table has taken the load (Johansson and Westling 1984, Exp. Brain Res. 56, 550-564).
A full mug is too heavy for the stretched arm; then it is first drawn closer on its foot, held round the outside or by its handle.
Nothing is relaxed for an empty mug: the camera cannot tell whether there is water in it, so it always counts as full.
Simulation only. Two things differ from the earlier scripts: the mug's outside is a real cylinder, not 24 flat walls, and the simulator's
slow slipping of held things is switched off (CONTACT). With the slipping as before, 16 of 18 practice takes still ended well but only 4 kept
all limits. So the result holds for jaws that do not let things creep. Feeling the load through the motors has not been tried on a real arm.

Test, written before its run, once (seed 2026123118): 120 new layouts, the mug anywhere on the paper, handle any way, every look 3.3 mm per
axis and 7 degrees wrong, friction 0.5 to 1.5 times the usual and water from none to four fifths, drawn per layout and unknown to the arm.
Nobody touches the mug. Of the layouts in which the arm moves it: at most 5 % do not end well (upright in the tray, at most 30 mm off, no
water over the rim) and at most 10 % press harder than 10 N (both PD-20261231-36); no finger inside the mug, ever (PD-20261231-41); at most
10 % touch down faster than 50 mm/s (chosen here, for now: as if dropped from 0.13 mm, 0.7 mJ with a full mug; the smallest impact class
for glass and housings, IK01 of IEC 62262, is 140 mJ). How many can be done is only reported. Practice before it: seeds 61 to 64.
Result (20261231-gentle.json): moved in 100, done 99, 1 pressed hard, 2 touched down fast, but one mug tipped and a finger got into it, so the
condition "never" was missed. It had been seen 10.8 mm off, the jaws closed on nothing and the arm went on. And 17 far mugs were not tried.
Second and last round. Changed: the jaw's own angle tells when nothing is held, then the arm opens, backs off and looks again (at most four
goes); a preview is no stricter than the conditions here (best); the jaws are open wider round the handle. Run once with the same conditions
on 120 other new layouts, seed 2026123119, written before its run; practice: seed 65, 34 of 36 moved, all done.
Result (20261231-gentle-2.json): all conditions met. Moved in 107, done 106, 2 pressed hard, no finger inside, none touched down fast. One mug
was pulled over by its handle, seen 18 degrees off: the jaws were empty but had stopped at their own end, short of where they were told to
close, so it went unnoticed. Mended after the check (play), replayed on that mug and the other seven drawn closer; not checked anew.
`python -m research.protocols.gentle pilot COUNT SEED` or `... final`
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import dropwhile, takewhile
import copy
import json
import math
from pathlib import Path
import random
import sys
import time

import mujoco
import numpy as np

from first_robots import mug, tray
from research.protocols import cup_types as ct
from research.protocols import others
from research.protocols import outcome_check as oc
from research.protocols import real_mug_chain as chain
from research.protocols import rim_grasp as rg
from research.protocols.real_mug import RealMug, spare_core
from research.protocols.turn_advice_check import TRAY

CUPS = dict(small=oc.SMALL, steel=RealMug())    # the owner's two mugs
CUP = CUPS["small"]                            # the one this process works with; a `way` may name the other (use)
OUT = Path("research/reports/20261231-gentle-2.json")
FINAL = 120, 2026123119                       # layouts, seed
BASE = .0388
FREE_MM, FULL = 17., 1.8                       # room above the water, the mug is about four fifths full; its weight then, of an empty one of 300 g
RISE_MM, TOUCH_MM_S, HOP_MM = 8.5, 50., .5     # limits, see the report: half of that room; as if dropped from 0.13 mm; foot above the table while drawn along it
ROOM = dict(small=(FREE_MM, RISE_MM), steel=(26., 13.))      # the steel mug is deeper: when four fifths full there are 26 mm above the water
CONTACT = dict(noslip_iterations=5)              # without it what is held slips slowly out of the jaws however hard they press (MuJoCo manual)
CARRY_M_S, LIFT_M_S, DRAW_M_S, PRESS_MM = .08, .03, .06, .6    # while drawn along the table the mug is held down a little, so that its foot does not hop
DOWN_MM_S, LEFT = 10., .1                      # speed of the last way down; share of the mug's weight still on the arm when it stops there
HOME = np.array([0., -.695, -1.09, .742, 0.])  # the arm upright, its hand above its own foot, 82 mm round: where it starts and ends when other things are on the table
LINK, BACKS = .067, (.08, .06, .045)          # of the steel mug: from its axis to the middle of the top bar of the handle; the hand comes from that far before it, if it can. It goes back .045: beside the tray the forearm met the shoulder with .08 and once with .06
STEADY = "down", "lift", "carry", "lower"
TABLE = "settle", "down", "meet", "close", "yield", "back down", "further down", "look closer"             # the mug still stands where it stood
EMPTY_RAD = .08                                # a jaw that comes this near to where it was told to close holds nothing (it stops .15 to .55 short when it holds the mug)
THIN_RAD = .04                                 # the same for the top bar of the steel mug's handle: 8 mm, the jaw stops about .1 short of its own end
PUT_BACK = "slipped", "heavy", "askew", "left behind"         # the mug has left the table a little, or been drawn a little, and goes back to where it stood
# Lifted a little, the arm stands still and the camera looks. A mug hangs askew sideways, about the finger it hangs on, for two reasons. It is heavy and presses the
# jaw open, whose motor is at its limit: taken again it hangs so again (18 of 21), but the wrist, which has strength to spare, can level it. Or the finger went in
# askew, as the handle was seen 10 degrees or more wrong: then it slips, or is caught when the hand leaves, level or not. The weight tells them apart: what leans more than
# Feel.lean allows, or than LEVEL_DEG when it was not weighed, goes back. What leans the other way slips, and goes back as well. Of 515 lifts of the steel mug 4
# ended badly and 25 were put back; 6 and 48 when all that leaned 8 degrees either way went back; 19 when none did. As the limit for the other way 6, 8 and
# 12 degrees left 4, 4 and 6 to end badly
ASKEW_DEG, LEVEL_DEG, LEVELLED = 8., 12., .6     # LEVELLED: the part of the way to the tray in which the wrist turns
BESIDE_MM = 30.                                  # at most so far the hand goes beside its usual place, so that the mug and not the hand comes to the middle of the tray
FLAT_MM = 4., 8., 12., 16., 20., 24., 28.       # as at the tray: what hangs askew touches down with one edge, and the hand goes on until it stands, as far as its lean says
LOOK_MM, FOLLOWS = 25., .6                      # drawn so far, it looks as well: a mug that came along less than this share of the way is not held, and would be pulled over
# On the way to the mug with open jaws the arm pushes no harder than LIGHT_NM beyond its own weight, and a joint that stays BEHIND has met something
REACHING, LIGHT_NM, BEHIND_DEG, BEHIND_S = ("down", "meet"), .6, 2., .25
OUT_MM = 30.                                     # from a handle the hand goes back so far before it goes up, or a finger takes the handle along
CAUGHT_DEG = 4.                                  # so far pushed away while the jaws close, a finger has caught below the handle and lifts the mug
REACHING_LIGHT = True                            # False: as it was before, to compare (light_hand.py)
SQUEEZE, JAW_RAD_S, LIFT_PER_S = .25, .15, 6.   # rad the jaw is told to close past the mug, its speed near the mug (about 15 mm/s), correction of sag


def use(way):
    """Switch this process to the mug that the way is meant for."""
    global CUP, FREE_MM, RISE_MM
    CUP = CUPS[way.get("cup", "small")]
    FREE_MM, RISE_MM = ROOM[way.get("cup", "small")]


class Water:
    """Surface of the water in the mug, a damped pendulum driven by the mug's motion. Slopes in world axes."""

    def __init__(self, cup=None, damping=.01):
        cup = cup or CUP
        r, h = cup.radius - cup.wall, cup.height - .006 - FREE_MM / 1000
        self.w, self.d, self.r = math.sqrt(9.81 * 1.841 / r * math.tanh(1.841 * h / r)), damping, r
        self.s, self.v, self.before, self.rise = np.zeros(2), np.zeros(2), None, 0.

    def step(self, velocity, axis, dt):
        if self.before is not None:
            a = (velocity - self.before) / dt
            self.v += dt * (self.w ** 2 / 9.81 * (a[:2] - (9.81 + a[2]) * self.s) - 2 * self.d * self.w * self.v)
            self.s += dt * self.v
            self.rise = max(self.rise, 1000 * self.r * float(np.linalg.norm(self.s - axis[:2] / axis[2])))
        self.before = velocity.copy()


def points_of(model, whole=False):
    """Points on the surface of both jaws, or of the whole arm with the camera on its wrist, each in its body's frame."""
    out = {}
    for g in range(model.ngeom):
        b = model.body(model.geom_bodyid[g]).name
        if (b in ("world", "task_cylinder") if whole else b not in mug.JAW) or not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        kind, size = model.geom_type[g], model.geom_size[g]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            m = model.geom_dataid[g]
            p = model.mesh_vert[model.mesh_vertadr[m]:model.mesh_vertadr[m] + model.mesh_vertnum[m]]
        else:
            half = {mujoco.mjtGeom.mjGEOM_SPHERE: [size[0]] * 3, mujoco.mjtGeom.mjGEOM_CAPSULE: [size[0], size[0], size[0] + size[1]]}.get(kind, size)
            p = np.stack(np.meshgrid(*[np.linspace(-h, h, 5) for h in half]), -1).reshape(-1, 3)
        turn = np.zeros(9)
        mujoco.mju_quat2Mat(turn, model.geom_quat[g])
        out.setdefault(model.body(b).id, []).append(p @ turn.reshape(3, 3).T + model.geom_pos[g])
    return {b: np.vstack(p) for b, p in out.items()}


class Meter:
    """Looks at every step of a motion."""

    def __init__(self, model, data, part, cup=None):
        cup = cup or CUP
        self.model, self.data, self.part, self.cup = model, data, part, cup
        self.body, self.points, self.water = model.body("task_cylinder").id, points_of(model), Water(cup)
        self.inside = self.held = self.stands = False
        self.tilt = self.peak = self.touch = self.push = self.hop = self.hung = self.hand = 0.      # hung: its lean as the camera saw it when the arm stood still; hand: how hard the open hand pressed on what it came to hold, N
        self.what = self.where = self.risen = ""
        self.beside, self.levelled = None, 0.                            # where its foot hung, when the hand sets it down by that; degrees the wrist turned to level it
        self.stood, self.came = None, 0.                                # where it stood before it was drawn, and how far it had come along at the look, mm
        self.k, self.low, self.others = 0, None, others.Watch(model, data)
        self.room, self.most = FREE_MM, RISE_MM                      # mm the water has to the rim, and how far it may climb
        self.ring = np.c_[cup.radius * np.cos(np.arange(0, 2 * np.pi, .2)), cup.radius * np.sin(np.arange(0, 2 * np.pi, .2)), np.full(32, -cup.height / 2)]

    def axis(self):
        return self.data.xmat[self.body].reshape(3, 3)[:, 2]

    def foot(self):
        """The middle of its foot over the table, m."""
        return self.data.xpos[self.body][:2] - self.cup.height / 2 * self.axis()[:2]

    def lean(self):
        return math.degrees(math.acos(min(1., float(self.axis()[2]))))

    def __call__(self, name):
        model, data, dt = self.model, self.data, self.model.opt.timestep
        place = data.xpos[self.body] + self.ring @ data.xmat[self.body].reshape(3, 3).T
        low = float(place[:, 2].min())
        got = mug.contacts(model, data, self.part)
        support = got["floor_support_force_n"] + got["tray_support_force_n"]
        if name in REACHING and got["fixed_jaw_force_n"] + got["moving_jaw_force_n"] > 0:
            force, each = 0., np.zeros(6)
            for i, c in enumerate(data.contact):
                if {self.body, int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])} - set(self.points) == {self.body}:
                    mujoco.mj_contactForce(model, data, i, each)
                    force += float(np.linalg.norm(each[:3]))
            self.hand = max(self.hand, force)
        if self.held:                                               # from the moment the jaws close
            rise = self.water.rise
            self.water.step(np.array(data.qvel[6:9]), self.axis(), dt)
            self.risen = name if self.water.rise > rise else self.risen
            if name == "draw":                                          # it slides on its foot: contact comes and goes, what counts is how high it hops
                self.hop = max(self.hop, 1000 * low)
            elif support > 0 and not self.stands and self.low is not None and name not in TABLE:
                speed = 1000 * (self.low - low) / dt
                if speed > self.touch:
                    self.touch, self.where = speed, name
            self.push = max(self.push, support)
            self.tilt = max(self.tilt, self.lean())
        self.low, self.stands, self.k = low, support > 0, self.k + 1
        if self.k % 5 == 0:
            blocked = {frozenset(map(str, r[:2])) for r in got["forbidden_penetrations"]}
            if self.others.geoms:
                self.others(name)
                blocked = {pair for pair in blocked if not self.others.own(pair)}
            if blocked:
                force, each = 0., np.zeros(6)
                for i, c in enumerate(data.contact):
                    if frozenset((model.geom(int(c.geom1)).name or str(int(c.geom1)), model.geom(int(c.geom2)).name or str(int(c.geom2)))) in blocked:
                        mujoco.mj_contactForce(model, data, i, each)
                        force += float(np.linalg.norm(each[:3]))
                if force > self.peak:
                    self.peak, self.what = force, " / ".join(sorted(next(iter(blocked)))) + f" ({name})"
        if self.k % 20 == 0 and not self.inside:
            turn, inner = data.xmat[self.body].reshape(3, 3), self.cup.radius - self.cup.wall
            for b, p in self.points.items():
                q = (p @ data.xmat[b].reshape(3, 3).T + data.xpos[b] - data.xpos[self.body]) @ turn
                if bool(((np.hypot(q[:, 0], q[:, 1]) < inner) & (abs(q[:, 2]) < self.cup.height / 2)).any()):
                    self.inside = True
            for c in data.contact:                                     # the mouth is closed by a lid here: a finger that rests on it would be inside a real mug
                if {self.body, int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])} - set(self.points) == {self.body} and c.dist <= 0:
                    at = (c.pos - data.xpos[self.body]) @ turn
                    self.inside |= bool(math.hypot(at[0], at[1]) < inner and at[2] > self.cup.height / 2 - .002)


class Reach:
    """Joint angles for places of the mug, held in one `way` (rim_grasp.py: kind "body" or "bar")."""

    def __init__(self, model, way, settings, start, yaw=0.):
        self.model, self.way, self.data, self.frame = model, way, mujoco.MjData(model), model.site("gripperframe").id
        self.settings = dict(settings, pitch_down_rad=math.radians(way["pitch"]), wrist_roll_rad=math.radians(way["roll"]))
        self.q, self.yaw, self.first = np.array(start, float), math.radians(yaw), None

    def tip(self, q):
        """Where the finger tips are, m."""
        self.data.qpos[:5] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.frame].copy()

    def touches(self, centre, heading, fixed):
        """Where the fixed jaw meets the mug that stands at `centre`."""
        if self.way["kind"] == "bar":
            self.first = heading if self.first is None else self.first
            a = self.yaw + heading - self.first
            u = np.array([math.cos(a), math.sin(a)])
            return centre + mug.HANDLE_OFFSET * u + self.way.get("past", 0) / 1000 * np.array([math.cos(heading), math.sin(heading)]) + fixed * (abs(u @ fixed) * mug.HANDLE_HALF_SIZE[0] + abs(u[0] * fixed[1] - u[1] * fixed[0]) * mug.HANDLE_HALF_SIZE[1])
        return centre + CUP.radius * fixed + self.way["past"] / 1000 * np.array([math.cos(heading), math.sin(heading)])

    def through(self, centre, heading, past):
        """The middle of the handle's top bar, seen from above, and `past` farther along the fingers. The mug turns with the arm."""
        a = self.yaw + heading - (heading if self.first is None else self.first)
        return np.asarray(centre, float) + LINK * np.array([math.cos(a), math.sin(a)]) + past * np.array([math.cos(heading), math.sin(heading)])

    def hook(self, centre, z, gap, back):
        """One finger through the handle, under its top bar, the other above it. z: height of the bar's under side."""
        q, at = self.q.copy(), np.array([*centre, z])
        for _ in range(25):
            got = rg.solve(self.model, at, q, self.settings)
            q = np.array(got["qpos_rad"])
            self.data.qpos[:6] = q
            mujoco.mj_forward(self.model, self.data)
            turn = self.data.site_xmat[self.frame].reshape(3, 3)
            new = np.array([*self.through(centre, -q[0], self.way["past"] / 1000 - back), z]) - turn @ [0., 0., rg.FIXED + gap]
            if np.linalg.norm(new - at) < 1e-5:
                break
            at = new
        if not got["converged"] or self.data.ncon:                     # out of reach, or folded so far that the arm touches itself
            return None
        self.q, self.first = q, -q[0] if self.first is None and not back else self.first
        return q[:5].copy()

    def __call__(self, centre, z, gap=0., back=0.):
        """`centre` of the mug and height `z` of the finger tips, m. None when the arm cannot get there with this slant."""
        if self.way["kind"] == "hook":
            return self.hook(centre, z, gap, back)
        q, at = self.q.copy(), np.array([*centre, z])
        for _ in range(25):
            got = rg.solve(self.model, at, q, self.settings)
            q = np.array(got["qpos_rad"])
            self.data.qpos[:6] = q
            mujoco.mj_forward(self.model, self.data)
            turn = self.data.site_xmat[self.frame].reshape(3, 3)
            out = -turn[:2, 2] / max(np.linalg.norm(turn[:2, 2]), 1e-9)
            new = np.array([*self.touches(np.asarray(centre, float), -q[0], out), z]) - turn @ [0., 0., rg.FIXED + gap]
            if np.linalg.norm(new - at) < 1e-5:
                break
            at = new
        if not got["converged"]:
            return None
        self.q = q
        return q[:5].copy()


def line(a, b, n, aside=0.):
    """Places between two places of the mug, m, turning about the arm's own axis; `aside`: so far out (or in) in the middle, round something."""
    ra, rb = (math.hypot(p[0] - BASE, p[1]) for p in (a, b))
    ta, tb = (math.atan2(p[1], p[0] - BASE) for p in (a, b))
    return [(BASE + (ra + (rb - ra) * f + aside * math.sin(math.pi * f)) * math.cos(ta + (tb - ta) * f), (ra + (rb - ra) * f + aside * math.sin(math.pi * f)) * math.sin(ta + (tb - ta) * f)) for f in np.linspace(0, 1, n)]


def width(model, pose, way):
    """Jaw angles, rad: the moving jaw a little outside the mug, and as it stands when both hold it."""
    d, frame = mujoco.MjData(model), model.site("gripperframe").id
    tip, thick = model.geom("moving_jaw_box2").id, 2 * CUP.radius if way["kind"] == "body" else 2 * max(mug.HANDLE_HALF_SIZE[:2])

    def apart(q):
        d.qpos[:6] = [*pose, q]
        mujoco.mj_forward(model, d)
        return float((d.site_xmat[frame].reshape(3, 3).T @ (d.geom_xpos[tip] - d.site_xpos[frame]))[2]) - rg.FIXED
    angles = np.linspace(-.15, 1.7, 75)
    wide = np.array([apart(q) for q in angles])
    find = lambda w: float(np.interp(w, wide, angles))
    return min(find(thick + (way["gap"] + way["room"]) / 1000), way["open"]), find(thick)


class Shapes:
    """Distances between the hand and the mug standing where it was seen, from their shapes. No simulation."""

    def __init__(self, way, seen):
        use(way)
        self.way = way
        task = setting(way, seen, tray_there=False)
        self.model, self.data = scene(task, [*task["initial_qpos_rad"][:5], way["open"]], seen[2])
        self.data.qpos[8] = CUP.height / 2
        m = self.model
        body, solid = m.body("task_cylinder").id, lambda g: m.geom_contype[g] or m.geom_conaffinity[g]
        jaw = next(m.body(b).id for b, k in mug.JAW.items() if k.startswith("moving"))
        self.mug = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body and solid(g)]
        self.grip = [g for g in self.mug if m.geom(g).name.startswith("handle_link" if way["kind"] == "hook" or way.get("on") == "top" else "handle_grip" if way["kind"] == "bar" else "body_round")]
        self.jaw = [g for g in range(m.ngeom) if m.geom_bodyid[g] == jaw and solid(g)]
        self.rest = [g for g in range(m.ngeom) if m.geom_bodyid[g] not in (0, body, jaw) and solid(g)]
        self.floor = [m.geom("floor").id]

    def near(self, a, b):
        """Least distance, m (negative: inside each other), and the two places, a's first."""
        best, two = (.2, None), np.zeros(6)
        for i in a:
            for j in b:
                d = mujoco.mj_geomDistance(self.model, self.data, i, j, best[0], two)
                if d < best[0]:
                    best = d, two.copy()
        return best

    def pose(self, q, jaw):
        self.data.qpos[:6] = [*q, jaw]
        mujoco.mj_forward(self.model, self.data)

    def jaws(self, q):
        """(near, held): jaw angles `room` mm before it touches what is to be held, and as it touches it. None when it cannot."""
        held, room = None, self.way["room"] / 1000
        for a in np.arange(self.model.jnt_range[5, 0], self.way["open"] + .001, .01):
            self.pose(q, a)
            d = self.near(self.jaw, self.grip)[0]
            if held is None:
                held = a if d >= 0 else None
            elif d >= room:
                return float(a), float(held)
        return None if held is None else (float(self.way["open"]), float(held))


def smooth(f):
    return f ** 3 * (10 - 15 * f + 6 * f * f)


def play(model, data, moves, meter, arm, watch=None, stop=None, feel=None, eye=None, anew=None):
    """moves: (name, joint poses or None, jaw or None, seconds). `arm`: model and data of the arm without the mug, which tell what the motors
    carry of their own. `feel` (suit.py) may change the pace and the squeeze on the way. `eye`: how wrong the camera sees the lean of the mug, degrees
    to the front and to the left, and where its foot is, m; None: it does not look on the way, as in all previews. `anew`: given where the foot hangs and how
    far the mug leans to the left about the finger, the joint poses of the moves that follow, by name. Returns why it was broken off, or ""."""
    now, dt, more, carried, other = data.ctrl[:6].copy(), model.opt.timestep, np.zeros(5), None, {}

    def load():
        """What hangs on the arm, as the shoulder motor feels it, Nm."""
        arm[1].qpos[:6] = data.qpos[:6]
        mujoco.mj_forward(*arm)
        return float(data.actuator_force[1] - arm[1].qfrc_bias[1])

    hooked, strong, taking = getattr(meter, "hooked", False), model.actuator_forcerange[:5].copy(), any(m[0] == "close" for m in moves)
    been = [now[:5].copy()]                                            # where the arm came by, to go back the same way
    for name, poses, jaw, seconds in moves:
        poses = other.get(name, poses)
        seconds = feel.seconds(name, seconds) if feel else seconds
        rows = np.array([now[:5]] if poses is None else [now[:5], *poses])
        end, steps, aside = now[5] if jaw is None else jaw, max(1, int(seconds / dt)), more[0]
        meter.held |= name in ("meet", "close")
        if name == "draw" and meter.stood is None:
            meter.stood = data.xpos[meter.body][:2].copy()
        if name == "lower":
            carried = load()
        light, closing = (REACHING_LIGHT and taking and not hooked and name in names for names in (REACHING, ("close",)))
        behind = 0
        for k in range(steps):
            f = (k + 1) / steps
            s = (f if name == "slowly down" else smooth(f)) * (len(rows) - 1)
            i = min(int(s), len(rows) - 2) if len(rows) > 1 else 0
            want = rows[0] if len(rows) == 1 else rows[i] + (s - i) * (rows[i + 1] - rows[i])
            if name == "yield" or hooked and name in ("slowly down", "rest", "loosen"):     # the foot sticks to the table: the arm gives way sideways, else the mug jumps when lifted, or is caught by the hand when it stands up straight
                more[0] += LIFT_PER_S * dt * (data.qpos[0] - want[0] - more[0])
            elif name == "carry":
                more[0] = (1 - smooth(f)) * aside
            if name in STEADY:                                            # the joints tell how far the arm hangs down under the load
                more[1:] = np.clip(more[1:] + LIFT_PER_S * dt * (want - data.qpos[:5])[1:], -.12, .12)
            data.ctrl[:5] = np.clip(want + more, model.actuator_ctrlrange[:5, 0], model.actuator_ctrlrange[:5, 1])
            data.ctrl[5] = now[5] + (f if name in ("close", "loosen") else smooth(f)) * (end - now[5])
            if light:
                model.actuator_forcerange[:5] = np.clip((data.qfrc_bias + model.dof_damping * data.qvel)[:5, None] + [-LIGHT_NM, LIGHT_NM], -strong[:, 1:], strong[:, 1:])
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            meter(name)
            if feel:
                feel(name, load, model)
            if watch and k % 5 == 0:
                watch(model, data, name)
            if meter.lean() > 60:
                return "tipped:" + name
            if stop and stop(meter):
                return "stop:" + name
            if REACHING_LIGHT and name in ("back down", "further down") and k % 5 == 0 and slid_out(model, data, meter):
                data.ctrl[:5] = data.qpos[:5]
                return "gone"
            if name == "slowly down" and load() / carried < LEFT:        # the table carries the mug: only now may the jaws open
                break
            behind = behind + 1 if (light or closing) and np.degrees(abs(want - data.qpos[:5]).max()) > (BEHIND_DEG if light else CAUGHT_DEG) else 0
            if behind * dt >= BEHIND_S:                                 # the hand sits on the mug, or on something else: not one step further, and back the way it came
                data.ctrl[:5], meter.passed = data.qpos[:5], [*been, *rows[1:i + 1]][::-1]
                break
        now = np.r_[want, data.ctrl[5]]
        been.extend(rows[1:])
        if light:
            model.actuator_forcerange[:5] = strong
            if behind * dt >= BEHIND_S:
                return "blocked"
        if name == "close" and (behind * dt >= BEHIND_S or empty(model, data, meter)):
            return "missed"
        if feel and name == "weigh":
            if not feel.held():                                          # it cannot weigh this: caught by something else than the jaws' faces
                return "slipped"
            if feel.too_heavy():
                return "heavy"
        if eye and name == "look closer":
            meter.came = 1000 * math.dist(data.xpos[meter.body][:2], meter.stood) + 1000 * eye[2]
            if meter.came < FOLLOWS * LOOK_MM:
                return "left behind"
        if eye and name == "weigh":
            front, left = (math.degrees(math.atan2(a, meter.axis()[2])) + off for a, off in zip(meter.axis()[:2], eye))
            meter.hung, h = math.hypot(front, left), -data.qpos[0]
            side = left * math.cos(h) - front * math.sin(h) if hooked else 0.                 # about the finger it hangs on: the wrist can make that good
            if math.sqrt(max(0., meter.hung ** 2 - side ** 2)) > ASKEW_DEG or abs(side) > (feel.lean() if feel else LEVEL_DEG):
                return "askew"
            hangs = meter.foot() + np.array(eye[2:])
            other = anew(hangs, side) if anew else {}
            if other:
                meter.beside, meter.levelled = [round(1000 * float(v), 1) for v in hangs], side
    return ""


def setting(way, true, tray_there=True):
    s = ct.session_for(CUP, true[2], {"body": way})
    task = dict(s.task)
    if tray_there:
        task["tray_xy_m"], task["others"] = TRAY, way.get("others", ())
    task["cylinder"] = dict(task["cylinder"], initial_center_world_m=[true[0] / 1000, true[1] / 1000, task["cylinder"]["initial_center_world_m"][2]])
    return task


SLIDE = .4                                       # friction of the steel mug on the table; with the usual half to one and a half times this, .2 to .6


def on_table(model):
    """The friction between table and mug by itself. It was 1, the simulator's own default, and up to 1.5 in the checks: then a finger that pushes the
    mug wedges it against the table, as two frictions whose product is above 1 do. Yu et al. (2016) measured .24 to .28 for stainless steel on
    plywood and .12 to .16 on plastics; handbooks give up to .5 for metal on wood. The
    fingers' friction is left as it was, and so is the small mug, which is not pushed."""
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if name == "floor":
            model.geom_priority[i], model.geom_friction[i, 0] = 1, SLIDE
        elif model.geom_priority[i] == 1:                     # the hand: its own friction goes before the table's
            model.geom_priority[i] = 2


def scene(task, start, yaw):
    """The mug, touched from outside only, is one round body. As 24 flat walls it jerked whenever a finger slipped over an edge between two."""
    spec = mujoco.MjSpec.from_file(str(task["model"]))
    mug.scene(task["model"], dict(task, initial_qpos_rad=start), yaw, scene_spec=spec)
    obj = spec.body("task_cylinder")
    for g in obj.geoms:
        if g.name.startswith("body_wall"):
            g.contype = g.conaffinity = 0
    g = obj.add_geom()
    g.name, g.type, g.size, g.mass = "body_round", mujoco.mjtGeom.mjGEOM_CYLINDER, [CUP.radius, CUP.height / 2 - .002, 0], 0
    g.pos = [0, 0, .002]                                                    # it stands on its foot, body_base
    g.friction, g.condim, g.rgba = [1, .005, .0001], 6, [1, 1, 1, 0]
    others.add(spec, task.get("others", ()))
    model = spec.compile()
    if CUP is CUPS["steel"]:
        on_table(model)
    for name, value in CONTACT.items():
        setattr(model.opt, name, value)
    data = mujoco.MjData(model)
    data.qpos[:6] = data.ctrl[:] = start
    mujoco.mj_forward(model, data)
    return model, data


def jaws(model, down, way, seen):
    """Jaw angles, rad: beside the mug before they close, and when both hold it. `down`: the joint angles on the way to it."""
    return width(model, down[1], way) if CUP is CUPS["small"] else Shapes(way, seen).jaws(down[-1]) or (way["open"], way["open"])


def setup(way, seen, true, physics, tray_there=True):
    from first_robots.held_prediction import perturbed

    use(way)
    task = setting(way, true)
    model = mujoco.MjModel.from_xml_path(str(task["model"]))
    reach = Reach(model, way, task["side_pose_ik"], [*task["initial_qpos_rad"][:5], way["open"]], seen[2])

    def ready(down):
        """The scene with the arm above the mug, and the first moves: go down, bring the fixed jaw to the mug, close, give way."""
        near, held = jaws(model, down, way, seen)
        shut = (near - held + SQUEEZE) / JAW_RAD_S
        m, data = scene(task, [*(HOME if "come" in way else down[0]), near], true[2])
        m = perturbed(m, *physics) if physics else m
        if way.get("jaw_nm"):                                            # the jaw's motor can be told its greatest torque (a register of the STS3215)
            m.actuator_forcerange[5] = -way["jaw_nm"], way["jaw_nm"]
        come, go = ([(name, [*way[name], end], None, travel([HOME if name == "come" else down[0], *way[name], end]))] if "come" in way else [] for name, end in (("come", down[0]), ("go", HOME)))
        first = [("settle", None, None, 1.), *come, ("down", down[1:-1], None, 1. + len(down) / 3), ("meet", down[-1:], None, 1.), ("close", None, held - SQUEEZE, shut), ("yield", None, None, .6)]
        back = [("loosen", None, near, shut), ("away", down[-2::-1], None, 1. + len(down) / 3), *([("go", [*way["come"][::-1], HOME], None, come[0][3])] if come else []), ("look", None, None, .5)]      # nothing held: open and leave the way it came
        return m, data, first, back, lambda off: [("rest", None, None, .4), ("loosen", None, near, shut), ("aside", off[:1], None, 1.), ("away", off[1:], None, 2.), *([(*go[0][:3], travel([off[-1], *way["go"], HOME]))] if go else []), ("look", None, None, .5)]
    return reach, ready


def travel(poses):
    """Seconds for a way through these joint angles with nothing in the hand."""
    return 1. + sum(float(np.abs(np.subtract(a, b)).max()) for a, b in zip(poses, poses[1:])) / .8


def never(m):
    return m.inside or m.water.rise > m.room or m.others.force > 0


def fails(m):
    return m.others.force > 0 or m.inside or m.peak > oc.HARD_N or m.water.rise > m.most or m.touch > TOUCH_MM_S or m.hop > HOP_MM


def empty(model, data, meter):
    """The jaw's own angle tells: there is nothing between the jaws."""
    return data.qpos[5] - max(data.ctrl[5], model.jnt_range[5, 0]) < (EMPTY_RAD if meter.cup is CUPS["small"] else THIN_RAD)


def slid_out(model, data, meter):
    """Held round its outside the mug slid out below. Not so with a handle: the jaws are nearly shut on it, and a hand that goes up first would lift the mug by it."""
    return meter.part == "body" and not meter.hooked and empty(model, data, meter)


def run(model, data, moves, back, meter, reach, watch, trial, feel=None, eye=None, flat=(), anew=None):
    """`flat`: joint angles that lead the hand on below where it took the mug, until one that hung askew stands flat. `anew`: as in play. `trial`: a
    preview, ends as soon as it breaks a limit ("strict") or does what must never happen ("never")."""
    arm, stop = (reach.model, reach.data), {"strict": fails, "never": never}.get(trial)
    why = play(model, data, moves, meter, arm, watch, stop, feel, eye, anew)
    above = [("away", back[1][1][-1:], None, 1.5), back[0], *back[2:]] if back else []      # the mug slid out below and the jaws shut above its mouth: farther down they would be in it
    if why == "slipped" and slid_out(model, data, meter):
        back = above
    elif why in PUT_BACK:                                           # first back, the way it was lifted or drawn
        meet, lift = (next(m[1] for m in moves if m[0] in names) for names in (("meet",), ("lift", "draw")))
        flat = flat[:math.ceil(2000 * meter.cup.radius * math.sin(math.radians(min(meter.hung, 20))) / FLAT_MM[0])] if why == "askew" else []
        on = [("further down", flat, None, FLAT_MM[len(flat) - 1] / DOWN_MM_S)] if flat else []
        back = [("back down", [*lift[-2::-1], meet[-1]], None, 2.), *on, *back]
    elif why == "blocked":                                          # nothing to open, straight back
        height = lambda q: reach.tip(q)[2]
        up = list(dropwhile(lambda q: height(q) <= height(data.qpos[:5]), meter.passed))
        back = [("away", up, None, 1. + travel([data.ctrl[:5], *up])), back[-1]]
    if why in ("missed", "blocked", *PUT_BACK):
        then = play(model, data, back, meter, arm, watch, stop)
        why = (play(model, data, above, meter, arm, watch, stop) if then == "gone" else then) or why
    return why


def route(reach, way, seen, hangs=None):
    """Joint angles for taking the mug seen at `seen` to the tray: down, lift, over, lower, slow, off; the places a and b, m; the height of the hold. Poses may be None.
    A way round other things (others.py) may lift higher, go round in the middle and set the mug down a little beside the middle of the tray. `hangs`: where
    the foot of the lifted mug was seen, m: the hand goes so much beside its place at the tray as the mug hangs beside its own."""
    a, low, up, gap = (seen[0] / 1000, seen[1] / 1000), way["z"] / 1000, way["up"] / 1000, way["gap"] / 1000
    over = way.get("over", way["up"] + 20) / 1000                    # from there it comes down to the mug and there it leaves: higher beside a tall one
    b = tuple(rg.landing(a, TRAY, seen[2])) if CUP is CUPS["small"] else TRAY           # the steel mug's handle ends above the wall of the tray
    b = b[0] + way.get("spot", 0) / 1000, b[1]
    if hangs is not None:
        (x, y), turn = np.subtract(hangs, a), math.atan2(b[1], b[0] - BASE) - math.atan2(a[1], a[0] - BASE)             # it turns with the arm
        part = min(1., BESIDE_MM / 1000 / max(math.hypot(x, y), 1e-9))
        b = b[0] - part * (x * math.cos(turn) - y * math.sin(turn)), b[1] - part * (x * math.sin(turn) + y * math.cos(turn))
    deep = .006 if CUP is CUPS["small"] else .018                    # held by its handle it leans: one edge comes down first, and the arm goes on until it stands flat
    hook = way["kind"] == "hook"                                     # beside the mug first, then straight into the handle
    beside = lambda at, *heights, backs=BACKS: next((p for p in ([reach(at, h, gap, back) for h in heights] for back in backs) if all(q is not None for q in p)), [None])
    into = beside(a, low + over, low) if hook else [reach(a, low + over, gap)]
    poses = [[*into, reach(a, low, gap), reach(a, low)], [reach(a, low + h) for h in np.linspace(0, up, 5)[1:]], [reach(c, low + up) for c in line(a, b, 13, way.get("round", 0) / 1000)[1:]],
             [reach(b, h) for h in np.linspace(low + up, low + tray.BED + .006, 4)[1:]], [reach(b, h) for h in np.linspace(low + tray.BED + .006, low + tray.BED - deep, 5)[1:]],
             [reach(b, low + tray.BED, gap), *beside(b, low + tray.BED, low + tray.BED + over, backs=BACKS[2:])] if hook else [reach(b, h, gap) for h in np.linspace(low + tray.BED, low + tray.BED + over, 4)]]               # last: first aside, off the fixed jaw, then up
    return poses, a, b, low, deep


def levelled(reach, hangs, side):
    """The wrist turned by as much as the mug leans sideways, and where its foot is then: the finger stays where it is in the handle."""
    turned = copy.copy(reach)
    turned.q, turned.settings = reach.q.copy(), dict(reach.settings, wrist_roll_rad=reach.settings["wrist_roll_rad"] - math.radians(side))
    h, yaw, angle = -reach.q[0], reach.yaw - reach.q[0] - reach.first, math.radians(side)
    about, held = -np.array([math.cos(h), math.sin(h), 0.]), np.array([LINK * math.cos(yaw), LINK * math.sin(yaw), reach.way["z"] / 1000])
    swing = held * (math.cos(angle) - 1) + np.cross(about, held) * math.sin(angle) + about * (about @ held) * (1 - math.cos(angle))
    return turned, np.add(hangs, swing[:2])


def beside_plan(reach, way, seen, hangs, side=0., planned=()):
    """The rest of the way, by name, for a mug whose foot hangs at `hangs` and that leans `side` degrees to the left about the finger; nothing when the
    arm cannot get there or would meet one of the things it saw (way["known"]): then it goes as `planned`. The wrist levels the mug on the first
    part of the way. The hand leaves as planned in any case: then the mug stands where it was meant to."""
    if side:
        reach, hangs = levelled(reach, hangs, side)
    (_, _, over, lower, slow, _), a, b, *_ = route(reach, way, seen, hangs)
    held = [*over, *lower, *slow]
    if any(q is None for q in held):
        return {}
    if side:
        over = [q0 + min(1., (i + 1) / (LEVELLED * len(over))) * (q - q0) for i, (q0, q) in enumerate(zip(planned, over))]
        held = [*over, *lower, *slow]
    if way.get("known"):
        up, off, yaw, first = way["up"] / 1000, np.subtract(hangs, a), math.radians(seen[2]), math.atan2(a[1], a[0] - BASE)
        places, high = [*line(a, b, 13, way.get("round", 0) / 1000)[1:], *[b] * (len(lower) + len(slow))], [up] * len(over) + list(np.linspace(up, .01, 4)[1:]) + [.004] * len(slow)
        mugs = []
        for (x, y), h in zip(places, high):
            turn = math.atan2(y, x - BASE) - first
            mugs.append((x + off[0] * math.cos(turn) - off[1] * math.sin(turn), y + off[0] * math.sin(turn) + off[1] * math.cos(turn), h, yaw + turn))
        clear = others.Clear(way, seen, way["known"])
        clear.jaw = way["jaw"]
        if clear.along(held, mugs):
            return {}
    return {"carry": over, "lower": lower, "slowly down": slow}


def take(way, seen, true, physics=None, watch=None, trial="", feel=None, eye=None):
    """Carry the mug that stands at `true` (mm, degrees), seen at `seen`, into the tray."""
    reach, ready = setup(way, seen, true, physics)
    poses, a, b, low, deep = route(reach, way, seen)
    if any(q is None for part in poses for q in part):
        return dict(ok=False, good=False, why="far")
    up, hook = way["up"] / 1000, way["kind"] == "hook"
    down, lift, over, lower, slow, off = poses
    model, data, first, back, last = ready(down)
    moves = [*first, ("lift", lift, None, max(2., up / LIFT_M_S)), ("carry", over, None, max(2.5, (length(a, b) + 2 * abs(way.get("round", 0)) / 1000) / CARRY_M_S)), ("lower", lower, None, max(1.5, up / LIFT_M_S)), ("slowly down", slow, None, (6 + 1000 * deep) / DOWN_MM_S), *last(off)]
    part = "body" if way["kind"] == "body" else "handle"
    meter = Meter(model, data, part)
    meter.hooked = hook
    if feel:
        moves = feel.start(moves, meter, reach.model, a, b, up, physics)
    flat = [reach(a, low - h / 1000) for h in FLAT_MM] if eye and hook else []
    why = run(model, data, moves, back, meter, reach, watch, trial, feel, eye, list(takewhile(lambda q: q is not None, flat)), lambda hangs, side: beside_plan(reach, way, seen, hangs, side, over))
    row = result(model, data, meter, why, b)
    got = mug.contacts(model, data, part)
    stands = bool(got["tray_support_force_n"] > 0 and got["fixed_jaw_force_n"] == got["moving_jaw_force_n"] == 0 and np.all(tray.margin_xy(model, data) >= 0))
    good = bool(not why and stands and meter.lean() < oc.TILT_DEG and row["off_mm"] <= oc.OFF_MM)
    return dict(row, good=good, ok=good and not fails(meter), why=why or ("" if good else "not standing in the tray"), seconds=round(sum(m[3] for m in moves), 1), **(feel.said() if feel else {}))


def drag_route(reach, way, seen, turn=0):
    """Joint angles for drag: down, draw, off; the places a and b, m. Poses may be None."""
    from research.protocols import pull_closer as pc

    goal = pc.target(seen, turn)
    a, b, low, up, gap = (seen[0] / 1000, seen[1] / 1000), (goal[0] / 1000, goal[1] / 1000), way["z"] / 1000, way["up"] / 1000, way["gap"] / 1000
    poses = [[reach(a, low + up + .02, gap), reach(a, low, gap), reach(a, low)], [reach(c, low - PRESS_MM / 1000) for c in line(a, b, 25)[1:]], [reach(b, h, gap) for h in np.linspace(low, low + up + .02, 4)]]
    if way["kind"] == "bar" and poses[2][0] is not None:
        out = [(BASE + (b[0] - BASE) * f, b[1] * f) for f in 1 - np.linspace(0, OUT_MM, 4)[1:] / 1000 / math.hypot(b[0] - BASE, b[1])]
        reach.q[:5] = poses[2][0]
        off = [reach(c, low, gap) for c in out] + [reach(out[-1], h, gap) for h in np.linspace(low, low + up + .02, 4)[1:]]
        poses[2] = poses[2] if any(q is None for q in off) else [poses[2][0], *off]
    return poses, a, b


def drag(way, seen, true, physics=None, watch=None, trial="", turn=0, eye=None):
    """Pull the mug closer by its handle, its foot on the table all the way. The hand is on the handle, so nothing but the handle is touched.
    With an `eye` it stops after the first LOOK_MM and looks whether the mug came along."""
    from research.protocols import pull_closer as pc

    reach, ready = setup(way, seen, true, physics)
    poses, a, b = drag_route(reach, way, seen, turn)
    if any(q is None for part in poses for q in part):
        return dict(ok=False, good=False, why="far")
    model, data, first, back, last = ready(poses[0])
    far = length(a, b)
    k = min(len(poses[1]) - 1, max(1, round(len(poses[1]) * LOOK_MM / 1000 / far))) if eye else 0
    parts = [("draw", poses[1][:k], None, max(.5, k / len(poses[1]) * far / DRAW_M_S)), ("look closer", None, None, .4)] if k else []
    moves = [*first, *parts, ("draw", poses[1][k:], None, (1 - k / len(poses[1])) * far / DRAW_M_S), *last(poses[2])]
    meter = Meter(model, data, "body" if way["kind"] == "body" else "handle")
    why = run(model, data, moves, back, meter, reach, watch, trial, eye=eye)
    row = result(model, data, meter, why, b)
    good = bool(not why and meter.lean() < oc.TILT_DEG and pc.away(row["pose"]) < pc.REACHED)
    return dict(row, good=good, ok=good and not fails(meter), why=why or ("" if good else "not closer"), seconds=round(sum(m[3] for m in moves), 1))


def length(a, b):
    ra, rb = (math.hypot(p[0] - BASE, p[1]) for p in (a, b))
    return abs(math.atan2(b[1], b[0] - BASE) - math.atan2(a[1], a[0] - BASE)) * max(ra, rb) + abs(ra - rb)


def result(model, data, m, why, aim):
    turn = data.xmat[m.body].reshape(3, 3)
    return dict(inside=m.inside, rise_mm=round(m.water.rise, 1), risen=m.risen, tilt=round(m.tilt, 1), touch_mm_s=round(m.touch, 1), touched=m.where, hop_mm=round(m.hop, 2), hung=round(m.hung, 1), beside=m.beside, levelled=round(m.levelled, 1), came=round(m.came, 1), push_n=round(m.push, 1), peak_n=round(m.peak, 1), what=m.what, hand_n=round(m.hand, 1),
                off_mm=round(1000 * math.dist(data.xpos[m.body][:2], aim), 1), end_tilt=round(m.lean(), 1),
                **(m.others.result() if m.others.geoms else {}), pose=(1000 * float(data.xpos[m.body][0]), 1000 * float(data.xpos[m.body][1]), math.degrees(math.atan2(turn[1, 0], turn[0, 0])) % 360))


def body(pitch, roll, z, past):
    return dict(kind="body", pitch=pitch, roll=roll, z=z, past=past, gap=20, room=6, open=1.7, up=30)


# From outside, both jaws beside the mug. The lower the hold the sooner it is tried: people drink from the rim. The slanted ones go over the handle.
WAYS = [body(*w) for w in ((0, -90, 55, 6), (28, -90, 65, 4), (22, -90, 70, 4), (22, 90, 70, 4), (20, -90, 78, 8), (20, 90, 78, 4), (10, -90, 78, 8))]
# Out of reach for lifting: a full mug is too heavy for a stretched arm (the motors give 2.94 Nm). Then it is drawn closer on its foot.
DRAGS = [WAYS[0]] + [dict(kind="bar", pitch=p, roll=q, z=z, gap=14, room=20, open=1., up=40) for p, q, z in ((30, -90, 40), (45, -90, 40), (30, -90, 30), (45, 90, 30))]
PHYSICS = [(f, m) for f in (.5, 1.5) for m in (1., FULL)]        # half and 1.5 times the friction; empty and full of water


def beside(move, way, pose, k):
    """A preview with the mug a little beside where it was seen. 2: within all limits. 1: nothing that must not happen, but a knock, a quick
    touch-down or more waves than wished, or the jaws closed on nothing and left the mug standing. 0: anything worse."""
    from research.protocols import pick_a_way as pw

    row = move(way, pose, tuple(a + b for a, b in zip(pose, pw.COPIES[k])), PHYSICS[k % 4], trial="never")
    safe = row["why"] != "far" and (row["good"] or row["why"] in ("missed", "not closer", "not turned")) and not row["inside"] and row["rise_mm"] <= FREE_MM and row["end_tilt"] < oc.TILT_DEG
    return 2 if row["ok"] else int(safe)


def best(move, ways, pose, each, enough):
    """The first way that keeps all limits where the mug was seen and in all six places beside it. Else the one that keeps them in most, at
    least `enough` of the six, and does nothing worse than a knock in the others: refusing is no stricter than judging."""
    from itertools import repeat

    second = enough - 1, None
    for way, row in zip(ways, list(each(move, ways, repeat(pose), repeat(pose), repeat((1., FULL)), repeat(None), repeat("strict")))):
        marks = list(each(beside, repeat(move), repeat(way), repeat(pose), range(6))) if row["ok"] else [0]
        if min(marks) == 2:
            return way
        if min(marks) == 1 and marks.count(2) > second[0]:
            second = marks.count(2), way
    return second[1]


def choose(pose, each=map):
    """How to take the mug seen at `pose` (arm frame, mm and degrees), or None."""
    return best(take, WAYS, pose, each, 5)


def choose_drag(pose, each=map):
    """How to bring it closer when it cannot be taken where it stands: held round the outside, else by the handle. More misses are allowed than
    for taking: the mug stays on the table, and the arm looks again before it goes on."""
    return best(drag, DRAGS, pose, each, 4)


def both(job):
    """One layout from first look to last. Every look is a little wrong, nobody knows how slippery the mug is or how full. Up to four goes: after
    each one that did not end in the tray with the mug still standing the arm looks again."""
    seed, true = job
    rng, begin, start, steps = random.Random(seed), time.time(), true, []
    physics = rng.uniform(.5, 1.5), rng.uniform(1, FULL)
    while len(steps) < 4:
        pose = chain.seen(true, rng)
        move, way = take, choose(pose)
        if not way:
            move, way = drag, choose_drag(pose)
        if not way:
            break
        steps.append(dict(move(way, pose, true, physics), way=way, move=move.__name__, seen=pose, stood=true))
        true = steps[-1]["pose"]
        if move is take and steps[-1]["why"] != "missed" or steps[-1]["end_tilt"] >= oc.TILT_DEG:
            break
    worst = {k: max((r[k] for r in steps), default=0) for k in ("rise_mm", "tilt", "touch_mm_s", "hop_mm", "peak_n")}
    last = steps[-1] if steps else {}
    return dict(start=start, physics=physics, ahead=bool(steps), steps=steps, **worst, inside=any(r["inside"] for r in steps), spilled=worst["rise_mm"] > FREE_MM,
                done=bool(last.get("good") and last["move"] == "take" and worst["rise_mm"] <= FREE_MM), standing=not steps or last["end_tilt"] < oc.TILT_DEG, seconds=round(time.time() - begin, 1))


def summary(rows):
    go = [r for r in rows if r["ahead"]]
    share = lambda n: f"{n} ({100 * n / max(1, len(go)):.1f} %)"
    middle = lambda k: [sorted(r[k] for r in go)[int(q * (len(go) - 1))] for q in (.5, .9, 1)]
    return dict(layouts=len(rows), went_ahead=len(go), done=sum(r["done"] for r in go), not_done=share(sum(not r["done"] for r in go)), hard=share(sum(r["peak_n"] > oc.HARD_N for r in go)),
                finger_inside=sum(r["inside"] for r in go), spilled=sum(r["spilled"] for r in go), fell=sum(not r["standing"] for r in go), quick_touch=share(sum(r["touch_mm_s"] > TOUCH_MM_S for r in go)),
                drawn_closer=sum(any(d["move"] == "drag" for d in r["steps"]) for r in go), closed_on_nothing=sum(any(d["why"] == "missed" for d in r["steps"]) for r in go), middle_90_most={k: middle(k) for k in ("rise_mm", "tilt", "touch_mm_s", "peak_n")},
                ways=Counter("%d/%d/%d" % tuple(d["way"][k] for k in ("pitch", "roll", "z")) for r in go for d in r["steps"] if d["move"] == "take").most_common())


def show(rows):
    for r in rows:
        if not r["done"]:
            rel = chain.signed(r["start"][2] - math.degrees(math.atan2(r["start"][1], r["start"][0] - 1000 * BASE)))
            print("%.0f mm, handle %.0f" % (math.hypot(r["start"][0] - 1000 * BASE, r["start"][1]), rel), "" if r["ahead"] else "not tried",
                  [(d["move"], *(d["way"][k] for k in ("pitch", "roll", "z")), d["why"], d["what"], *(d[k] for k in ("rise_mm", "touch_mm_s", "peak_n"))) for d in r["steps"]])


if __name__ == "__main__":
    spare_core()
    begin, final = time.time(), sys.argv[1] == "final"
    count, seed = FINAL if final else map(int, sys.argv[2:4])
    if final and OUT.exists():
        sys.exit("done already, once is enough")
    with ProcessPoolExecutor(18) as pool:
        rows = list(pool.map(both, sorted(chain.starts(seed, count), key=lambda j: -j[1][0]), chunksize=1))      # the far ones take longest: first
    print(json.dumps(summary(rows), ensure_ascii=False), "%.0f s" % (time.time() - begin))
    show(rows)
    if final:
        OUT.write_text(json.dumps(dict(seed=seed, summary=summary(rows), rows=rows), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
