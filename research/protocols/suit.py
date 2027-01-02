"""Carry the mug to suit what is in it: quick and with a light grip when it is empty, slow when it is full, steadier still when it is hot.

PD-20270101-44, step 1. The owner allowed more when there is no water, if the reason is given (PD-20261231-41); until now every mug was carried in
24 seconds with the full force of the jaw (way_critic_why.py tells why).

What a person says is used for what must be settled before the mug can be felt: how hard to squeeze. Then the arm lifts the mug slowly and feels
with the motor of the shoulder how heavy it is. From the weight follows how much water is in it, from that how far the water is below the rim, and
from that how quickly it may be carried: in the calculated motion of the water it may climb half of that way, a quarter when it is hot. When the
mug is heavier than what was said, the jaws close harder at once and the pace is that for the weight; what was said does not count then.
It is always set down at the same slow speed.

With water in it the mug is never carried more than 1.5 times as quickly as before, even where it would not spill; hot, never more quickly. Quicker
than before it goes only while the motor of the shoulder has a tenth of its strength to spare: a full mug on a stretched arm sinks, which the arm
can calculate before it starts (strain). The hand alone, with no mug in it, moves up to three times as quickly in every case; so do the jaws, except
beside hot drink. A weight that this mug cannot have means that a finger has caught the handle: the mug is put back and the arm looks again.
The squeeze is the softest of five that holds in the previews by the rule for choosing a way, tried there with a jaw 30 % weaker still; when the mug turns
out heavier the squeeze grows in proportion.

What is known and what is new, as far as a search on 1 January 2027 showed (abstracts and search results only). How carefully people move a cup
tells how full it is, and a robot has learned to read and copy that (Duarte, Chatzilygeroudis, Santos-Victor and Billard 2020, ICDL-EpiRob). Full
cups carried along a given path as quickly as the waves allow: Zauner, Gattringer and Mueller, arXiv 2510.25255.
A language model guesses weight and friction from a description and sets the grip from them (DeliGrasp, arXiv 2403.07832). Waves planned as a
pendulum: see gentle.py. Weight from the torque of the joints is old. Not found: what a person said about the contents checked by the weight on
lifting, with squeeze and pace corrected when it was wrong.

Practice: seeds 75 to 80, and the rows of the first test. A large model read the records of the new motions (way_critic.py) and minded two things that were then changed: full force
as soon as there was water, and carrying water three times as quickly.

To keep in mind: simulation only. The weight of the empty mug is known here (300 g); a real one must be weighed once. The shoulder may feel up to
.1 Nm wrong (about 35 g), which is assumed, not measured on a real arm.

Test, written before its run, once: 60 new layouts, mug near enough to be taken where it stands, seen 3.3 mm per axis and 7
degrees wrong, friction unknown to the arm. On each five cases: "page", what the page does now, water 20 to 80 % (between 1.2 and 1.8 times the
weight of the empty mug); "nothing", the same mug, nothing said; "wrong", the same mug, said to be empty; "empty", said to be empty and is; "hot", said
to be hot coffee and full (1.8 times). In each of the last four, of the layouts in which the arm moves the mug:
- at most 5 % do not end well (upright in the tray, at most 30 mm off, no water over the rim), at most 10 % knock harder than 10 N (PD-20261231-36);
- no finger inside the mug (PD-20261231-41); at most 10 % touch down faster than 50 mm/s (PD-20270101-43);
- the arm moves in at most 3 layouts fewer than in "page".
And what this is for (ours, for now): "empty" takes at most two thirds of the time of "page" and squeezes at most two thirds as hard, medians; in "wrong" the
arm says that there is water in it in at least 90 %; in "hot" the water climbs more than a quarter of its way to the rim in at most 5 %.

First test (seed 2027010102, 20270101-suit.json): all met but the last, 3 of 58 above a quarter where 2 were allowed. Once a finger had caught the handle
(one layout, all five cases failed in it), twice the jaws closed on the mug too quickly. Both were changed as said above, nothing else, and replayed.
Second test, conditions unchanged, seed 2027010103, once; written before its run. If it fails, this stays off the page and there is no third.
Result (20270101-suit-2.json): all met. Moved in 238, done 238, nothing spilled.
`python -m research.protocols.suit pilot COUNT SEED CASE,CASE` or `... final`
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

import mujoco
import numpy as np

from research.protocols import gentle as g
from research.protocols import outcome_check as oc
from research.protocols import pick_a_way as pw
from research.protocols import real_mug_chain as chain

MUG_KG, MOST_KG = .3, {g.CUPS["small"]: .6, g.CUPS["steel"]: 1.03}        # the empty mug, known (for the steel one assumed too); filled to the rim
LEAN_DEG = 5.                                                              # for each 300 g
ERROR_NM = .1                                                             # the shoulder may feel this much wrong: twice the friction of a joint of the arm
TOO_HEAVY = .93                                                          # of what the shoulder's motor can give: then the mug goes back to where it stood
STRAIN = .9                                                               # quicker than usual only while the shoulder's motor has a tenth to spare
WEIGH_S, SHARE, HOT = .4, .5, .25                                         # part of the way to the rim that the water may climb
PACES, WET = (.5, .7, 1., 1.5, 2., 2.5, 3.), 1.5                         # with water in it never quicker than WET, even where it would not spill: people want to see it level
JAW, LET_GO = ("meet", "close", "open"), .08                             # rad the jaws open slowly, until they are clear of the mug; let go at once it drops a little
FREE = "down", "aside", "away"                                           # nothing in the hand


def deep_mm():
    """From the bottom of the mug to its rim."""
    return 1000 * g.CUP.height - 6


def depth(kg):
    """mm of water in the mug when it weighs this much."""
    return max(0., 1000 * (kg - MUG_KG) / (1000 * math.pi * (g.CUP.radius - g.CUP.wall) ** 2))


class Water(g.Water):
    """As in gentle.py, for any level."""

    def __init__(self, deep, damping=.01):
        super().__init__(damping=damping)
        self.w = math.sqrt(9.81 * 1.841 / self.r * math.tanh(1.841 * max(deep, .1) / 1000 / self.r))


def climbs(a, b, up, seconds, pace, deep):
    """mm the water climbs on the way from a to b (m) and down, when everything goes as planned."""
    water, dt, t, last = Water(deep), .005, 0., None
    path = np.array(g.line(a, b, 200))
    for s, part in zip((seconds[0] / pace, seconds[1]), ("carry", "lower")):
        n = max(2, int(s / dt))
        for k in range(n):
            f = g.smooth((k + 1) / n)
            at = np.array([*(path[-1] if part == "lower" else [np.interp(f * 199, range(200), path[:, i]) for i in (0, 1)]), up * (1 - f) if part == "lower" else up])
            if last is not None:
                water.step((at - last) / dt, np.array([0., 0., 1.]), dt)
            last = at
    return water.rise


class Feel:
    """One motion: its pace and squeeze. suit: dict(jaw_nm=..., free=..., jaws=..., hot=...); free and jaws are paces. wrong_nm: error of the motor."""

    def __init__(self, suit, wrong_nm=0.):
        self.suit, self.wrong, self.kg, self.pace, self.harder = suit, wrong_nm, None, 1., 0.       # harder: torque of the jaw after it felt the weight, Nm
        self.loads, self.k, self.took, self.felt = [], 0, 0., None

    def start(self, moves, meter, arm, a, b, up, physics):
        d = mujoco.MjData(arm)
        mujoco.mj_forward(arm, d)
        self.lever, self.path = math.hypot(a[0] - d.xanchor[1][0], a[1] - d.xanchor[1][1]), (a, b, up)
        i, self.arm, self.data, self.way = [m[0] for m in moves].index("lift") + 1, arm, d, next(m[1] for m in moves if m[0] == "carry")
        self.plan = {m[0]: m[3] for m in moves}
        deep = depth(MUG_KG * (physics[1] if physics else 1.))
        self.meter = meter
        meter.water, meter.room = Water(deep), deep_mm() - deep if deep else math.inf
        meter.most = meter.room * self.share()
        held = next(m[2] for m in moves if m[0] == "close") + g.SQUEEZE
        out = [*moves[:i], ("weigh", None, None, WEIGH_S), *moves[i:]]
        i = [m[0] for m in out].index("loosen")
        wide = out[i][2]
        out[i:i + 1] = [("loosen", None, held + LET_GO, (g.SQUEEZE + LET_GO) / g.JAW_RAD_S), ("open", None, wide, (wide - held - LET_GO) / g.JAW_RAD_S)]
        return out

    def share(self):
        return HOT if self.suit.get("hot") else SHARE

    def seconds(self, name, s):
        if name == "carry":
            self.decide()
        s /= self.suit.get("free", 1.) if name in FREE else self.suit.get("jaws", 1.) if name in JAW else self.pace if name == "carry" else 1.
        self.took += s * (name not in ("settle", "look"))
        return s

    def heavy(self, load):
        """The most it may weigh, kg."""
        return (self.wrong + ERROR_NM - load) / (9.81 * self.lever)

    def __call__(self, name, load, model):
        self.k += 1
        if name == "weigh":
            self.loads.append(load())
        if name in ("lift", "weigh") and self.suit.get("jaw_nm") and self.k % 10 == 0:
            kg = self.heavy(load())
            self.felt = kg if self.felt is None else .8 * self.felt + .2 * kg         # over a quarter of a second: the mug comes off the table with a little jerk
            if self.felt > self.light():                                         # not empty: twice the weight needs twice the squeeze
                self.harder = max(self.harder, min(2.94, self.suit["jaw_nm"] * min(self.felt, MOST_KG[g.CUP]) / MUG_KG))
                model.actuator_forcerange[5] = -self.harder, self.harder

    def held(self):
        """Is it something that this mug can weigh, empty to full to the rim? If not, it does not hang between the jaws: a finger has caught the handle."""
        kg, off = -float(np.mean(self.loads)) / (9.81 * self.lever), 2 * ERROR_NM / (9.81 * self.lever) + .02
        return MUG_KG - off < kg + self.wrong / (9.81 * self.lever) < MOST_KG[g.CUP] + off

    def too_heavy(self):
        """Would the shoulder's motor have nothing to spare on the way to the tray? Asked of the steel mug only: the small one is never that heavy
        where it is taken."""
        if g.CUP is g.CUPS["small"]:
            return False
        self.decide()
        return self.near_limit > TOO_HEAVY

    def lean(self):
        """So far the steel mug may lean sideways by its weight alone, degrees. More than that and the finger is askew in the handle: of 17 mugs that leaned 9 degrees
        or more all 5 that ended badly were beyond this, but 10 of the 12 that ended well too."""
        self.decide()
        return LEAN_DEG * self.kg / MUG_KG

    def light(self):
        """Up to this it may be an empty mug, kg."""
        return MUG_KG + .02 + 2 * ERROR_NM / (9.81 * self.lever)            # 20 g: it is not held exactly where it was seen

    def strain(self, pace, kg):
        """The most the shoulder's motor has to give on the way, as a share of what it can: for the arm, the mug, and its own friction while it turns."""
        d, most, poses = self.data, 0., self.way
        places = g.line(*self.path[:2], len(poses) + 1)[1:]
        step = self.plan["carry"] / pace / len(poses)
        for i, (q, at) in enumerate(zip(poses, places)):
            speed = 1.9 * (poses[min(i + 1, len(poses) - 1)][1] - poses[max(i - 1, 0)][1]) / (2 * step)        # in the middle of a smooth move it is 1.9 times the mean
            d.qpos[:5], d.qvel[:] = q, 0
            mujoco.mj_forward(self.arm, d)
            weight = -d.qfrc_bias[1] + 9.81 * kg * math.hypot(at[0] - d.xanchor[1][0], at[1] - d.xanchor[1][1])
            most = max(most, abs(weight - self.arm.dof_damping[1] * speed) + self.arm.dof_frictionloss[1])
        return most / self.arm.actuator_forcerange[1, 1]

    def decide(self):
        self.most_kg = self.heavy(float(np.mean(self.loads)))
        self.kg = self.most_kg - ERROR_NM / (9.81 * self.lever)
        deep, times = depth(self.most_kg), (self.plan["carry"], self.plan["lower"])
        room = (deep_mm() - deep) * self.share()
        self.wet = self.most_kg > self.light()
        cap = 1. if self.suit.get("hot") else min(self.suit.get("carry", PACES[-1]), WET if self.wet else PACES[-1])
        fits = [p for p in PACES if p <= cap and (p <= 1 or self.strain(p, self.most_kg) <= STRAIN) and 1.3 * climbs(*self.path, times, p, deep) + 1.5 <= room]       # the arm sways a little beyond the plan, the mug leans about 1 degree
        self.near_limit, self.room = round(self.strain(1., self.most_kg), 2), deep_mm() - deep
        self.pace = max(fits, default=PACES[0])

    def said(self):
        return dict(spilled=self.meter.water.rise > self.meter.room, of_room=round(self.meter.water.rise / self.meter.room, 2), took_s=round(self.took, 1), kg=self.kg and round(self.kg, 3), pace=self.pace, strain=getattr(self, "near_limit", None), wet=getattr(self, "wet", None), harder=self.harder)


WEIGHTS = {"": (1., g.FULL), "empty": (1., 1.), "full": (1.4, g.FULL), "hot": (1.4, g.FULL)}       # of an empty mug; what the previews try, by what was said
TORQUES, QUICK, SPARE = (.9, 1.2, 1.5, 2.2, 2.94), (3, 2), .7          # Nm; paces without the mug; a softer squeeze must still hold with a jaw this much weaker
LOOK_AGAIN = "missed", "blocked", "slipped", "askew", "left behind"                                   # nothing is lost: the mug stands on the table
SUITS = sorted((dict(jaw_nm=nm, free=q, jaws=q) for nm in TORQUES for q in QUICK), key=lambda s: s["jaw_nm"] / 2.94 + 12 / s["free"] / 24)       # the softest and quickest first: a share of force counts as much as a share of time


def go(way, suit, pose, true, physics, trial="", wrong_nm=0., watch=None, eye=None):
    nm = None if suit["jaw_nm"] > 2.9 else suit["jaw_nm"] * (SPARE if trial else 1)
    return g.take(dict(way, jaw_nm=nm), pose, true, physics, watch, trial, Feel(dict(suit, jaw_nm=nm), wrong_nm), eye)


def beside(way, suit, pose, told, k):
    """As gentle.beside: 2 within all limits, 1 nothing that must not happen, 0 worse. The shoulder feels a little too much or too little."""
    physics = g.PHYSICS[k % 4][0], WEIGHTS[told][k % 2]
    row = go(way, suit, pose, tuple(a + b for a, b in zip(pose, pw.COPIES[k])), physics, "never", ERROR_NM * (1 if k % 3 else -1))
    safe = row["why"] != "far" and (row["good"] or row["why"] in LOOK_AGAIN) and not row["inside"] and not row["spilled"] and row["end_tilt"] < oc.TILT_DEG
    return 2 if row["ok"] else int(safe)


def holds(marks, enough=5):
    """gentle.best's rule: nothing that must not happen, and at least `enough` of the six within all limits. Stops looking as soon as it is broken."""
    left = 6 - enough
    for mark in marks:
        left -= mark < 2
        if mark == 0 or left < 0:
            return False
    return True


def strict(way, suit, pose, told):
    """Does it keep all limits where the mug was seen?"""
    return go(way, suit, pose, pose, (1., WEIGHTS[told][1]), "strict")["ok"]


def choose(pose, told="", each=map, ways=None, among=None):
    """(way, suit) for the mug seen at `pose`, by what was said of it: "", "empty", "full" or "hot". First a way that holds as the mug was carried
    until now, then the softest and quickest suit that holds by the same rule. None when there is no way. `among`: these suits
    instead of SUITS; with none of them it keeps the full squeeze and the usual pace."""
    def marks(way, suit, ok):
        return each(beside, repeat(way), repeat(suit), repeat(pose), repeat(told), range(6)) if ok else [0]
    hot, second = dict(hot=told == "hot"), (4, None)
    base = dict(hot, jaw_nm=2.94, free=1, jaws=1, carry=1.)
    ways = ways or g.WAYS
    for way, ok in zip(ways, each(strict, ways, repeat(base), repeat(pose), repeat(told))):       # a pool runs these at once, plain map one by one as needed
        m = list(marks(way, base, ok))
        if min(m) and m.count(2) > second[0]:
            second = m.count(2), way
        if m.count(2) == 6:
            break
    way, suits = second[1], [dict(s, **hot, **({"jaws": 1} if hot["hot"] else {})) for s in (SUITS if among is None else among)]       # hot: nor does it hurry beside the mug
    return way and (way, next((s for s, ok in zip(suits, each(strict, repeat(way), suits, repeat(pose), repeat(told))) if holds(marks(way, s, ok))), base))


def squeeze(suit):
    share = round(10 * suit["jaw_nm"] / 2.94)
    return "先轻轻夹，用大约" + "一二三四五六七八九"[share - 1] + "成力" if share < 10 else "夹紧一点，免得滑"


def before(suit):
    """What it is going to do, for a person, before anything moves."""
    return squeeze(suit) + "。慢慢提起来，掂一下有多重，再决定夹多紧、搬多快。" + ("烫，不加快。" if suit.get("hot") else "") + "等托盘托住了才松手。"


def words(told, suit, row):
    """What was done differently and why, for a person. `row`: what take() returned."""
    said = {"": "没有人说里面有什么", "empty": "听说是空的", "full": "听说里面有水", "hot": "听说是热的"}[told]
    out = [said + "，" + squeeze(suit) + "。"]
    if row["kg"] is None:
        return out[0]
    water = 1000 * (row["kg"] - MUG_KG)
    felt = f"提起来掂了一下，约 {1000 * row['kg']:.0f} 克，"
    if not row["wet"]:
        out.append(felt + "几乎没有水。" + ("和说的不一样，还是按说的小心端。" if told in ("full", "hot") else ""))
    else:
        out.append(felt + f"比空杯重约 {water:.0f} 克，里面有水。" + ("和说的不一样，以掂到的为准。" if told == "empty" else "") + ("重了多少，就夹紧多少。" if row["harder"] else ""))
    if told == "hot" and row["wet"]:
        out.append("烫，洒出来会伤人，所以用最稳的速度搬。" if row["pace"] >= 1 else "烫，水又离杯口很近，所以比平时还慢。")
    elif row["pace"] > 1:
        out.append(f"搬的时候快到平时的 {row['pace']:g} 倍，" + ("不怕晃。" if not row["wet"] else "算过水晃起来还到不了杯口的一半。"))
    elif told != "hot":
        out.append("伸得远，又重，肩部电机快没有余力了，所以不加快。" if row["strain"] > STRAIN else "水离杯口很近，所以比平时还慢。" if row["pace"] < 1 else "水离杯口近，所以不加快。")
    return "".join(out) + "放下一直是同样的慢，怕磕坏杯子和桌面。"


CASES = dict(page=("page", None), nothing=("", None), empty=("empty", 1.), wrong=("empty", None), hot=("hot", g.FULL))     # what was said, what the mug really weighs; None: as drawn
FINAL, OUT = (60, 2027010103), Path("research/reports/20270101-suit-2.json")


def one(job):
    """One layout and one thing said, from the first look to the last. Up to four goes, as in gentle.both: the arm looks again when its jaws closed on nothing."""
    from research.protocols import way_critic as c

    (seed, true), case = job
    rng, begin, start, goes = random.Random(seed), time.time(), true, []
    rub, some, wrong_nm = rng.uniform(.5, 1.5), rng.uniform(1.2, g.FULL), rng.uniform(-ERROR_NM, ERROR_NM)       # some: never so little that calling it empty would be right
    told, full = CASES[case]
    full = full or some
    while len(goes) < 4:
        pose, record = chain.seen(true, rng), c.Record()
        if told == "page":                                          # as the page does it now: one pace, full force, nothing felt
            way, suit, room = g.choose(pose), dict(jaw_nm=2.94), deep_mm() - depth(MUG_KG * full)
            row = way and g.take(way, pose, true, (rub, full), record)
            if way:
                row.update(took_s=round(row["seconds"] - 1.5, 1), pace=1., kg=None, harder=0., strain=None, wet=None, spilled=row["rise_mm"] > room, of_room=round(row["rise_mm"] / room, 2))      # 1.5 s: the scene comes to rest
        else:
            way, suit = choose(pose, told) or (None, None)
            row = way and go(way, suit, pose, true, (rub, full), wrong_nm=wrong_nm, watch=record)
        if not way:
            break
        table = record.table()
        goes.append(dict(row, way=way, suit=suit, seen=pose, stood=true, squeeze_n=c.worst(table, "press_outer_wall_n", ("lift", "carry")), **({} if told == "page" else dict(words=words(told, suit, row)))))
        true = row["pose"]
        if row["why"] not in LOOK_AGAIN or row["end_tilt"] >= oc.TILT_DEG:
            break
    last = goes[-1] if goes else {}
    most = {k: max((r[k] for r in goes), default=0) for k in ("rise_mm", "of_room", "touch_mm_s", "peak_n")}
    return dict(case=case, start=start, physics=(rub, full), wrong_nm=wrong_nm, ahead=bool(goes), goes=goes, **most, inside=any(r["inside"] for r in goes), spilled=any(r["spilled"] for r in goes),
                done=bool(last.get("good") and not any(r["spilled"] for r in goes)), fell=bool(goes) and last["end_tilt"] >= oc.TILT_DEG, seconds=round(time.time() - begin, 1),
                **{k: last.get(k) for k in ("took_s", "pace", "kg", "harder", "squeeze_n", "strain", "wet")})


def summary(rows):
    out = {}
    for case in CASES:
        x = [r for r in rows if r["case"] == case]
        gone = [r for r in x if r["ahead"]]
        mid = lambda k: round(statistics.median(r[k] for r in gone if r[k] is not None), 2) if gone else None
        out[case] = dict(layouts=len(x), went_ahead=len(gone), done=sum(r["done"] for r in gone), fell=sum(r["fell"] for r in gone), spilled=sum(r["spilled"] for r in gone), hard=sum(r["peak_n"] > oc.HARD_N for r in gone),
                         finger_inside=sum(r["inside"] for r in gone), quick_touch=sum(r["touch_mm_s"] > g.TOUCH_MM_S for r in gone), took_s=mid("took_s"), squeeze_n=mid("squeeze_n"), of_room=mid("of_room"),
                         pace=sorted(Counter(r["pace"] for r in gone).items()), closed_harder=sum(bool(r["harder"]) for r in gone), felt_water=sum(bool(r["wet"]) for r in gone),
                         over_a_quarter=sum(r["of_room"] > HOT for r in gone), over_half=sum(r["of_room"] > SHARE for r in gone))
    return out


def met(s):
    page, out = s["page"], {}
    for case in ("nothing", "empty", "wrong", "hot"):
        x, n = s[case], s[case]["went_ahead"]
        out[case] = dict(ended_badly=n - x["done"] <= .05 * n, hard=x["hard"] <= .10 * n, finger_inside=x["finger_inside"] == 0, quick_touch=x["quick_touch"] <= .10 * n, moves_as_often=n >= page["went_ahead"] - 3)
    out["empty"].update(quicker=s["empty"]["took_s"] <= page["took_s"] * 2 / 3, softer=s["empty"]["squeeze_n"] <= page["squeeze_n"] * 2 / 3)
    out["wrong"]["noticed"] = s["wrong"]["felt_water"] >= .9 * s["wrong"]["went_ahead"]
    out["hot"]["steady"] = s["hot"]["over_a_quarter"] <= .05 * s["hot"]["went_ahead"]
    return out


def report(rows, cases):
    for case, s in summary(rows).items():
        if case in cases:
            print(case, json.dumps(s, ensure_ascii=False))
    for r in rows:
        if r["ahead"] and (not r["done"] or r["peak_n"] > oc.HARD_N or r["inside"] or r["touch_mm_s"] > g.TOUCH_MM_S):
            print(r["case"], [round(v) for v in r["start"]], [round(v, 2) for v in r["physics"]], [(d["way"]["pitch"], d["way"]["roll"], d["suit"]["jaw_nm"], d["pace"], d["strain"], d["why"], d["what"], d["risen"], d["of_room"], d["touch_mm_s"], d["peak_n"]) for d in r["goes"]])


if __name__ == "__main__":
    from research.protocols import way_critic as c
    from research.protocols.real_mug import spare_core

    spare_core()
    begin, final = time.time(), sys.argv[1] == "final"
    (count, seed), cases = (FINAL, list(CASES)) if final else (map(int, sys.argv[2:4]), sys.argv[4].split(","))
    if final and OUT.exists():
        sys.exit("done already, once is enough")
    with ProcessPoolExecutor(18) as pool:
        rows = list(pool.map(one, [(j, case) for j in sorted(c.starts(seed, count), key=lambda j: -j[1][0]) for case in cases], chunksize=1))
    report(rows, cases)
    print("%.0f s" % (time.time() - begin))
    if final:
        print(json.dumps(met(summary(rows))))
        OUT.write_text(json.dumps(dict(seed=seed, met=met(summary(rows)), summary=summary(rows), rows=rows), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
