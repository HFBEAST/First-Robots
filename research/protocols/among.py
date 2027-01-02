"""The mug among other things on the table: both mugs, from the first look to the tray.

After each look the arm takes the first of these that its previews allow: lift the mug on a way over or round the things (others.py); bring the mug
nearer or turn its handle round, clear of them (steel.py, gentle.py); push aside, standing, the thing that is in the way (shove.py). Only when none is
left it asks a person, and then to take away the fewest things (Hauser 2014, as in clutter.py), or to move the mug.

Test, written before its run, once: FINAL other layouts of each mug, the mug anywhere on the paper, one to four things of others.THINGS round it, free to slide and
to fall, of .6 to 1.5 times their usual weight and .5 to 1.5 times the friction, neither known to the arm. It sees the mug 3.3 mm per axis and 7 degrees wrong, the things
as SEEN says, and a glass without its height. Nothing is said of the mug. A person who is asked takes away exactly what was named, or puts the mug where it is asked for, 10 mm and
10 degrees wrong at most, twice at most. Of all runs:
- at most 5 % end badly: the mug does not stand upright at the end or not in the tray, water went over the rim, or a thing nobody meant to push fell or went more
  than 15 mm from its place;
- at most 10 % press harder than 10 N, be it the mug, a thing they meet or one they push (PD-20261231-36); no finger is ever inside the mug (PD-20261231-41); at most 10 % touch down faster than 50 mm/s;
- at most 5 % touch any thing at all that they did not mean to push;
- of those mugs that go without a person when nothing else is on the table, at least 60 % go without one among the things too;
- of the runs without a person at least 90 % take at most four goes.
Told, not judged: how often an arm that knows nothing of the things, as until now, knocks them over or away.
Practice before, seeds 5 to 7, 52 layouts of each mug: none ended badly, 3 of 104 pressed harder than 10 N, 1 touched a thing it did not mean to; of 80 that go without
a person on the empty table 49 did so among the things (small 34 of 47, steel 15 of 33), 48 of all 50 in at most four goes. Pushing something aside was part of 5 of these 50.

`python -m research.protocols.among 30 5 small,steel` plays 30 layouts of each mug from seed 5; `bare`: with nothing else on the table; `among final`: the test."""
import json
import math
import random
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

from research.protocols import gentle as g
from research.protocols import mug_moves as mm
from research.protocols import others as o
from research.protocols import outcome_check as oc
from research.protocols import real_mug_chain as chain
from research.protocols import shove as v
from research.protocols import steel
from research.protocols import suit as s

FINAL, RESULT, LIKE_BARE = (60, 2027010203), Path("research/reports/20270102-among.json"), .6
GOES, ASKS, PUSHES, FELL_DEG, KEPT_MM = 7, 2, 2, 15, 15                    # goes before it asks, and how often; how often it pushes the same thing; a thing that leans so far has fallen; one nobody meant to touch that moved so far was knocked away
SEEN = dict(at=3.3, wider=5., size=3., high=5., turn=5.)      # how wrong a thing is seen (one sigma; mm, degrees): at as for the mug; wider: seen that much too wide, by five photos of the two mugs measured as things nobody knew
EYE = 2., 3.3                                                     # how wrong the second look is (one sigma): degrees of lean and mm of its place, per axis. Three photos of the big mug standing upright said 1.4 degrees at most, 2.1 with half of it hidden
CLEAR, TALL = ("glass",), .25                                   # the depth camera sees no height of these: they count as so tall (m), nothing goes over them and nobody pushes them


def lifts(cup, pose, heavy=False):
    if cup == "small":
        return list(g.WAYS)
    r, _, side = steel.polar(pose)
    return steel.hooks(pose) if steel.window(r, side, 4) and not (heavy and r > steel.FAR + 15) else []


def moves(cup, pose):
    """Ways to bring the mug to a better place, by kind."""
    if cup == "small":
        return [("drag", w) for w in g.DRAGS]
    far = steel.polar(pose)[0] > steel.FAR + 15 and bool(lifts(cup, pose))
    return [("haul", dict(h, ease=ease)) for h in steel.hooks(pose) for ease in (1.5, 2.5) if far] + ([("push", w) for w in mm.onward(pose, most=40)] if mm.goes(pose) <= steel.HOPELESS else [])


def _round(job):
    return [(cost, met, "lift", w) for cost, met, w in o.ways_round(*job)]


def _moving(job):
    move, w, pose, things = job
    got = o.moving_round(move, w, pose, things)
    return got and (0., got[0], move, got[1])


def spread(found):
    """The cheapest way for each hold first, then the others: the previews may refuse a hold altogether."""
    seen, first, rest = set(), [], []
    for cost, met, _, w in sorted(found, key=lambda f: f[0]):
        key = tuple(w.get(k) for k in ("kind", "pitch", "roll", "z", "past"))
        (rest if key in seen else first).append(w)
        seen.add(key)
    return first + rest


def previewed(choose, ways):
    """What `choose` picks of these ways, tried without the hand's own way from and to its rest: that was checked by its shape, and would double the time."""
    bare = [{k: x for k, x in w.items() if k not in ("come", "go")} for w in ways]
    got = choose(bare)
    way = got[0] if isinstance(got, tuple) else got
    full = next((w for w, b in zip(ways, bare) if b is way), None)
    return full and ((full, *got[1:]) if isinstance(got, tuple) else full)


def onward(ways, pose, each):
    """As steel.choose_push, of these pushes."""
    rows = each(steel.rolled, ways, repeat(pose), repeat(pose), repeat((1., steel.FULL)), repeat(None), repeat("strict"))
    ends = sorted((mm.goes(r["pose"]), k) for k, r in enumerate(rows) if r["ok"])
    return g.best(steel.rolled, [ways[k] for _, k in ends][:4], pose, each, 1)


def decide(cup, pose, things, told="", each=map, heavy=False, kept=(), suits=None, tired=()):
    """(move, way, suit): "lift", "haul", "push", "drag" or "shove"; or ("ask", the things to take away by their numbers, None); or (None, "", None).
    `kept`: numbers of things that must not be pushed; `tired`: holds that do not work here (worn)."""
    things, holds = o.parted(things, pose, g.CUPS[cup].radius), [w for w in lifts(cup, pose, heavy) if hold(w) not in tired]
    found = [x for rows in each(_round, [(w, pose, things) for w in holds]) for x in rows]
    if found:
        got = previewed(lambda ways: s.choose(pose, told, each, ways, suits), spread(found)[:6])
        if got:
            return "lift", *got
    blocked = [x for rows in each(_round, [(w, pose, things, 2, True) for w in holds]) for x in rows if x[1]] if holds and not found else []
    asks = []
    if blocked:                                                    # it could be lifted here if something were not in the way
        push, who = v.choose(pose, things, blocked, each, kept=kept)
        if push:
            return "shove", push, None
        asks.append(who)
    tried = [x for x in each(_moving, [(move, w, pose, things) for move, w in moves(cup, pose) if hold(w) not in tired]) if x]
    free = [(move, w) for _, met, move, w in tried if not met]
    for kind, play, enough in (("haul", steel.hauled, 5), ("drag", g.drag, 4)):
        way = previewed(lambda ways: g.best(play, ways, pose, each, enough), [w for move, w in free if move == kind])
        if way:
            return kind, way, None
    ways = [w for move, w in free if move == "push"][:10]
    way = previewed(lambda ways: onward(ways, pose, each), ways)
    if way:
        return "push", way, None
    if cup == "steel" and found and not heavy and not told:       # it could not hold a full one so far out; whether this one is full it feels only when it lifts it, and puts it back if so. Not the small mug: what fails there is the grip, and it would slip
        got = previewed(lambda ways: s.choose(pose, "empty", each, ways, suits), spread(found)[:6])
        if got:
            return "lift", *got
    barred = [x for x in tried if x[1] and min(x[1]) >= 0]             # the table's best pushes come first
    if barred:
        push, who = v.choose(pose, things, barred, each, kept=kept)
        if push:
            return "shove", push, None
        asks.append(who)
    asks = [a for a in asks if a]
    return ("ask", sorted(min(asks, key=len)), None) if asks else (None, "", None)


def hold(way):
    return tuple(way.get(k) for k in ("kind", "pitch", "roll", "z", "past"))


def worn(goes):
    """Holds on which the mug hung askew, from which it was left behind, or at which the hand came down on it, twice since a person moved it: another one is tried then."""
    return {h for h, n in Counter(hold(d["way"]) for d in goes if d["why"] in ("askew", "left behind", "blocked")).items() if n > 1}


def look(things, rng):
    """The things as the camera gives them."""
    out = []
    for kind, x, y, z, a, b, c, turn, *more in things:
        off = lambda mm_: rng.gauss(0, mm_) / 1000
        a, b, high = a + SEEN["wider"] / 1000 + off(SEEN["size"]), b + SEEN["wider"] / 1000 + off(SEEN["size"]), TALL if more[2:] and more[2] in CLEAR else max(2 * c + off(SEEN["high"]), .004)
        out.append((kind, x + off(SEEN["at"]), y + off(SEEN["at"]), high / 2, a, a if kind == "can" else b, high / 2, turn + math.radians(rng.gauss(0, SEEN["turn"]))))
    return out


def layouts(seed, count, cup):
    """Mug anywhere on the paper, one to four other things round it, no two of them nearer than 15 mm."""
    rows = []
    starts = steel.starts(seed, count) if cup == "steel" else chain.starts(seed, count)
    for k, (own, pose) in enumerate(starts):
        rows.append((own, cup, pose, strew(random.Random(own), cup, pose, 1 + k % 4)))
    return rows


TRIES = 20000                                       # no layout used so far needed as many for one thing; without an end the fourth of seed 2027010205 was sought for half an hour


def strew(rng, cup, pose, n):
    """n different things, in m, with weight and friction. When there is no room left for one, all are strewn anew."""
    c, tray = g.CUPS[cup], ("box", *g.TRAY, 0, .105, .076, 0, 0.)
    a = math.radians(pose[2])
    mug = [(pose[0] / 1000 + k * .012 * math.cos(a), pose[1] / 1000 + k * .012 * math.sin(a)) for k in range(8)]
    out = []
    for name in rng.sample(list(o.THINGS), n):
        kind, wide, deep, high, kg = o.THINGS[name]
        for _ in range(TRIES):
            turn = 0. if kind == "can" else rng.uniform(-math.pi, math.pi)
            x, y = rng.uniform(.16, .5), rng.uniform(-.29, .25)
            t = (kind, x, y, high / 2000, wide / 2000, deep / 2000, high / 2000, turn, kg * rng.uniform(.6, 1.5), o.SLIDE * rng.uniform(.5, 1.5), name)
            near = lambda p, r: o.gap(t, p) < r
            if near((pose[0] / 1000, pose[1] / 1000), c.radius + .015) or any(near(p, .025) for p in mug) or math.hypot(x - g.BASE, y) - v.round_(t) < .12:
                continue
            if any(o.apart(t, other) < .015 for other in [*out, tray]):
                continue
            out.append(t)
            break
        else:
            return strew(rng, cup, pose, n)
    return out


def play(move, way, suit, pose, true, things, physics, wrong_nm, seen, watch=None, eye=None):
    """One go for real: the things are free to slide and to fall. `eye`: how wrong it sees the mug when it stops after the first bit (gentle.play)."""
    real = [t[:10] for t in things]
    if move == "shove":
        return v.shove(way, pose, true, real, "", watch, physics)
    way = dict(way, others=real, known=way.get("others")) if real else way
    if move == "lift":
        return s.go(way, suit, pose, true, physics, "", wrong_nm, watch, eye)
    if move == "drag":
        return g.drag(way, pose, true, physics, watch, eye=eye)
    return {"haul": steel.hauled, "push": steel.rolled}[move](way, pose, true, physics, watch)


def one(job, each=map, run=lambda f, *a: f(*a), blind=False, suits=None, looks=True, worse=1.):
    """One layout from the first look to the last. `blind`: the arm knows nothing of the things, as until now, to compare with.
    `suits`: () for practice, which takes half the time: the softest squeeze and the best pace are not looked for. `looks`: whether it stops and looks
    after the first bit of a lift or a drag. `worse`: so many times as wrong as usual it sees where the mug stands."""
    seed, cup, true, things = job
    rng, begin, start, all_, goes, asked = random.Random(seed), time.time(), true, things, [], []
    rub, full, wrong_nm = rng.uniform(.5, 1.5), rng.uniform(1., steel.FULL if cup == "steel" else g.FULL), rng.uniform(-s.ERROR_NM, s.ERROR_NM)
    since, heavy, why, kept, second = 0, False, "", set(), random.Random(f"{seed} second look")
    while True:
        pose, seen = chain.seen(true, rng, tuple(worse * e for e in chain.ERROR)), look(things, rng)
        numbers = [i for i, t in enumerate(things) if t[10] in kept or t[10] in CLEAR]
        move, way, suit = decide(cup, pose, [] if blind else seen, "", each, heavy, numbers, suits, worn(goes[len(goes) - since:])) if since < GOES else (None, "long", None)
        if move in (None, "ask"):
            why = way if move is None else "things"
            if len(asked) == ASKS or blind or move is None and heavy and goes[-1]["why"] == "heavy":
                break
            if move == "ask":                                     # a person takes away what was named
                asked.append(dict(why="things", take=[things[k][10] for k in way]))
                things = [t for k, t in enumerate(things) if k not in way]
            else:
                target, take = free_place(cup, pose, seen, each, suits) or (None, ())
                if not target:
                    break
                asked.append(dict(why="mug", take=[things[k][10] for k in take]))
                true, things = chain.followed(true, pose, target, rng), [t for k, t in enumerate(things) if k not in take]
            since, why = 0, ""
            continue
        row = run(play, move, way, suit, pose, true, things, (rub, full), wrong_nm, seen, None, eye(second) if looks else None)
        since += 1
        goes.append(dict(row, move=move, suit=suit, way={k: x for k, x in way.items() if k not in ("route", "come", "go", "path", "way", "others")}, pushed=things[way["thing"]][10] if move == "shove" else None, seen=pose, stood=true))
        if move == "shove" and (not row["ok"] or sum(d["pushed"] == goes[-1]["pushed"] for d in goes) == PUSHES):
            kept.add(goes[-1]["pushed"])                          # once it did not go as thought, or twice as it did: not again
        things = [(*t[:1], *p[:3], *t[4:7], p[3], *t[8:]) for t, p in zip(things, row["things"])] if row.get("things") else things
        true = row["pose"]
        again = cup == "steel" and move == "lift" and steel.nearer_first(row, steel.polar(pose)[0]) and not heavy
        heavy |= again
        if row["end_tilt"] >= oc.TILT_DEG or move == "lift" and row["why"] not in s.LOOK_AGAIN and not again or fallen(row):
            break
    last = goes[-1] if goes else {}
    deep = 1000 * g.CUPS[cup].height - 6 - (steel.depth(s.MUG_KG * full) if cup == "steel" else s.depth(s.MUG_KG * full))
    spilled = any(r["rise_mm"] > deep for r in goes)
    done = bool(last.get("good") and last["move"] == "lift" and not spilled)
    back = bool(last.get("why") == "heavy" and last["end_tilt"] < oc.TILT_DEG)
    things_bad = any(fallen(r) for r in goes) or any(r.get("knocked_mm", 0) > KEPT_MM for r in goes)
    return dict(cup=cup, seed=seed, start=start, things=all_, physics=(rub, full), goes=goes, asked=asked, refused=why, done=done, put_back=back, spilled=spilled, fell=bool(goes) and last["end_tilt"] >= oc.TILT_DEG,
                things_bad=things_bad, touched=max((r.get("thing_n", 0) for r in goes), default=0), pressed=max((r.get("pressed_n", 0) for r in goes), default=0), **{k: max((r[k] for r in goes), default=0) for k in ("touch_mm_s", "peak_n", "tilt")}, inside=any(r["inside"] for r in goes),
                badly=bool(goes) and (spilled or things_bad or last["end_tilt"] >= oc.TILT_DEG or last["move"] == "lift" and not (done or back) and last["why"] not in s.LOOK_AGAIN), seconds=round(time.time() - begin, 1))


def fallen(row):
    return row.get("thing_lean", 0) >= FELL_DEG


def free_place(cup, pose, things, each, suits=None):
    """Where a person should put the mug when the arm cannot do anything with it where it stands, and what they should take away as well."""
    from research.protocols import mug_plan

    found = []
    for target in [steel.ask(pose, "no way", "", each)] if cup == "steel" else mug_plan.targets(pose):
        at = target and np.array(target[:2]) / 1000
        under = [k for k, t in enumerate(things) if o.gap(t, at) < g.CUP.radius + .02] if target else ()                # where the mug shall stand nothing else can
        move, way, _ = decide(cup, target, [t for k, t in enumerate(things) if k not in under], "", each, suits=suits) if target else (None,) * 3
        if move:
            rest = [k for k in range(len(things)) if k not in under]
            found.append((len(under) + (len(way) if move == "ask" else 0), len(found), target, [*under, *([rest[k] for k in way] if move == "ask" else ())]))
            if not found[-1][0]:
                break
    return min(found)[2:] if found else None


def eye(rng):
    return rng.gauss(0, EYE[0]), rng.gauss(0, EYE[0]), rng.gauss(0, EYE[1]) / 1000, rng.gauss(0, EYE[1]) / 1000


def every(jobs, blind=False, suits=None, looks=True, worse=1.):
    with ProcessPoolExecutor(18) as pool, ThreadPoolExecutor(12) as threads:
        rows = []
        for row in threads.map(lambda job: one(job, pool.map, lambda f, *a: pool.submit(f, *a).result(), blind, suits, looks, worse), jobs):
            rows.append(row)
            if len(rows) % 20 == 0 and len(jobs) > 20:
                print("%d of %d, %s" % (len(rows), len(jobs), time.strftime("%H:%M")), file=sys.stderr, flush=True)
        return rows


def summary(rows):
    out = {}
    for cup in ("small", "steel"):
        x = [r for r in rows if r["cup"] == cup]
        if x:
            gone = [r for r in x if r["goes"]]
            alone = [r for r in x if by_itself(r)]
            out[cup] = dict(layouts=len(x), went=len(gone), done=sum(r["done"] for r in x), put_back=sum(r["put_back"] for r in x), badly=sum(r["badly"] for r in x), alone=len(alone), things_bad=sum(r["things_bad"] for r in x), touched=sum(r["touched"] > 0 for r in x),
                            hard=sum(map(hard, x)), inside=sum(r["inside"] for r in x), quick_touch=sum(r["touch_mm_s"] > g.TOUCH_MM_S for r in x), spilled=sum(r["spilled"] for r in x), fell=sum(r["fell"] for r in x),
                            asked=dict(Counter("+".join(a["why"] for a in r["asked"]) for r in x)), taken=sum(len(a.get("take", ())) for r in x for a in r["asked"]), moves=dict(Counter(d["move"] for r in x for d in r["goes"])), goes=dict(sorted(Counter(len(r["goes"]) for r in alone).items())),
                            refused=dict(Counter(r["refused"] for r in x if r["refused"])), seconds=statistics.median(r["seconds"] for r in x))
    return out


def report(rows):
    for cup, x in summary(rows).items():
        print(cup, json.dumps(x, ensure_ascii=False))
    for r in rows:
        if r["asked"] or r["badly"] or not (r["done"] or r["put_back"]) or hard(r) or r["touched"]:
            print(r["cup"], r["seed"], [round(p) for p in r["start"]], [(t[10], round(1000 * t[1]), round(1000 * t[2])) for t in r["things"]], "asked", [a.get("take", a["why"]) for a in r["asked"]], r["refused"], "done" if r["done"] else "back" if r["put_back"] else "BADLY" if r["badly"] else "gave up",
                  [(d["move"], d["pushed"] or "", d["why"] or "good", d["what"], d["peak_n"], d.get("thing"), d.get("thing_n"), d.get("knocked_mm"), d.get("thing_lean"), d.get("pressed_n"), d["tilt"]) for d in r["goes"]])


def hard(row):
    """Whether the mug, or a thing, pushed on purpose or not, was pressed harder than the owner allows."""
    return max(row["peak_n"], row["touched"], row["pressed"]) > oc.HARD_N


def by_itself(row):
    return not row["asked"] and (row["done"] or row["put_back"])


def met(rows, bare):
    """The conditions in the head of this file; `bare`: the same mugs with nothing else on the table."""
    n, alone = len(rows), [r for r in rows if by_itself(r)]
    could = {(r["cup"], r["seed"]) for r in bare if by_itself(r)}
    counts = dict(runs=n, badly=sum(r["badly"] for r in rows), hard=sum(map(hard, rows)), inside=sum(r["inside"] for r in rows), quick_touch=sum(r["touch_mm_s"] > g.TOUCH_MM_S for r in rows), touched=sum(r["touched"] > 0 for r in rows),
                  alone=len(alone), alone_bare=len(could), both=sum((r["cup"], r["seed"]) in could for r in alone), four_goes=sum(len(r["goes"]) <= 4 for r in alone))
    c = counts
    return dict(counts, met=dict(badly=c["badly"] <= .05 * n, hard=c["hard"] <= .1 * n, inside=c["inside"] == 0, quick_touch=c["quick_touch"] <= .1 * n, touched=c["touched"] <= .05 * n, alone=c["both"] >= LIKE_BARE * c["alone_bare"], four_goes=c["four_goes"] >= .9 * c["alone"]))


if __name__ == "__main__":
    chain.spare_core()
    begin, final = time.time(), sys.argv[1] == "final"
    (count, seed), cups = (FINAL, ("small", "steel")) if final else (map(int, sys.argv[1:3]), sys.argv[3].split(","))
    if final and RESULT.exists():
        sys.exit("done already, once is enough")
    jobs, suits = [j for cup in cups for j in layouts(seed, count, cup)], () if "plain" in sys.argv else None
    if "bare" in sys.argv:
        jobs = [(*j[:3], []) for j in jobs]
    rows = every(jobs, "blind" in sys.argv, suits)
    if final:
        bare, blind = every([(*j[:3], []) for j in jobs]), every(jobs, True)
        row = dict(seed=seed, met=met(rows, bare), summary=summary(rows), bare=summary(bare), blind=summary(blind), rows=rows, rows_bare=bare, rows_blind=blind)
        RESULT.write_text(json.dumps(row, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(row["met"]), json.dumps(row["bare"]), json.dumps(row["blind"]), sep="\n")
    report(rows)
    if "keep" in sys.argv:
        Path(sys.argv[-1]).write_text(json.dumps(rows, default=float), encoding="utf-8")
    print("%.0f s, slowest %.0f s" % (time.time() - begin, max(r["seconds"] for r in rows)))
