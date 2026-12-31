"""When the mug stands too far away to be carried steadily: pull it closer first, look again, then take it properly.

At the end of its reach the arm lies so flat that it can pinch the rim but not carry the mug without swinging. Moving an object on the table
to where it can be grasped well is known as pre-grasp manipulation (Chang, Srinivasa and Pollard, ICRA 2010, for heavy objects and arms with
seven joints); it is used here as it is. Pinch the side of the rim, lift the mug 15 mm, bring it along the arm's own line towards the base,
put it down, let go, rise. The mug hangs 20 to 27 degrees askew on the way, which is why it is not carried over the wall of the tray like
this. Sliding it on the table does not work: pulled at its rim, 72 mm up, a mug with a foot 35 mm wide in radius tips as soon as the table
rubs with more than about half its weight. Pinched at the point nearest the arm it turns out of the jaws; 60 degrees to the side it holds.

Test of the whole chain, written before its run, pass mark PD-20261231-36: of the layouts in which the arm moves the mug at least once, at
most 5 % do not end well in the tray and at most 10 % press harder than 10 N. A mug that is left standing halfway counts as not ended well.
How many can be done is only reported, beside the level way alone (what the photo page could do until now). 200 new layouts: the mug
anywhere on the paper, handle any way, every look 3.3 mm per axis and 7 degrees wrong, nobody touches the mug.
First run (seed 2026123115): not met. 12 of 164 ended badly (7.3 %); 152 were done, the level way alone could go ahead in 12. Seven closed
on nothing: the fixed jaw had only 6 mm of room and came down on the rim itself. The four of them that needed no pull were run again with 12 mm
of room and were held.
Second and last run, written before it (seed 2026123116): 12 mm of room for every way, the sideways way that leaned on the tray left out, and
when the jaws close on nothing they open and the arm looks once more, once; a trial must land within 22 mm (the limit is 30). Same limits; a
miss that is not made good counts as bad. Result: met. 4 of 167 ended badly (2.4 %), none hard, 163 done, the level way alone 6. All four
tipped the mug over while pulling it closer, 4 of 29 pulls, all from 42 cm or more away. No third run. Practice before it: seeds 3 and 43, 468 runs of ways chosen for 78 layouts, none bad.
Pilots before it: pick_a_way seeds 1-5, 11 (39 of 39 within reach, 2 of 234 runs bad); 36 far layouts of seed 41 (12 of 13 pulls ended well).

What the first real photo showed (2026-12-31, mug 44 cm away, handle towards the arm): every pull was refused, because a pull had to pass without
touching anything, although the limits above are about the end and about pressing. The held mug hangs askew and its handle brushes the table.
So a pull is now tried like everything else: it must end with the mug upright and nearer, and must not press harder than 10 N. That alone did
not help here: the pulls by the rim that ended well pressed too hard. New is a second kind for when no rim works: pinch the handle and drag
the mug along the table on its foot. It forgives less when the look has the direction wrong: with 7 degrees of error 2 of 54 tipped at the
photo's place, with 3 degrees, as the large model has it, none.
Test of that, written before its run, once (seed 2026123117): 80 new layouts, all too far away to be taken at once, same errors, same limits
over the whole chain; how many can be done is only reported. The seeds of the two runs above cannot be repeated with this file; their code is
in the history (12e3883). Practice before it: seed 51 (36 far layouts, handle tried first: 29 of 29 done), seed 53 (28 of 29, one tipped by
the handle), seeds 52 and 54 and the photo's place for choosing.
Result: met. Of the 71 that went ahead 69 were done; in 2 (2.8 %) the arm found no way after the pull and stopped, the mug standing. 2 pressed
harder than 10 N. 61 pulls, 54 by the rim and 7 by the handle: none tipped the mug.
`python -m research.protocols.pull_closer pilot COUNT SEED` or `... final`
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice, repeat
import json
import math
from pathlib import Path
import random
import sys
import time

import mujoco
import numpy as np

from first_robots import mug
from first_robots.held_prediction import MEMBERS, perturbed
from research.protocols import cup_types as ct
from research.protocols import outcome_check as oc
from research.protocols import pick_a_way as pw
from research.protocols import real_mug_chain as chain
from research.protocols import rim_grasp as rg
from research.protocols.real_mug import spare_core
from research.protocols.turn_advice_check import TRAY

OUT = Path("research/reports/20261231-pull-closer.json")
FINAL = 80, 2026123117                                 # far layouts, seed
BASE = 38.8                                            # mm from the arm's origin to the axis it turns about
FALLEN = 60                                            # degrees: past this the mug does not come back up
REACHED, TO = 385., 320.                               # mm from that axis: farther away it is pulled; how far it is pulled in
PULLS = [dict(pw.rim(p, a, 0, pw.GAP), up=20) for p in (30, 22) for a in (60, -60, 75, -75, 90, -90)]
TURNS = (0, 10, 20)                                    # degrees the arm may swing away from the tray while pulling


def away(pose):
    return math.hypot(pose[0] - BASE, pose[1])


def target(pose, turn=0):
    """Where the mug will stand: on the same line from the arm, or turned a little away from the tray."""
    a = math.atan2(pose[1], pose[0] - BASE) + math.radians(turn)
    return BASE + TO * math.cos(a), TO * math.sin(a), pose[2] + turn


def pull(way, seen, true, turn=0, physics=None, watch=None, trial=False):
    """Pull the mug that stands at `true`, planned for `seen` (mm, degrees). Returns dict(ok, why, pose, tilt, peak_n).
    `trial`: only a preview, so it ends as soon as it can no longer pass."""
    s = ct.session_for(oc.SMALL, true[2], {"body": way})
    task = dict(s.task, tray_xy_m=TRAY)
    task["cylinder"] = dict(task["cylinder"], initial_center_world_m=[true[0] / 1000, true[1] / 1000, task["cylinder"]["initial_center_world_m"][2]])
    goal, hop = target(seen, turn), way.get("hop", 15) / 1000
    fix = lambda a, b: rg.configure(dict(s.task, tray_xy_m=TRAY), seen[2], "body", dict(body=way, source_xy_m=[a[0] / 1000, a[1] / 1000], destination_xy_m=[b[0] / 1000, b[1] / 1000]), landing_shift=False)
    points = [tuple(p + (g - p) * f for p, g in zip(seen, goal)) for f in np.linspace(0, 1, 9)]
    first = fix(seen, points[1])
    low = first["grasp_site_world_m"][2]
    path = [fix(seen, p)["place_site_world_m"][:2] + [low + hop] for p in points]
    model, data = mug.scene(task["model"], dict(task, initial_qpos_rad=first["initial_qpos_rad"]), true[2])
    if physics:
        model = perturbed(model, *physics)
    body, opened = model.body("task_cylinder").id, way["open"]
    q, worst, peak, what = np.array(first["initial_qpos_rad"], float), 0., 0., ""
    up = lambda p, h=way["up"] / 1000: [p[0], p[1], p[2] + h]
    moves = [("over", up(first["grasp_site_world_m"]), opened, 3.), ("down", first["grasp_site_world_m"], opened, 2.), ("close", None, rg.CLOSE, 1.)]
    moves += [("lift", up(first["lift_site_world_m"][:2] + [low], hop), rg.CLOSE, 1.)] + [("pull", p, rg.CLOSE, .5) for p in path[1:]] + [("put down", path[-1][:2] + [low + .002], rg.CLOSE, 1.), ("let go", None, opened, 1.), ("up", up(path[-1], .045), opened, 2.), ("wait", None, opened, 1.)]

    def tilt():
        return math.degrees(math.acos(min(1., float(data.xmat[body].reshape(3, 3)[2, 2]))))

    def done(ok, why):
        a = data.xmat[body].reshape(3, 3)
        return dict(ok=ok, why=why, pose=(1000 * float(data.xpos[body][0]), 1000 * float(data.xpos[body][1]), math.degrees(math.atan2(a[1, 0], a[0, 0])) % 360), tilt=round(tilt(), 1), most_tilt=round(worst, 1), peak_n=round(peak, 1), what=what)

    ends, pulled = [], 0                                   # all places first: out of reach is known before anything moves
    for name, place, jaw, _ in moves:
        if place is not None:
            got = rg.solve(model, place, q, first["side_pose_ik"])
            if not got["converged"]:
                mujoco.mj_forward(model, data)
                return done(False, "far:" + name)
            q = np.array(got["qpos_rad"])
        ends.append(q.copy())
    for _ in range(int(1. / model.opt.timestep)):
        mujoco.mj_step(model, data)
    for (name, _, jaw, seconds), end in zip(moves, ends):
        end[5], start, steps = jaw, data.ctrl[:6].copy(), int(seconds / model.opt.timestep)
        for k in range(steps):
            f = (k + 1) / steps
            f = f if name == "pull" else f * f * (3 - 2 * f)
            data.ctrl[:] = start + f * (end - start)
            mujoco.mj_step(model, data)
            if k % 5 == 0:
                mujoco.mj_forward(model, data)
                force, pair = pressed(model, data, "handle" if way["kind"] == "bar" else "body")
                if force > peak:
                    peak, what = force, f"{pair} ({name})"
                worst = max(worst, tilt())
                if watch:
                    watch(model, data, name)
                if worst > FALLEN:
                    return done(False, "tipped:" + name)
                if trial and peak > oc.HARD_N:
                    return done(False, "hard")
        pulled += name == "pull"
        if trial and pulled == 3 and math.dist(data.xpos[body][:2], (true[0] / 1000, true[1] / 1000)) < .4 * math.dist(points[0][:2], points[3][:2]) / 1000:
            return done(False, "not moved")                # left behind: the rest of the way changes nothing
    end = done(True, "")
    why = "tipped:end" if end["tilt"] >= oc.TILT_DEG else "not moved" if away(end["pose"]) >= REACHED - 10 else "hard" if peak > oc.HARD_N else ""
    return dict(end, ok=not why, why=why)


def pressed(model, data, part):
    """Total force, N, where something touches that should not, and what it is. The held mug hangs askew, so its handle may brush the table:
    that is no failure by itself. What counts is how hard, and how the mug stands in the end (PD-20261231-36)."""
    pairs = {frozenset(map(str, row[:2])) for row in mug.contacts(model, data, part)["forbidden_penetrations"]}
    total, force = 0., np.zeros(6)
    for i, c in enumerate(data.contact if pairs else ()):
        g, h = int(c.geom1), int(c.geom2)
        if frozenset((model.geom(g).name or str(g), model.geom(h).name or str(h))) in pairs:
            mujoco.mj_contactForce(model, data, i, force)
            total += float(np.linalg.norm(force[:3]))
    return total, " / ".join(sorted(next(iter(pairs)))) if pairs else ""


def stands(way, pose, turn, d=(0, 0, 0), physics=None):
    return pull(way, pose, tuple(a + b for a, b in zip(pose, d)), turn, physics, trial=True)["ok"]


def by_the_handle(pose):
    """Ways to pinch the handle from above at a slant and drag the mug along the table. The wrist turns with the handle, or stays level."""
    rel = chain.signed(pose[2] - math.degrees(rg.pan((pose[0] / 1000, pose[1] / 1000))) - 180)       # 0: the handle points at the arm
    if abs(rel) > 75:
        return []                                                                                    # behind the mug or beside it, out of reach
    rolls = [q for q in dict.fromkeys((90, -90, round(90 + rel), round(-90 + rel), round(90 - rel), round(-90 - rel))) if abs(q) <= 150]
    return [dict(kind="bar", pitch=p, roll=q, around=round(rel), z=40, gap=pw.GAP, open=.6, up=40, hop=0) for p in (45, 60, 30) for q in rolls]


def choose(pose, each=map):
    """(way, turn) for pulling the mug seen at `pose` closer, or None. By its rim if possible; else by its handle, which forgives less when the
    look was off. It must work where it was seen and, as in pick_a_way, a little beside, there with half or 1.5 times the friction and half or
    twice the weight. With a process pool three candidates are checked at a time: same answer, sooner."""
    near = lambda w: abs(chain.signed(math.degrees(rg.pan((pose[0] / 1000, pose[1] / 1000))) + 180 - w["around"] - pose[2]))
    turns = [t for t in TURNS if ct.gap_mm(oc.SMALL, *target(pose, t)) >= 15]
    rims = [(w, t) for w in sorted(PULLS, key=lambda w: (-min(near(w), 60), PULLS.index(w))) for t in turns[:1] + turns[1:][-1:]]
    n, together = len(pw.COPIES), 1 if each is map else 3
    for options in (rims, [(w, t) for w in by_the_handle(pose) for t in turns[:1]]):
        works = (o for o, ok in zip(options, each(stands, [w for w, _ in options], repeat(pose), [t for _, t in options])) if ok)
        while group := list(islice(works, together)):
            passed = each(stands, [w for w, _ in group for _ in range(n)], repeat(pose), [t for _, t in group for _ in range(n)], pw.COPIES * len(group), [MEMBERS[i % 4] for i in range(n)] * len(group))
            if together == 1:
                if all(passed):
                    return group[0]
                continue
            passed = list(passed)
            for i, option in enumerate(group):
                if all(passed[i * n:i * n + n]):
                    return option
    return None


def both(job):
    """One layout from first look to last: take the mug at once, or pull it closer, look again and then take it. Nobody touches the mug.
    `steps`: how often the arm moved it; 0 = it said from the start that it cannot."""
    seed, true = job
    rng, begin, start, pulls, misses = random.Random(seed), time.time(), true, [], 0
    row, way = {}, None
    while True:
        pose = chain.seen(true, rng)
        way = pw.choose(pose)[0]
        if way:
            row = pw.run(way, pose, true)
            if pw.missed(row) and not misses:                 # closed on nothing: let go, look again, once
                misses, true = 1, row["pose"]
                continue
            break
        plan = choose(pose) if away(pose) > REACHED and len(pulls) < 2 else None
        if not plan:
            row = dict(good=False, reason="gave up, mug standing", peak_n=0.)          # only counted if the arm has touched the mug before
            break
        got = pull(plan[0], pose, true, plan[1])
        pulls.append(dict(way=plan[0], turn=plan[1], to=got["pose"], why=got["why"], peak_n=got["peak_n"], what=got["what"], most_tilt=got["most_tilt"]))
        true = got["pose"]
        if got["tilt"] >= oc.TILT_DEG:                         # lies on the table: nothing to look at again
            row = dict(good=False, reason="pull " + got["why"], peak_n=0.)
            break
    row = dict(row, peak_n=max([row["peak_n"], *(p["peak_n"] for p in pulls)]))
    steps = len(pulls) + misses + bool(way)
    return dict(row if steps else {}, steps=steps, way=way, pulls=pulls, misses=misses, true=start, level=chain.judge(chain.seen(start, random.Random(seed)))["go"], seconds=time.time() - begin)


def summary(rows):
    go = [r for r in rows if r["steps"]]
    near = [r for r in rows if away(r["true"]) <= REACHED]
    bad, hard = [r for r in go if not r["good"]], sum(r["peak_n"] > oc.HARD_N for r in go)
    return dict(layouts=len(rows), went_ahead=len(go), at_once=sum(not r["pulls"] for r in go), pulled_first=sum(bool(r["pulls"]) for r in go), missed_once=sum(r["misses"] for r in go), done=sum(r["good"] for r in go), level_way_alone=sum(r["level"] for r in rows),
                ended_badly=len(bad), hard=hard, bad_share=round(len(bad) / len(go), 3), hard_share=round(hard / len(go), 3), why=dict(Counter(r["reason"] for r in bad)),
                within_reach=dict(layouts=len(near), went_ahead=sum(bool(r["steps"]) for r in near), done=sum(bool(r["steps"]) and r["good"] for r in near)),
                cpu_seconds=round(sum(r["seconds"] for r in rows) / len(rows), 1), ways=dict(Counter("%d/%d/%d/%d" % tuple(r["way"][k] for k in ("pitch", "around", "roll", "gap")) for r in go if r["way"])))


if __name__ == "__main__":
    spare_core()
    final = sys.argv[1] == "final"
    begin, (count, seed) = time.time(), FINAL if final else map(int, sys.argv[2:4])
    jobs = [j for j in chain.starts(seed, 5 * count) if away(j[1]) > REACHED][:count]
    with ProcessPoolExecutor(17) as pool:
        rows = list(pool.map(both, sorted(jobs, key=lambda j: -away(j[1])), chunksize=1))
    out = summary(rows)
    print(json.dumps(out, ensure_ascii=False), "%.0f s" % (time.time() - begin))
    if final:
        out["passed"] = out["bad_share"] <= .05 and out["hard_share"] <= .10
        keep = ("true", "steps", "misses", "way", "pulls", "good", "reason", "off_mm", "tilt", "peak_n")
        runs = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
        assert str(seed) not in runs, "this run is done; it is not repeated"
        runs[str(seed)] = dict(error=chain.ERROR, **out, rows=[{k: r.get(k) for k in keep} for r in rows])
        OUT.write_text(json.dumps(runs, ensure_ascii=False) + "\n", encoding="utf-8")
    print(Counter(("handle" if p["way"]["kind"] == "bar" else "rim", p["why"] or "ok") for r in rows for p in r["pulls"]))
    for r in rows:
        if r["steps"] and not r["good"]:
            print([round(v) for v in r["true"]], r["steps"], {k: r.get(k) for k in ("reason", "off_mm", "tilt", "peak_n", "what")}, [(p["why"], [round(v) for v in p["to"]]) for p in r["pulls"]])
