"""The arm chooses how to take the mug: many ways, tried in simulation from the pose the camera saw, the first that also survives being wrong.

Sampling ways and keeping those that survive in physics is common (ACRONYM, Eppner et al. 2021, arXiv 2011.09584), and so is asking whether
one still works when the pose is off (Kim et al. 2012; Mahler et al. 2017, Dex-Net 2.0). Both are used here as they are, not as something new.

Order of trying: the farther the pinched place of the rim is from the handle the sooner. A way goes ahead when its strict preview passes and
all of COPIES end well: the same plan with the mug a little elsewhere, 1.5 times the usual error along each axis.
Test written before its run, pass mark PD-20261231-36: at most 5 % of the go-aheads end badly, at most 10 % press harder than 10 N; how many
can be done at once is only reported, beside the level way alone on the same layouts. 200 new layouts, seed 2026123115: the mug anywhere on
the paper, handle any way, the program 3.3 mm per axis and 7 degrees wrong, nobody moves anything. Pilots before it, not the test: seeds 1-3,
126 layouts; the last one, with the short list, went ahead in 40 of 54 (level way 6) and ended badly once.
`python -m research.protocols.pick_a_way pilot COUNT SEED` or `... final`
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import sys
import time

from research.protocols import cup_types as ct
from research.protocols import outcome_check as oc
from research.protocols import real_mug_chain as chain
from research.protocols import rim_grasp as rg
from research.protocols.real_mug import spare_core
from research.protocols.turn_advice_check import TRAY

OUT = Path("research/reports/20261231-pick-a-way.json")
FINAL = 200, 2026123115
OFF = 1.5
COPIES = [(OFF * chain.ERROR[0], 0, 0), (-OFF * chain.ERROR[0], 0, 0), (0, OFF * chain.ERROR[0], 0), (0, -OFF * chain.ERROR[0], 0), (0, 0, OFF * chain.ERROR[1]), (0, 0, -OFF * chain.ERROR[1])]


def rim(pitch, around, flip, gap):
    return dict(kind="rim", pitch=pitch, around=around, roll=chain.signed(180 * flip - around), depth=15, gap=gap, open=.5, up=30)


# Slant, place on the rim, jaws turned over, gap. 104 were tried on 20 development layouts (seed 11): 18 had at least one that works, the
# level way 3. Eleven of them, picked one after the other so that every layout keeps several, do the same; two steep ones added for near places.
WAYS = [rim(*w) for w in ((45, -60, 0, 6), (45, 60, 0, 10), (35, -90, 0, 6), (35, 90, 1, 6), (45, -60, 1, 10), (45, 60, 0, 6), (25, 0, 0, 10), (35, 90, 1, 10),
                          (35, -90, 0, 10), (35, 60, 0, 6), (45, 90, 1, 6), (60, 0, 0, 10), (60, -30, 0, 6))]


def ordered(pose):
    """The rim ways, those that pinch far from the handle first."""
    reach = math.degrees(rg.pan((pose[0] / 1000, pose[1] / 1000)))
    return sorted(WAYS, key=lambda w: (-min(abs(chain.signed(reach + 180 - w["around"] - pose[2])), 100), WAYS.index(w)))


def plan_for(way, pose):
    from first_robots.mug_session import Plan

    return Plan(0, pose[2] % 360, "托盘", "杯身", (pose[0] / 1000, pose[1] / 1000), TRAY, None, TRAY[0])


def previews(way, pose):
    from first_robots.mug_session import placed

    s, plan = ct.session_for(oc.SMALL, pose[2], {"body": way}), plan_for(way, pose)
    return placed(s.simulate(plan)[1], plan.part)


def run(way, pose, true):
    aim = rg.landing((pose[0] / 1000, pose[1] / 1000), TRAY, pose[2]) if "kind" in way else None
    return oc.ending(ct.session_for(oc.SMALL, true[2], {"body": way}), plan_for(way, pose), true, aim=aim)


def choose(pose, ways=None):
    """(way or None, how many were previewed, how many copies were run). `pose` is what the camera saw, arm frame, mm and degrees."""
    looked = copies = 0
    if ct.gap_mm(oc.SMALL, *pose) <= 2:
        return None, 0, 0
    for way in ordered(pose) if ways is None else ways:
        looked += 1
        if not previews(way, pose):
            continue
        for d in COPIES:
            copies += 1
            row = run(way, pose, tuple(a + b for a, b in zip(pose, d)))
            if not row["good"] or row["peak_n"] > oc.HARD_N:
                break
        else:
            return way, looked, copies
    return None, looked, copies


def one(job):
    seed, true = job
    pose, begin = chain.seen(true, random.Random(seed)), time.time()
    way, looked, copies = choose(pose)
    row = run(way, pose, true) if way else {}
    level = chain.judge(pose)["go"]
    return dict(row, true=true, way=way, looked=looked, copies=copies, level=level, seconds=time.time() - begin)


def summary(rows):
    go = [r for r in rows if r["way"]]
    bad, hard = sum(not r["good"] for r in go), sum(r["peak_n"] > oc.HARD_N for r in go)
    return dict(layouts=len(rows), went_ahead=len(go), level_way_alone=sum(r["level"] for r in rows), ended_badly=bad, hard=hard, bad_share=round(bad / len(go), 3), hard_share=round(hard / len(go), 3),
                why=dict(Counter(r["reason"] for r in go if not r["good"])), previews=round(sum(r["looked"] for r in rows) / len(rows), 1), copies=round(sum(r["copies"] for r in rows) / len(rows), 1),
                cpu_seconds=round(sum(r["seconds"] for r in rows) / len(rows), 1), ways=dict(Counter("%d/%d/%d/%d" % tuple(r["way"][k] for k in ("pitch", "around", "roll", "gap")) for r in go)))


if __name__ == "__main__":
    spare_core()
    final = sys.argv[1] == "final"
    begin, (count, seed) = time.time(), FINAL if final else map(int, sys.argv[2:4])
    with ProcessPoolExecutor(18) as pool:
        rows = list(pool.map(one, sorted(chain.starts(seed, count), key=lambda j: -j[1][0]), chunksize=1))      # the far ones take longest: first
    out = summary(rows)
    print(json.dumps(out, ensure_ascii=False), "%.0f s" % (time.time() - begin))
    if final:
        out["passed"] = out["bad_share"] <= .05 and out["hard_share"] <= .10
        OUT.write_text(json.dumps(dict(seed=seed, error=chain.ERROR, **out, rows=[{k: r.get(k) for k in ("true", "way", "level", "good", "reason", "off_mm", "tilt", "peak_n")} for r in rows]), ensure_ascii=False) + "\n", encoding="utf-8")
    for r in rows:
        if not r["way"] or not r["good"]:
            print([round(v) for v in r["true"]], r["way"] and (r["way"]["pitch"], r["way"]["around"], r["way"]["roll"]), {k: r.get(k) for k in ("reason", "off_mm", "tilt", "peak_n", "what", "looked", "copies")})
