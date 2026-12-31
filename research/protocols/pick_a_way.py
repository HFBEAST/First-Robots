"""The arm chooses how to take the mug: many ways, tried in simulation from the pose the camera saw, the first that also survives being wrong.

Sampling ways and keeping those that survive in physics is common (ACRONYM, Eppner et al. 2021, arXiv 2011.09584), and so is asking whether
one still works when the pose is off (Kim et al. 2012; Mahler et al. 2017, Dex-Net 2.0). Both are used here as they are, not as something new.

Order of trying: the farther the pinched place of the rim is from the handle the sooner. A way goes ahead when its strict preview passes and
all of COPIES end well: the same plan with the mug a little elsewhere, 1.5 times the usual error along each axis.
The test, with the mug pulled closer first where that is needed, is in pull_closer.py.
`python -m research.protocols.pick_a_way COUNT SEED` for a look at this step alone.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
import math
import random
import sys
import time

from first_robots import held_prediction
from research.protocols import cup_types as ct
from research.protocols import outcome_check as oc
from research.protocols import real_mug_chain as chain
from research.protocols import rim_grasp as rg
from research.protocols.real_mug import spare_core
from research.protocols.turn_advice_check import TRAY

PREDICT = held_prediction.predict
ROOM_MM = 22                               # a good end may be 30 mm off; what is only tried must stay well inside that
OFF = 1.5
COPIES = [(OFF * chain.ERROR[0], 0, 0), (-OFF * chain.ERROR[0], 0, 0), (0, OFF * chain.ERROR[0], 0), (0, -OFF * chain.ERROR[0], 0), (0, 0, OFF * chain.ERROR[1]), (0, 0, -OFF * chain.ERROR[1])]


def rim(pitch, around, flip, gap):
    return dict(kind="rim", pitch=pitch, around=around, roll=chain.signed(180 * flip - around), depth=15, gap=gap, open=.5, up=30)


# Slant, place on the rim, jaws turned over. 104 were tried on 20 development layouts (seed 11): 18 had at least one that works, the level
# way 3. These cover the same layouts several times over. GAP is the room beside the fixed jaw: with 6 mm it came down on the rim itself when
# the look was more than 4 mm wrong, and closed on nothing (first formal run: 7 of 45 bad with 6 mm, 3 of 117 with 10 mm; five of those
# errors were tried again with 12 mm and all held). (35, -90) is left out: the mug hangs sideways and came to lean on the tray's wall in 2 of 13.
GAP = 12
WAYS = [rim(*w, GAP) for w in ((45, 60, 0), (45, -60, 0), (45, -60, 1), (35, 60, 0), (45, 90, 1), (35, 90, 1), (45, -90, 0), (45, -30, 0), (25, 0, 0), (60, 0, 0), (60, -30, 0))]


def ordered(pose):
    """The rim ways, those that pinch far from the handle first."""
    reach = math.degrees(rg.pan((pose[0] / 1000, pose[1] / 1000)))
    return sorted(WAYS, key=lambda w: (-min(abs(chain.signed(reach + 180 - w["around"] - pose[2])), 100), WAYS.index(w)))


def foresight(*args):
    """While moving for real nobody tells the arm how the mug will swing; it looks ahead only when it previews."""
    return PREDICT(*args) if oc.BUMPS is None else None


def session(way, yaw):
    """The usual check keeps the mug still while the arm moves away with it, so a handle beside the jaws counts as hit. Here the mug moves
    along, also with half or 1.5 times the friction and half or twice the weight: the product's own optional check (held_prediction)."""
    held_prediction.predict = foresight
    s = ct.session_for(oc.SMALL, yaw, {"body": way})
    s.task["held_check"] = True
    return s


def plan_for(way, pose):
    from first_robots.mug_session import Plan

    return Plan(0, pose[2] % 360, "托盘", "杯身", (pose[0] / 1000, pose[1] / 1000), TRAY, None, TRAY[0])


def previews(way, pose):
    from first_robots.mug_session import placed

    s, plan = session(way, pose[2]), plan_for(way, pose)
    return placed(s.simulate(plan)[1], plan.part)


def missed(row):
    """The jaws closed on nothing and the mug still stands: something the arm itself can notice."""
    return row["reason"] == "no_opposed_jaw_contact:close" and row["tilt"] < oc.TILT_DEG


def run(way, pose, true, watch=None):
    aim = rg.landing((pose[0] / 1000, pose[1] / 1000), TRAY, pose[2]) if "kind" in way else None
    return oc.ending(session(way, true[2]), plan_for(way, pose), true, watch, aim=aim)


def copy_ends_well(way, pose, d):
    row = run(way, pose, tuple(a + b for a, b in zip(pose, d)))
    return row["good"] and row["peak_n"] <= oc.HARD_N and row["off_mm"] <= ROOM_MM


def choose(pose, each=map):
    """(way or None, how many were previewed, how many were tried a little beside). `pose` is what the camera saw, arm frame, mm and degrees.
    `each` may be a process pool's map: the answer is the same, only sooner."""
    looked = beside = 0
    if ct.gap_mm(oc.SMALL, *pose) <= 2:
        return None, 0, 0
    ways = ordered(pose)
    for way, passed in zip(ways, each(previews, ways, repeat(pose))):
        looked += 1
        if passed:
            beside += 1
            if all(each(copy_ends_well, repeat(way), repeat(pose), COPIES)):
                return way, looked, beside
    return None, looked, beside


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
                why=dict(Counter(r["reason"] for r in go if not r["good"])), previews=round(sum(r["looked"] for r in rows) / len(rows), 1), tried_beside=round(sum(r["copies"] for r in rows) / len(rows), 1),
                cpu_seconds=round(sum(r["seconds"] for r in rows) / len(rows), 1), ways=dict(Counter("%d/%d/%d/%d" % tuple(r["way"][k] for k in ("pitch", "around", "roll", "gap")) for r in go)))


if __name__ == "__main__":
    spare_core()
    begin, (count, seed) = time.time(), map(int, sys.argv[1:3])
    with ProcessPoolExecutor(18) as pool:
        rows = list(pool.map(one, sorted(chain.starts(seed, count), key=lambda j: -j[1][0]), chunksize=1))      # the far ones take longest: first
    print(json.dumps(summary(rows), ensure_ascii=False), "%.0f s" % (time.time() - begin))
    for r in rows:
        if not r["way"] or not r["good"]:
            print([round(v) for v in r["true"]], r["way"] and (r["way"]["pitch"], r["way"]["around"], r["way"]["roll"]), {k: r.get(k) for k in ("reason", "off_mm", "tilt", "peak_n", "what", "looked", "copies")})
