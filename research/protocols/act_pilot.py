"""Tries while building act_model, on throwaway layouts. Nothing here is a result.

    python -m research.protocols.act_pilot replay demos-5          # recorded commands through rollout(): must all finish
    python -m research.protocols.act_pilot table NAME 80 7         # policy on an empty table with exact poses, next to the planner
    python -m research.protocols.act_pilot gap NAME 60 13          # why a preview and the real run end differently
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time

import numpy as np

from research.protocols import act_demos as ad, act_model as am


def replay(job):
    pose, part, actions = job
    clock = iter(range(0, am.TICKS + am.CHUNK, am.CHUNK))

    def act(_q, _row, _seen=None):
        at = next(clock)
        return actions[np.minimum(np.arange(at, at + am.CHUNK), len(actions) - 1)]

    xy = (pose[0] / 1000, pose[1] / 1000)
    r = am.rollout(act, (xy, pose[2]), ad.PARTS[part], (xy, pose[2]))
    return r["reason"], r["contact"], r["tick"]


def table(job):
    name, pose, part = job
    xy, begin = (pose[0] / 1000, pose[1] / 1000), time.perf_counter()
    r = am.rollout(am.policy(name), (xy, pose[2]), part, (xy, pose[2]))
    s = time.perf_counter() - begin
    return dict(pose=pose, part=part, ok=r["ok"], reason=r["reason"], contact=r["contact"], tick=r["tick"], s=round(s, 2), planner=ad.demo((pose, part))["reason"] is None)


def gap(job):
    """Verdict of the real run, and of runs that differ from it in one thing only; `preview` differs in all of them."""
    import random

    from first_robots import mug_things
    from research.protocols import act_check as ac, clutter as c, depth_noise as dn

    name, row, part = job
    act, things = am.policy(name), c.draw_things(random.Random(row["seed"]), row["count"], row["pose"])
    calibration = dn.draw_calibration(np.random.default_rng([row["seed"], 0]), .002, .2)
    paint, shift = np.random.default_rng([row["seed"], 99]), [(-o, -t) for o, t in calibration]
    colours, true = [paint.uniform(.05, .95, 3).tolist() for _ in things], ((row["pose"][0] / 1000, row["pose"][1] / 1000), row["pose"][2])
    try:
        seen = ac.view(row, row["pose"], things, calibration, 0)
    except ValueError:
        return None
    solids, told = mug_things.columns(seen["things"])[0], (tuple(seen["center_xy_m"]), seen["yaw"])
    go = lambda world, boxes, **k: am.rollout(act, told, part, world, tuple(boxes), **k)["ok"]
    return dict(real=go(true, things, colours=colours, shift=shift), same_colour=go(true, things, shift=shift), cameras_right=go(true, things, colours=colours),
                columns=go(true, solids, shift=shift), mug_as_seen=go(told, things, colours=colours, shift=shift), empty=go(true, (), shift=shift),
                preview=go(told, solids, tray=seen["tray_xy_m"]))


if __name__ == "__main__":
    begin = time.time()
    if sys.argv[1] == "replay":
        d = np.load(ad.OUT / f"{sys.argv[2]}.npz")
        jobs = [(d["pose"][k], int(d["part"][k]), d["action"][(d["ends"][k - 1] if k else 0):d["ends"][k]]) for k in range(min(60, len(d["ends"])))]
        with ProcessPoolExecutor(12) as pool:
            print(Counter((r[0], tuple(r[1]), r[2]) for r in pool.map(replay, jobs)))
    elif sys.argv[1] == "gap":
        from research.protocols.clutter_check import layouts

        with ProcessPoolExecutor(14) as pool:
            got = [g for g in pool.map(gap, [(sys.argv[2], r, p) for r in layouts(int(sys.argv[3]), int(sys.argv[4])) for p in ad.PARTS]) if g]
        print(len(got), "runs, real finished", sum(g["real"] for g in got))
        for k in list(got[0])[1:]:
            print(f"{k:14} says yes {sum(g[k] for g in got):3}, of these really fails {sum(g[k] and not g['real'] for g in got):3}, says no but would work {sum(g['real'] and not g[k] for g in got):3}")
    else:
        jobs = [(sys.argv[2], p, part) for p in ad.poses(int(sys.argv[3]), int(sys.argv[4])) for part in ad.PARTS]
        with ProcessPoolExecutor(12) as pool:
            got = list(pool.map(table, jobs))
        for part in ad.PARTS:
            mine = [g for g in got if g["part"] == part]
            print(part, "policy/planner", dict(Counter((g["ok"], g["planner"]) for g in mine)), "median s", np.median([g["s"] for g in mine]))
            print("  lost to", Counter((g["reason"], g["tick"] // 20, tuple(c for c in g["contact"][:2])) for g in mine if g["planner"] and not g["ok"]).most_common(8))
    print(round(time.time() - begin), "s")
