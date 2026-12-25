"""Simulated demonstrations for a small action model (PD-20261225-30): the console's own planner on an otherwise empty table.

    python -m research.protocols.act_demos 3000 20261800      # layouts, seed

The tray stands up to TRAY_M off its usual place. With the tray at one spot (seed 20261700) the camera policy failed as soon as a
camera error of 1 to 5 mm made the tray appear elsewhere. Every layout is tried with both grasps from the true pose, and only runs that the console would call finished are kept. A row is
one tick of 0.1 s: joint angles, the joint command that holds one tick later, and the mug pose at the start. The two seconds in
which the mug settles are left out. The file goes to research/external, which git ignores; the seed makes it again.
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

TICK = 20  # Simulation steps of 5 ms.
TRAY = (.355, -.12)
TRAY_M = .012
OUT = Path(__file__).resolve().parents[2] / "research/external/act"
PARTS = ("杯身", "杯把")


def poses(count, seed):
    """The same ranges as every console check: mug centre in mm, handle heading in degrees, never overlapping the tray."""
    from research.protocols.turn_advice_check import gap_mm

    rng, rows = random.Random(seed), []
    while len(rows) < count:
        pose = (rng.uniform(320, 390), rng.uniform(-30, 30), rng.uniform(-20, 200) % 360)
        if gap_mm(*pose) > 0:
            rows.append(pose)
    return rows


def demo(job):
    from first_robots.mug_session import MugSession, Plan, TrayScene, placed

    (x, y, yaw), part, *rest = job
    tray = rest[0] if rest else TRAY
    s = MugSession(None, yaw, tray=TrayScene(tray), continuous_heading=True, staged=True, tolerant=True)
    _, report, trace = s.simulate(Plan(s.revision, yaw, "托盘", part, (x / 1000, y / 1000), tray, None, tray[0]))
    if not placed(report, part):
        return dict(pose=(x, y, yaw), part=part, reason=report["reason"])
    phase = trace["phase"]
    first, last = int(np.argmax(phase != "fixture_settle")), int(np.argmax(phase == "final_settle"))
    at = np.arange(first, last, TICK)
    return dict(pose=(x, y, yaw), part=part, tray=tray, reason=None, qpos=trace["qpos"][at].astype(np.float32),
                action=trace["ctrl"][np.minimum(at + TICK, last)].astype(np.float32), phase=phase[at])


if __name__ == "__main__":
    count, seed, begin = int(sys.argv[1]), int(sys.argv[2]), time.time()
    trays = np.random.default_rng(seed).uniform(-TRAY_M, TRAY_M, (count, 2)) + TRAY
    jobs = [(p, part, tuple(t.tolist())) for p, t in zip(poses(count, seed), trays) for part in PARTS]
    with ProcessPoolExecutor(20) as pool:
        got = list(pool.map(demo, jobs, chunksize=4))
    good = [g for g in got if g["reason"] is None]
    OUT.mkdir(parents=True, exist_ok=True)
    ends = np.cumsum([len(g["qpos"]) for g in good])
    np.savez(OUT / f"demos-{seed}.npz", qpos=np.concatenate([g["qpos"] for g in good]), action=np.concatenate([g["action"] for g in good]),
             ends=ends, pose=np.array([g["pose"] for g in good]), part=np.array([PARTS.index(g["part"]) for g in good]),
             tray=np.array([g["tray"] for g in good]))
    print(json.dumps(dict(layouts=count, kept={p: sum(g["part"] == p for g in good) for p in PARTS}, rows=int(ends[-1]),
                          ticks=[int(min(map(lambda g: len(g["qpos"]), good))), int(max(map(lambda g: len(g["qpos"]), good)))],
                          layouts_with_none=count - len({g["pose"] for g in good}), seconds=round(time.time() - begin)), ensure_ascii=False))
