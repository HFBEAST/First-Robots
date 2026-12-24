"""Pilot, not evidence. Part 1 (--see): pose error of the noise-aware fit under camera noise and camera placement error.
Part 2 (default): plan on that estimate with the console's own preview, run in the true scene, count failures."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys

import numpy as np

SEED, COUNT, WORKERS = 20261227, 56, 14
CASES = [(1, 0, 0), (1, .001, .1), (1, .002, .2), (1, .004, .4)]  # noise level, camera shift m, tilt deg
FRAMES = 3
OUT = Path(__file__).resolve().parents[2] / "research/reports/20261224-depth-noise-pilot.json"


def run(job):
    from first_robots import mug_vision
    from first_robots.mug_session import MugSession, TrayScene, placed
    from research.protocols import depth_noise as dn
    from research.protocols.turn_advice_check import TRAY

    k, x, y, yaw, act = job
    xy = [x / 1000, y / 1000]
    session = MugSession(None, yaw, tray=TrayScene(TRAY), continuous_heading=True, staged=True)
    session.config["fixture"]["source_xy_m"] = xy
    pairs = mug_vision.capture_mug_depth(dict(session.task, tray_xy_m=TRAY, tile=None), xy, yaw)
    row = dict(cup_mm=[x, y], yaw_deg=yaw, cases=[])
    for c, (level, shift, tilt) in enumerate(CASES):
        rng = np.random.default_rng([SEED, k, c])
        shots = dn.shoot(pairs, rng, level, FRAMES, dn.draw_calibration(rng, shift, tilt) if shift else None)
        try:
            seen = dn.look(shots)
        except ValueError as e:
            row["cases"].append(dict(refused=str(e)))
            continue
        spot = seen["tray"]["center_xy_m"]
        out = dict(mug=dn.error(seen, xy, yaw), tray=[round(1000 * (a - b), 3) for a, b in zip(spot, TRAY)],
                   apart=seen["cameras_apart"], residual_mm=round(1000 * seen["mean_residual_m"], 3))
        if act:
            view = dict(observation=dict(tray=dict(center_xy_m=spot, tile=None, landing_x_m=[spot[0]])))
            for part in ("杯把", "杯身"):
                plan, _ = session._candidate(view, seen["yaw"], tuple(seen["center_xy_m"]), "托盘", part)
                if plan:
                    report = session.simulate(plan, execute=True)[1]
                    out.update(part=part, done=bool(placed(report, part)), reason=report["reason"])
                    break
        row["cases"].append(out)
    return row


if __name__ == "__main__":
    from research.protocols.turn_advice_check import gap_mm

    see = "--see" in sys.argv
    rng, jobs = random.Random(SEED), []
    while len(jobs) < COUNT:
        x, y, yaw = round(rng.uniform(320, 390), 1), round(rng.uniform(-30, 30), 1), round(rng.uniform(-20, 200) % 360, 1)
        if gap_mm(x, y, yaw) > 0:
            jobs.append((len(jobs), x, y, yaw, not see))
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(run, jobs))
    if not see:
        OUT.write_text(json.dumps(dict(seed=SEED, frames=FRAMES, cases=CASES, rows=rows), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    for c, case in enumerate(CASES):
        got = [r["cases"][c] for r in rows]
        fine = [g for g in got if "mug" in g]
        print("noise %s shift %s m tilt %s deg" % case, "| seen", len(fine), "refused", dict(Counter(g["refused"] for g in got if "refused" in g)))
        for name in ("mug", "tray", "apart"):
            e = np.array([g[name] for g in fine])
            print("  ", name, "mean", e.mean(0).round(2), "sd", e.std(0).round(2), "max", np.abs(e).max(0).round(2))
        print("   residual mm", np.percentile([g["residual_mm"] for g in fine], [0, 50, 100]).round(2))
        ready = [g for g in fine if "done" in g]
        if ready:
            print("   ready", len(ready), "finished", sum(g["done"] for g in ready), dict(Counter(g["reason"] for g in ready if not g["done"])))
