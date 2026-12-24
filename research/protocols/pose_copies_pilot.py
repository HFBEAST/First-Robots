"""Pilot, not evidence: time each step and see whether re-running one plan in shifted copies of the scene spots failures."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np

from research.protocols.depth_noise_pilot import OUT, SEED

COPIES = 8


def trial_in(session, plan, xy, yaw, tray_xy):
    """Run a fixed plan in a scene whose true poses are the given ones."""
    from first_robots.mug_session import placed

    session.config["fixture"]["source_xy_m"], session.yaw, session.tray.xy_m = list(xy), yaw % 360, tuple(tray_xy)
    report = session.simulate(plan, execute=True)[1]
    return bool(placed(report, plan.part)), report["reason"]


def run(job):
    from first_robots.mug_session import MugSession, TrayScene
    from research.protocols.turn_advice_check import TRAY

    k, row, case, bank = job
    c = row["cases"][case]
    xy, yaw = np.array(row["cup_mm"]) / 1000, row["yaw_deg"]
    seen_xy, seen_yaw = xy + np.array(c["mug"][:2]) / 1000, (yaw + c["mug"][2]) % 360
    seen_tray = np.array(TRAY) + np.array(c["tray"]) / 1000
    session = MugSession(None, yaw, tray=TrayScene(TRAY), continuous_heading=True, staged=True)
    view = dict(observation=dict(tray=dict(center_xy_m=seen_tray.tolist(), tile=None, landing_x_m=[float(seen_tray[0])])))
    rng, out, begin = np.random.default_rng([SEED, k, case, 9]), [], time.perf_counter()
    for part in ("杯把", "杯身"):
        plan, _ = session._candidate(view, seen_yaw, tuple(seen_xy.tolist()), "托盘", part)
        if not plan:
            continue
        truth = trial_in(session, plan, xy, yaw, TRAY)
        copies = []
        for e in rng.choice(bank, COPIES, replace=False):  # The true pose is the estimate minus the error.
            copies.append(trial_in(session, plan, seen_xy - e[:2] / 1000, seen_yaw - e[2], seen_tray - e[3:] / 1000))
        out.append(dict(part=part, truth=truth, passed=sum(ok for ok, _ in copies), of=COPIES, reasons=[r for ok, r in copies if not ok]))
    return dict(k=k, case=case, plans=out, seconds=time.perf_counter() - begin)


if __name__ == "__main__":
    rows = json.loads(OUT.read_text(encoding="utf-8"))["rows"]
    for case in map(int, sys.argv[1:] or (1, 2)):
        bank = np.array([[*r["cases"][case]["mug"], *r["cases"][case]["tray"]] for r in rows if "mug" in r["cases"][case]])
        with ProcessPoolExecutor(14) as pool:
            got = list(pool.map(run, [(k, r, case, np.delete(bank, k, 0)) for k, r in enumerate(rows)]))
        plans = [p for g in got for p in g["plans"]]
        print("case", case, "plans", len(plans), "true ok", sum(p["truth"][0] for p in plans), "cpu s", round(sum(g["seconds"] for g in got)))
        for n in range(COPIES + 1):
            hit = [p for p in plans if p["passed"] == n]
            if hit:
                print("  copies passed", n, "-> plans", len(hit), "true ok", sum(p["truth"][0] for p in hit), [p["part"] + p["truth"][1] for p in hit if not p["truth"][0]] if n > 5 else "")
