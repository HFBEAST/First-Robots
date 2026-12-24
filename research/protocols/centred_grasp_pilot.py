"""Pilot, not evidence: which shift of the fixed grasp points survives most scene copies? Layouts are used nowhere else."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import random
import sys

import numpy as np

from research.protocols.trust_ready import OUT, trial_in

SEED, PER_PART, COPIES = 20261229, 16, 8
SHIFTS = {"杯身": [(0, 0), (0, 2), (0, 4), (0, 6), (2, 4), (2, 2), (4, 4), (4, 2), (3, 5), (4, 6)], "杯把": [(0, 0), (0, 4), (0, 8), (-2, 4), (-2, 8), (-2, 0), (0, 6), (2, 6), (2, 8)]}  # mm added to xy_offset_m


def run(job):
    from first_robots.mug_session import MugSession, TrayScene
    from research.protocols.turn_advice_check import TRAY

    part, shift, x, y, yaw, bank = job
    session = MugSession(None, yaw, tray=TrayScene(TRAY), continuous_heading=True, staged=True)
    style = session.config["fixture"][{"杯身": "body", "杯把": "handle"}[part]]
    style["xy_offset_m"] = [o + s / 1000 for o, s in zip(style["xy_offset_m"], shift)]
    xy, spot = np.array([x, y]) / 1000, np.array(TRAY)
    view = dict(observation=dict(tray=dict(center_xy_m=list(TRAY), tile=None, landing_x_m=[TRAY[0]])))
    plan, _ = session._candidate(view, yaw, tuple(xy.tolist()), "托盘", part)
    if not plan:
        return part, shift, False, 0
    return part, shift, True, sum(trial_in(session, plan, xy - e[:2] / 1000, yaw - e[2], spot - e[3:] / 1000)[0] for e in bank)


if __name__ == "__main__":
    from research.protocols.turn_advice_check import gap_mm

    bank = np.array(json.loads(OUT.read_text(encoding="utf-8"))["bank"]["ordinary"])
    rng, pick, jobs = random.Random(SEED), np.random.default_rng(SEED), []
    for part, (low, high) in {"杯身": (-20, 75), "杯把": (140, 200)}.items():
        spots = []
        while len(spots) < PER_PART:
            x, y, yaw = rng.uniform(320, 390), rng.uniform(-30, 30), rng.uniform(low, high) % 360
            if gap_mm(x, y, yaw) > 4:
                spots.append((x, y, yaw, bank[pick.choice(len(bank), COPIES, replace=False)]))
        jobs += [(part, shift, *s) for shift in SHIFTS[part][6 * ("--more" in sys.argv):] for s in spots]
    got = defaultdict(list)
    with ProcessPoolExecutor(20) as pool:
        for part, shift, planned, passed in pool.map(run, jobs):
            got[part, shift].append((planned, passed))
    for (part, shift), v in got.items():
        print("body" if part == "杯身" else "handle", shift, "planned", sum(p for p, _ in v), "of", len(v), "| copies passed when planned", round(sum(n for _, n in v) / max(1, COPIES * sum(p for p, _ in v)), 3), "| over all", round(sum(n for _, n in v) / COPIES / len(v), 3))
