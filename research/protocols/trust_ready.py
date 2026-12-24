"""Round 1: when the cameras are slightly misplaced, can the robot's "ready" still be trusted?

Written before the run, after two pilots with other seeds (depth_noise_pilot, pose_copies_pilot).

Scene: one mug, empty tray, both parts allowed, mug clear of the tray, heading -20 to 200 degrees. Every layout gets its own
camera error, drawn per camera: `careful` 1 mm and 0.1 degrees, `ordinary` 2 mm and 0.2 degrees per axis (standard deviation).
Depth noise as in depth_noise.py, median of 3 pictures. The robot knows the typical size of the error, not its value.

Two ways to say "ready", on the same estimate:
  now     the console rule: first part whose single preview passes
  copies  run each previewed plan again in 16 copies of the scene, shifted by errors recorded on 80 separate layouts.
          Take the part that passes most copies. Say "ready" only from a minimum count, chosen on the calibration layouts.
The copies follow Kim et al. 2012 and arXiv 2609.13235. The minimum count follows Geifman and El-Yaniv 2017 and Learn then
Test (arXiv 2110.01052): from 16 downwards, keep going while the one-sided 90 % Clopper-Pearson bound on the share of
"ready" runs that fail stays at or below 10 %. Counts reached by fewer than 22 layouts are passed over, since even no
failure could not show 10 % there; that looks at the scores only, never at the outcomes, so the bound still holds. If the
first count with enough layouts misses, this error level gets no "ready" promise.

Pass, per error level, on the test layouts:
  1 a minimum count exists
  2 at most 10 % of "ready" runs fail
  3 at least half of the runs that finish under `now` are kept
Expected: careful, now 10-20 % failures, copies at most 6 %, 55-75 % kept. Ordinary, now 20-30 %, count missing or under half kept.
A failure is any run that does not end with the mug placed, including runs the robot stops by itself.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from math import comb
from pathlib import Path
import random
import sys
import time

import numpy as np

SEED, WORKERS = 20261228, 20
LEVELS = {"careful": (.001, .1), "ordinary": (.002, .2)}
SETS = {"bank": 80, "calibration": 200, "test": 150}
FRAMES, COPIES, GIVE_UP = 3, 16, 5  # Stop a plan's copies after five failures: no rule here accepts it.
RISK, DOUBT = .10, .10  # Fixed before the run.
OUT = Path(__file__).resolve().parents[2] / "research/reports/20261224-trust-ready.json"


def trial_in(session, plan, xy, yaw, tray_xy):
    """Run a fixed plan in a scene whose true poses are the given ones."""
    from first_robots.mug_session import placed

    session.config["fixture"]["source_xy_m"], session.yaw, session.tray.xy_m = [float(v) for v in xy], float(yaw) % 360, tuple(map(float, tray_xy))
    report = session.simulate(plan, execute=True)[1]
    return bool(placed(report, plan.part)), report["reason"]


def observe(row, level):
    """Estimate from noisy, misplaced cameras. Returns the look result and its true error (mug x, y, heading, tray x, y)."""
    from first_robots import mug_vision
    from research.protocols import depth_noise as dn
    from research.protocols.turn_advice_check import TRAY

    xy, yaw = np.array(row["cup_mm"]) / 1000, row["yaw_deg"]
    task = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
    pairs = mug_vision.capture_mug_depth(dict(task, tray_xy_m=TRAY, tile=None), xy.tolist(), yaw)
    rng = np.random.default_rng([SEED, row["seed"], list(LEVELS).index(level)])
    seen = dn.look(dn.shoot(pairs, rng, 1., FRAMES, dn.draw_calibration(rng, *LEVELS[level])))
    spot = np.array(seen["tray"]["center_xy_m"])
    return seen, [*dn.error(seen, xy, yaw), *(1000 * (spot - TRAY)).round(3).tolist()]


def score(session, plan, seen, bank, rng):
    """How many of the copies the plan survives. The true pose would be the estimate minus the error."""
    xy, spot, passed, reasons = np.array(seen["center_xy_m"]), np.array(seen["tray"]["center_xy_m"]), 0, []
    for e in bank[rng.choice(len(bank), COPIES, replace=False)]:
        ok, reason = trial_in(session, plan, xy - e[:2] / 1000, seen["yaw"] - e[2], spot - e[3:] / 1000)
        passed += ok
        reasons += [] if ok else [reason]
        if len(reasons) >= GIVE_UP:
            break
    return passed, reasons


def look_only(job):
    row, level = job
    try:
        return observe(row, level)[1]
    except ValueError:
        return None


def run(job):
    from first_robots.mug_session import MugSession, TrayScene
    from research.protocols.turn_advice_check import TRAY

    row, level, bank = job
    begin, out = time.perf_counter(), dict(row, level=level, plans=[])
    try:
        seen, out["error"] = observe(row, level)
    except ValueError as e:
        return dict(out, refused=str(e))
    out["apart"], out["residual_mm"] = seen["cameras_apart"], round(1000 * seen["mean_residual_m"], 3)
    session = MugSession(None, row["yaw_deg"], tray=TrayScene(TRAY), continuous_heading=True, staged=True)
    spot = seen["tray"]["center_xy_m"]
    view = dict(observation=dict(tray=dict(center_xy_m=spot, tile=None, landing_x_m=[spot[0]])))
    for k, part in enumerate(("杯把", "杯身")):
        plan, _ = session._candidate(view, seen["yaw"], tuple(seen["center_xy_m"]), "托盘", part)
        if plan:
            passed, reasons = score(session, plan, seen, bank, np.random.default_rng([SEED, row["seed"], 7 + k]))
            done, reason = trial_in(session, plan, np.array(row["cup_mm"]) / 1000, row["yaw_deg"], TRAY)
            out["plans"].append(dict(part=part, passed=passed, copy_failures=reasons, done=done, reason=reason))
    return dict(out, seconds=round(time.perf_counter() - begin, 2))


def layouts(name):
    from research.protocols.turn_advice_check import gap_mm

    k = list(SETS).index(name)
    rng, rows = random.Random(SEED + k), []
    while len(rows) < SETS[name]:
        x, y, yaw = round(rng.uniform(320, 390), 1), round(rng.uniform(-30, 30), 1), round(rng.uniform(-20, 200) % 360, 1)
        if gap_mm(x, y, yaw) > 0:
            rows.append(dict(seed=1000 * k + len(rows), cup_mm=[x, y], yaw_deg=yaw))
    return rows


def upper(failures, runs, doubt=DOUBT):
    """One-sided Clopper-Pearson upper bound on a failure share."""
    if runs == 0 or failures >= runs:
        return 1.
    low, high = failures / runs, 1.
    for _ in range(60):
        p = (low + high) / 2
        tail = sum(comb(runs, i) * p ** i * (1 - p) ** (runs - i) for i in range(failures + 1))
        low, high = (p, high) if tail > doubt else (low, p)
    return high


def ready(rows, least=None):
    """The plan each layout would run: first previewed part, or the one surviving most copies if that is enough."""
    if least is None:
        return [r["plans"][0] for r in rows if r["plans"]]
    best = [max(r["plans"], key=lambda p: p["passed"]) for r in rows if r["plans"]]  # A tie keeps the handle.
    return [p for p in best if p["passed"] >= least]


def tally(plans):
    bad = sum(not p["done"] for p in plans)
    return dict(ready=len(plans), finished=len(plans) - bad, failed=bad, failed_share=round(bad / max(len(plans), 1), 3), bound=round(upper(bad, len(plans)), 3))


def choose(rows):
    least, table = None, {}
    for count in range(COPIES, COPIES - GIVE_UP, -1):
        table[count] = tally(ready(rows, count))
        if upper(0, table[count]["ready"]) > RISK:
            continue
        if table[count]["bound"] > RISK:
            break
        least = count
    return least, table


if __name__ == "__main__":
    result = dict(seed=SEED, levels=LEVELS, sets=SETS, copies=COPIES, risk=RISK, doubt=DOUBT, summary={}, bank={}, rows=[])
    if "--smoke" in sys.argv:
        SETS.update(bank=20, calibration=6, test=4)
        SEED, OUT = 1, None
    sets = {name: layouts(name) for name in SETS}
    with ProcessPoolExecutor(WORKERS) as pool:
        for level in LEVELS:
            begin = time.time()
            bank = np.array([e for e in pool.map(look_only, [(r, level) for r in sets["bank"]]) if e])
            result["bank"][level] = bank.tolist()
            rows = {name: list(pool.map(run, [(r, level, bank) for r in sets[name]])) for name in ("calibration", "test")}
            result["rows"] += [dict(r, set=name) for name in rows for r in rows[name]]
            least, table = choose(rows["calibration"])
            now, kept = tally(ready(rows["test"])), tally(ready(rows["test"], least)) if least else None
            result["summary"][level] = dict(
                error_sd=bank.std(0).round(2).tolist(), unseen={n: sum("refused" in r for r in rows[n]) for n in rows}, least=least, calibration=table,
                calibration_now=tally(ready(rows["calibration"])), test_now=now, test_copies=kept,
                test_now_reasons=Counter(p["reason"] for p in ready(rows["test"]) if not p["done"]),
                passed=bool(least and kept["failed_share"] <= RISK and kept["finished"] >= now["finished"] / 2))
            print(level, round(time.time() - begin), "s", json.dumps(result["summary"][level], ensure_ascii=False), flush=True)
    if OUT:
        OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
