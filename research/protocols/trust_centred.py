"""Round 2, the last on this question: does moving the grasp points to the middle of what they tolerate restore trust?

Written before the run. Round 1 (trust_ready.py) missed its limits: with cameras 1 or 2 mm off, no minimum count of surviving
copies could be shown to keep failures under 10 %. The tolerance map (grasp_tolerance_map.py) then showed why: the fixed grasp
points sit at the edge of the area where a run finishes. Shifts chosen on separate layouts (centred_grasp_pilot.py):
body +2, +4 mm, handle 0, +6 mm. Kim et al. 2012 and arXiv 2403.10874 give the idea of planning for the tolerated area.

New layouts and camera errors, drawn as in round 1. When the robot does not say "ready" it advises turning the handle to
45 or 180 degrees (console rule: nearest one whose previews pass 5 degrees either side, at least 10 degrees away). A person
does so, 3 mm and 4 degrees off, the same misplaced cameras look again, and the same rule decides once more.
  now      present grasp points, one preview
  centred  shifted grasp points, one preview
  counted  shifted grasp points, best part by surviving copies out of 16, "ready" only from a minimum count
The minimum count comes from 200 calibration layouts at the `ordinary` error, applied to the whole procedure including the
advice, with the rule of round 1 (first count from 16 down with at least 22 runs, 90 % one-sided bound at most 10 %).

Pass, `ordinary` error, 150 test layouts:
  1 a minimum count exists   2 at most 10 % of `counted` runs fail   3 `counted` finishes at least 90 % as many layouts as `now`
`careful` error, 100 layouts, same minimum count: reported only.
Expected: failures now 15-25 %, centred 5-12 %, counted at most 5 %. Finished layouts: now 65-75 %, centred and counted 80-90 %.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

from research.protocols import trust_ready as one

SEED = 20261230
SETS = [("ordinary", "calibration", 200), ("ordinary", "test", 150), ("careful", "test", 100)]
SHIFT_M = {"body": (.002, .004), "handle": (0., .006)}
OUT = Path(__file__).resolve().parents[2] / "research/reports/20261224-trust-centred.json"


def session_for(yaw, centred):
    from first_robots.mug_session import MugSession, TrayScene
    from research.protocols.turn_advice_check import TRAY

    session = MugSession(None, yaw % 360, tray=TrayScene(TRAY), continuous_heading=True, staged=True)
    if centred:
        for part, shift in SHIFT_M.items():
            style = session.config["fixture"][part]
            style["xy_offset_m"] = [a + b for a, b in zip(style["xy_offset_m"], shift)]
    return session


def see(pose, calibration, rng):
    """One look at a mug at pose (x mm, y mm, deg) with the given camera error."""
    from first_robots import mug_vision
    from research.protocols import depth_noise as dn
    from research.protocols.turn_advice_check import TRAY

    task = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
    pairs = mug_vision.capture_mug_depth(dict(task, tray_xy_m=TRAY, tile=None), [pose[0] / 1000, pose[1] / 1000], pose[2])
    return dn.look(dn.shoot(pairs, rng, 1., one.FRAMES, calibration))


def view_of(seen):
    spot = seen["tray"]["center_xy_m"]
    return dict(observation=dict(tray=dict(center_xy_m=spot, tile=None, landing_x_m=[spot[0]])))


def plans(seen, pose, centred, bank=None, rng=None):
    """Previewed plans in the console's order, each with its true outcome and, given a bank, its surviving copies."""
    from research.protocols.turn_advice_check import TRAY

    out = []
    for part in ("杯把", "杯身"):
        session = session_for(pose[2], centred)
        plan, _ = session._candidate(view_of(seen), seen["yaw"], tuple(seen["center_xy_m"]), "托盘", part)
        if not plan:
            continue
        row = dict(part=part)
        if bank is not None:
            row["passed"], row["copy_failures"] = one.score(session, plan, seen, bank, rng)
        row["done"], row["reason"] = one.trial_in(session, plan, np.array(pose[:2]) / 1000, pose[2], TRAY)
        out.append(row)
        if bank is None:
            break  # One preview: the first part that passes is the plan.
    return out


def advise(seen, centred):
    from first_robots.mug_session import TURN_SLACK_DEG, TURN_TARGETS_DEG

    session = session_for(seen["yaw"], centred)
    for turn in sorted(((t - seen["yaw"] + 180) % 360 - 180 for t in TURN_TARGETS_DEG), key=abs):
        if abs(turn) >= 10 and any(all(session._candidate(view_of(seen), (seen["yaw"] + turn + s) % 360, tuple(seen["center_xy_m"]), "托盘", part)[0]
                                       for s in (0, -TURN_SLACK_DEG, TURN_SLACK_DEG)) for part in ("杯把", "杯身")):
            return round(turn)
    return None


def placed_by_person(row, turn):
    from research.protocols.turn_advice_check import gap_mm

    (x, y), (dx, dy, da) = row["cup_mm"], row["off"]
    pose = [round(x + dx, 1), round(y + dy, 1), round((row["yaw_deg"] + turn + da) % 360, 1)]
    if gap_mm(*pose) <= 0:
        pose[1] = round(y + abs(dy), 1)  # Nobody can set a mug down through the tray rim.
    return pose


def run(job):
    from research.protocols import depth_noise as dn

    row, bank, compare = job
    begin, k = time.perf_counter(), row["seed"]
    calibration = dn.draw_calibration(np.random.default_rng([SEED, k, 0]), *one.LEVELS[row["level"]])
    pose, out = [*row["cup_mm"], row["yaw_deg"]], dict(row)
    try:
        first = see(pose, calibration, np.random.default_rng([SEED, k, 1]))
    except ValueError as e:
        return dict(out, unseen=str(e))
    out["error"] = dn.error(first, np.array(pose[:2]) / 1000, pose[2])
    for centred in (False, True) if compare else (True,):
        name = "centred" if centred else "now"
        both = [plans(first, pose, centred, bank if centred else None, np.random.default_rng([SEED, k, 2]))]
        if not both[0] or (centred and max(p["passed"] for p in both[0]) < one.COPIES):
            turn = advise(first, centred)
            out[name + "_turn"] = turn
            if turn is not None:
                moved = placed_by_person(row, turn)
                try:
                    both.append(plans(see(moved, calibration, np.random.default_rng([SEED, k, 3])), moved, centred,
                                      bank if centred else None, np.random.default_rng([SEED, k, 4])))
                except ValueError as e:
                    out[name + "_unseen"] = str(e)
        out[name] = both
    return dict(out, seconds=round(time.perf_counter() - begin, 1))


def layouts(index):
    from research.protocols.turn_advice_check import gap_mm

    level, name, count = SETS[index]
    rng, rows = random.Random(SEED + index), []
    while len(rows) < count:
        x, y, yaw = round(rng.uniform(320, 390), 1), round(rng.uniform(-30, 30), 1), round(rng.uniform(-20, 200) % 360, 1)
        off = rng.choice((-3, 3)), rng.choice((-3, 3)), rng.choice((-4, 4))
        if gap_mm(x, y, yaw) > 0:
            rows.append(dict(seed=1000 * index + len(rows), level=level, set=name, cup_mm=[x, y], yaw_deg=yaw, off=off))
    return rows


def final(row, arm, least=0):
    """The run a layout ends with, and whether it needed the advice. None when the robot never says ready."""
    for k, found in enumerate(row.get("now" if arm == "now" else "centred", [])):
        if found:
            plan = max(found, key=lambda p: p["passed"]) if arm == "counted" else found[0]
            if arm != "counted" or plan["passed"] >= least:
                return dict(plan, advised=k == 1)
    return None


def tally(rows, arm, least=0):
    runs = [f for f in (final(r, arm, least) for r in rows) if f]
    return dict(one.tally(runs), layouts=len(rows), never_ready=len(rows) - len(runs), finished_share=round(sum(p["done"] for p in runs) / len(rows), 3),
                ready_at_first_look=sum(not p["advised"] for p in runs), reasons=Counter(p["reason"] for p in runs if not p["done"]))


def choose(rows):
    least, table = None, {}
    for count in range(one.COPIES, one.COPIES - one.GIVE_UP, -1):
        table[count] = tally(rows, "counted", count)
        if one.upper(0, table[count]["ready"]) > one.RISK:
            continue
        if table[count]["bound"] > one.RISK:
            break
        least = count
    return least, table


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    if smoke:
        SEED, SETS = 2, [(level, name, 7) for level, name, _ in SETS]
    banks = {k: np.array(v) for k, v in json.loads(one.OUT.read_text(encoding="utf-8"))["bank"].items()}
    result, begin = dict(seed=SEED, sets=SETS, shift_m=SHIFT_M, bank="trust-ready.json", summary={}, rows=[]), time.time()
    with ProcessPoolExecutor(one.WORKERS) as pool:
        for index, (level, name, _) in enumerate(SETS):
            rows = list(pool.map(run, [(r, banks[level], name == "test") for r in layouts(index)]))
            result["rows"] += rows
            if name == "calibration":
                least, table = choose(rows)
                result["summary"]["calibration"] = dict(least=least, table=table)
            else:
                result["summary"][level] = {arm: tally(rows, arm, least or 0) for arm in ("now", "centred", "counted")[:3 if least else 2]}
            print(level, name, round(time.time() - begin), "s", json.dumps(result["summary"], ensure_ascii=False), flush=True)
    test = result["summary"]["ordinary"]
    result["passed"] = bool(least and test["counted"]["failed_share"] <= one.RISK and test["counted"]["finished"] >= .9 * test["now"]["finished"])
    print("passed", result["passed"])
    if not smoke:
        OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
