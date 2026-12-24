"""Can the robot work out for itself where to grasp a mug it has not been tuned for?

Written before the run, after trying the finder on five development cups with other seeds.
Eight new mugs are drawn at random (radius 26-38 mm, height 80-120 mm, handle and weight vary), 30 layouts each, cameras about
2 mm and 0.2 degrees off, noisy depth, known shape. Procedure as in trust_centred.py: look, preview, else advise a turn, the
person is 3 mm and 4 degrees off, look again, decide once more.
  fixed   today's console: grasp points, height and jaw command of the reference mug, advice 45 or 180 degrees
  scaled  simple rule a person could write: hand-tuned grasp of the reference mug, height in proportion, jaw command past
          contact, advice 45 or 180 degrees
  found   grasp_finder.py alone, about 1,500 simulated runs per mug. It offers a part only if its best heading scores at
          least 0.5, tries the better part first and advises the headings it measured
Pass, over all 240 layouts:
  1 at most 10 % of the `found` runs fail
  2 `found` finishes at least 80 % of the layouts
  3 `found` has fewer failures than `scaled` and finishes at least as many layouts
If 1 and 2 hold but 3 does not, the simple rule is enough for such mugs and is what gets recommended.
Expected: fixed finishes under 40 %, scaled 75-85 % with 8-15 % failures, found 85-92 % with 3-8 % failures.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import time

import numpy as np

from research.protocols import cup_types as ct
from research.protocols import grasp_finder as gf
from research.protocols import trust_ready as one

SEED, CUPS, LAYOUTS = 20261250, 8, 30
OUT = Path(__file__).resolve().parents[2] / "research/reports/20261224-new-cups.json"
ARMS = ("fixed", "scaled", "found")


def see(cup, pose, calibration, rng):
    from first_robots import mug_vision
    from research.protocols import depth_noise as dn
    from research.protocols.turn_advice_check import TRAY

    ct.use(cup)
    task = ct.fit_task(json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8")), cup)
    pairs = mug_vision.capture_mug_depth(dict(task, tray_xy_m=TRAY, tile=None), [pose[0] / 1000, pose[1] / 1000], pose[2])
    return dn.look(dn.shoot(pairs, rng, 1., one.FRAMES, calibration))


def preview(cup, grasp, seen, yaw, part):
    """The console's own single preview on the estimate, at heading `yaw`."""
    session = ct.session_for(cup, yaw, grasp)
    spot = seen["tray"]["center_xy_m"]
    view = dict(observation=dict(tray=dict(center_xy_m=spot, tile=None, landing_x_m=[spot[0]])))
    return session, session._candidate(view, yaw % 360, tuple(seen["center_xy_m"]), "托盘", part)[0]


def decide(cup, grasp, order, seen, pose):
    """First part in `order` whose preview passes, run in the true scene."""
    from research.protocols.turn_advice_check import TRAY

    for part in order:
        session, plan = preview(cup, grasp, seen, seen["yaw"], part)
        if plan:
            done, reason = one.trial_in(session, plan, np.array(pose[:2]) / 1000, pose[2], TRAY)
            return dict(part=part, done=done, reason=reason)
    return None


def advise(cup, grasp, order, targets, seen):
    """Nearest advised heading, at least 10 degrees away, whose previews pass 5 degrees either side."""
    turns = sorted({round((t - seen["yaw"] + 180) % 360 - 180) for t in targets}, key=abs)
    for turn in turns:
        if abs(turn) >= 10 and any(all(preview(cup, grasp, seen, seen["yaw"] + turn + s, part)[1] for s in (0, -5, 5)) for part in order):
            return turn
    return None


def run(job):
    from research.protocols import depth_noise as dn

    cup, ways, row = job
    k, pose = row["seed"], [*row["cup_mm"], row["yaw_deg"]]
    calibration, out = dn.draw_calibration(np.random.default_rng([SEED, k, 0]), *one.LEVELS["ordinary"]), dict(row)
    begin = time.perf_counter()
    try:
        first = see(cup, pose, calibration, np.random.default_rng([SEED, k, 1]))
    except ValueError as e:
        return dict(out, unseen=str(e))
    out["error"] = dn.error(first, np.array(pose[:2]) / 1000, pose[2])
    for name, (grasp, order, targets) in ways.items():
        got = dict(run=decide(cup, grasp, order, first, pose))
        if not got["run"]:
            got["turn"] = turn = advise(cup, grasp, order, targets, first)
            if turn is not None:
                (x, y), (dx, dy, da) = row["cup_mm"], row["off"]
                moved = [round(x + dx, 1), round(y + dy, 1), round((row["yaw_deg"] + turn + da) % 360, 1)]
                if ct.gap_mm(cup, *moved) <= 0:
                    moved[1] = round(y + abs(dy), 1)
                try:
                    got["run"] = decide(cup, grasp, order, see(cup, moved, calibration, np.random.default_rng([SEED, k, 3])), moved)
                except ValueError as e:
                    got["unseen"] = str(e)
        out[name] = got
    return dict(out, seconds=round(time.perf_counter() - begin, 1))


def layouts(cup, index):
    rng, rows = random.Random(SEED + 100 + index), []
    while len(rows) < LAYOUTS:
        x, y, yaw = round(rng.uniform(320, 390), 1), round(rng.uniform(-30, 30), 1), round(rng.uniform(-20, 200) % 360, 1)
        off = rng.choice((-3, 3)), rng.choice((-3, 3)), rng.choice((-4, 4))
        if ct.gap_mm(cup, x, y, yaw) > 0:
            rows.append(dict(seed=1000 * index + len(rows), cup=index, cup_mm=[x, y], yaw_deg=yaw, off=off))
    return rows


def tally(rows, name):
    runs = [r[name]["run"] for r in rows if name in r and r[name]["run"]]
    return dict(one.tally(runs), layouts=len(rows), finished_share=round(sum(p["done"] for p in runs) / len(rows), 3),
                reasons=Counter(p["reason"] for p in runs if not p["done"]))


def ways_for(cup, found):
    console = ("杯把", "杯身")
    quality = lambda p: (found["grasp"][p]["finished"] - found["grasp"][p]["failed"]) / found["grasp"][p]["scenes"]
    good = sorted(found["advice_deg"], key=quality, reverse=True)
    return dict(fixed=(None, console, (45, 180)), scaled=(gf.scaled(cup), console, (45, 180)),
                found=({p: found["grasp"][p]["style"] for p in good}, tuple(gf.PART[p] for p in good), tuple(found["advice_deg"].values())))


def judge(rows):
    all_ = {a: tally(rows, a) for a in ARMS}
    f, s = all_["found"], all_["scaled"]
    marks = [f["failed_share"] <= .10, f["finished_share"] >= .80, f["failed"] < s["failed"] and f["finished"] >= s["finished"]]
    return dict(all_, marks=marks, passed=all(marks))


if __name__ == "__main__":
    bank = np.array(json.loads(one.OUT.read_text(encoding="utf-8"))["bank"]["ordinary"])
    rng = random.Random(SEED)
    cups, result = [ct.draw(rng) for _ in range(CUPS)], dict(seed=SEED, cups=[], summary={}, rows=[])
    with ProcessPoolExecutor(one.WORKERS) as pool:
        for k, cup in enumerate(cups):
            found = gf.find(pool, cup, bank, SEED + 1000 + 10 * k)
            rows = list(pool.map(run, [(cup, ways_for(cup, found), r) for r in layouts(cup, k)]))
            result["cups"].append(found)
            result["rows"] += rows
            print(k, json.dumps(found, ensure_ascii=False), flush=True)
            print("  ", {a: {x: tally(rows, a)[x] for x in ("ready", "finished", "failed")} for a in ARMS}, "unseen", sum("unseen" in r for r in rows), flush=True)
            result["summary"] = judge(result["rows"])
            OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result["summary"], ensure_ascii=False))
