"""Find, for one cup of known shape, where to grasp it so that the whole task survives camera error. No hand tuning.

Every candidate (height, two horizontal offsets) is tried in random scenes: mug position, handle heading and camera error.
The robot plans on the wrong estimate and previews; if the preview passes, the plan runs in the true scene.
Score: +1 finished, -1 ready but failed, 0 refused. Successive halving (Jamieson and Talwalkar 2016) spends most runs on the
best candidates. Averaging a grasp's outcome over pose error, and taking the best average, is the idea of Johns et al. 2016
(arXiv 1608.02239); here the outcome is the whole pick-and-place run in physics instead of a learned grasp score.
A quick scan over headings comes first, so that scenes are only drawn where this part can be reached at all. Afterwards the
best heading for each part is measured the same way and replaces the fixed 45 and 180 degree advice.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import itertools
import json
import random
import sys
import time

import numpy as np

from research.protocols import cup_types as ct
from research.protocols import trust_ready as one

CLOSE_RAD = -.1  # The gripper pushes with limited force, so a deep command only needs to be past the contact angle.
HEIGHT_SHARE = {"body": (.55, .68, .80), "handle": (.62, .73, .84)}  # Grasp height over cup height; the present cup uses .68 and .73.
OFFSET_MM = {"body": (0, 15), "handle": (0, 0)}  # Centre of the searched offsets: +-4 along x, +-8 along y.
ROUNDS = ((6, 12), (18, 4), (48, 1))  # Scenes seen so far per candidate, candidates kept.
HEADINGS = list(range(-20, 201, 10))
PART = {"body": "杯身", "handle": "杯把"}


def candidates(cup, part):
    a, b = OFFSET_MM[part]
    return [dict(xy_offset_m=[round((a + dx) / 1000, 4), round((b + dy) / 1000, 4)], z_m=round(share * cup.height, 4), close_rad=CLOSE_RAD)
            for share, dx, dy in itertools.product(HEIGHT_SHARE[part], (-4, 0, 4), (-8, -4, 0, 4, 8))]


def scenes(cup, count, seed, bank, headings=None):
    """Random mug poses clear of the tray, each with one recorded camera error."""
    rng, rows = random.Random(seed), []
    while len(rows) < count:
        x, y = rng.uniform(320, 390), rng.uniform(-30, 30)
        yaw = (headings[len(rows) % len(headings)] + rng.uniform(-5, 5)) if headings else rng.uniform(-20, 200)
        if ct.gap_mm(cup, x, y, yaw) > 0:
            rows.append((x, y, yaw % 360, tuple(bank[rng.randrange(len(bank))])))
    return rows


def attempt(job):
    """Plan on the wrong estimate, preview, then run in the true scene. Returns 1, 0 or -1 and the reason."""
    from first_robots.mug_session import Plan, placed
    from research.protocols.turn_advice_check import TRAY

    cup, part, grasp, (x, y, yaw, e) = job
    session = ct.session_for(cup, yaw, {part: grasp})
    spot = (TRAY[0] + e[3] / 1000, TRAY[1] + e[4] / 1000)
    plan = Plan(0, (yaw + e[2]) % 360, "托盘", PART[part], ((x + e[0]) / 1000, (y + e[1]) / 1000), spot, None, spot[0])
    report = session.simulate(plan)[1]
    if not placed(report, plan.part):
        return 0, report["reason"]
    done, reason = one.trial_in(session, plan, (x / 1000, y / 1000), yaw, TRAY)
    return (1 if done else -1), reason


def scaled(cup):
    """The simple rule: the hand-tuned grasp of the reference cup, with height in proportion."""
    return {"body": dict(xy_offset_m=[.002, .019], z_m=round(.075 / .110 * cup.height, 4), close_rad=CLOSE_RAD),
            "handle": dict(xy_offset_m=[0., 0.], z_m=round(.080 / .110 * cup.height, 4), close_rad=CLOSE_RAD)}


def measure(pool, cup, part, style, rows):
    return [v for v, _ in pool.map(attempt, [(cup, part, style, s) for s in rows], chunksize=1)]


def per_heading(values, headings):
    return {h: round(float(np.mean(values[k::len(headings)])), 2) for k, h in enumerate(headings)}


def middle(score):
    """Middle of the longest run of headings within 0.1 of the best, scores averaged with their neighbours."""
    full = [score.get(h, 0.) for h in HEADINGS]
    wide = np.convolve(np.pad(full, 1, mode="edge"), [.25, .5, .25], "valid")
    best, run = [], []
    for k, w in enumerate([*wide, -1.]):
        if w >= wide.max() - .1:
            run.append(k)
        else:
            best, run = max(best, run, key=len), []
    return HEADINGS[best[len(best) // 2]] % 360, round(float(wide.max()), 2)


def find(pool, cup, bank, seed):
    """Best grasp per part with its measured score, the headings to advise, and what it cost."""
    begin, out, spent = time.time(), dict(cup=asdict(cup), grasp={}, advice_deg={}, heading_score={}), 0
    for part in PART:
        a, b = OFFSET_MM[part]
        first = [dict(xy_offset_m=[a / 1000, (b + dy) / 1000], z_m=round(share * cup.height, 4), close_rad=CLOSE_RAD) for share in HEIGHT_SHARE[part] for dy in (0, 4)]
        rows = scenes(cup, len(HEADINGS), seed, bank * 0, HEADINGS)
        values = np.array([measure(pool, cup, part, g, rows) for g in first])
        spent += values.size
        near = [k for k in range(len(HEADINGS)) if (values[:, max(0, k - 1):k + 2] > 0).any()]
        if not near:
            continue
        usable = [HEADINGS[k] for k in near]
        many = scenes(cup, ROUNDS[-1][0], seed + 1, bank, random.Random(seed).sample(usable, len(usable)))
        alive, points, seen = candidates(cup, part), {}, 0
        for upto, keep in ROUNDS:
            got = [v for v, _ in pool.map(attempt, [(cup, part, g, s) for g in alive for s in many[seen:upto]], chunksize=1)]
            spent += len(got)
            width = upto - seen
            for k, g in enumerate(alive):
                points.setdefault(json.dumps(g), []).extend(got[k * width:(k + 1) * width])
            alive = sorted(alive, key=lambda g: -np.mean(points[json.dumps(g)]))[:keep]
            seen = upto
        best = points[json.dumps(alive[0])]
        rows = scenes(cup, 10 * len(usable), seed + 2, bank, usable)
        values = measure(pool, cup, part, alive[0], rows)
        spent += len(values)
        out["heading_score"][part] = per_heading(values, usable)
        target, level = middle(out["heading_score"][part])
        out["grasp"][part] = dict(style=alive[0], finished=best.count(1), failed=best.count(-1), scenes=len(best))
        if level >= .5:
            out["advice_deg"][part] = target
    return dict(out, simulated=spent, seconds=round(time.time() - begin))


if __name__ == "__main__":
    bank = np.array(json.loads(one.OUT.read_text(encoding="utf-8"))["bank"]["ordinary"])
    rng = random.Random(20261240)  # Development cups, never used for the test.
    cups = [ct.REFERENCE] + [ct.draw(rng) for _ in range(5)]
    with ProcessPoolExecutor(one.WORKERS) as pool:
        for k in map(int, sys.argv[1:] or ["0"]):
            cup = cups[k]
            r = find(pool, cup, bank, 20261241 + 10 * k)
            print(k, json.dumps(r, ensure_ascii=False), flush=True)
            for part in r["heading_score"]:  # The same fresh scenes for the simple rule and the found grasp.
                usable = list(r["heading_score"][part])
                rows = scenes(cup, 60, 77 + k, bank, usable)
                for name, style in (("scaled", scaled(cup)[part]), ("found", r["grasp"][part]["style"])):
                    v = measure(pool, cup, part, style, rows)
                    print("   ", part, name, style["xy_offset_m"], style["z_m"], "finished", v.count(1), "failed", v.count(-1), "refused", v.count(0), flush=True)
