"""Pilot, not evidence: is the clutter seen well enough, and how often is it in the way?"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import random
import sys
import time

import numpy as np

SEED = 20261280


def layouts(count, seed):
    from research.protocols import clutter as c
    from research.protocols.turn_advice_check import gap_mm

    rng, rows = random.Random(seed), []
    while len(rows) < count:
        pose = [round(rng.uniform(320, 390), 1), round(rng.uniform(-30, 30), 1), round(rng.uniform(-20, 200) % 360, 1)]
        if gap_mm(*pose) > 0:
            rows.append(dict(seed=seed + len(rows), pose=pose, count=rng.choice((2, 3, 4))))
    return rows


def run(row):
    from research.protocols import clutter as c, depth_noise as dn

    things = c.draw_things(random.Random(row["seed"]), row["count"], row["pose"])
    out, t = dict(row, things=things), time.perf_counter()
    try:
        seen = c.look(c.capture(row["pose"], things, dn.draw_calibration(np.random.default_rng([row["seed"], 0]), .002, .2), np.random.default_rng([row["seed"], 1])))
    except ValueError as e:
        return dict(out, unseen=str(e))
    out["look_s"] = time.perf_counter() - t
    out["error"] = dn.error(seen, np.array(row["pose"][:2]) / 1000, row["pose"][2])
    boxes = c.columns(seen["things"])
    out["boxes"], out["found"] = len(boxes), len(seen["things"])
    miss = []
    for kind, x, y, z, a, b, h, turn in things:  # Share of each thing's outline that the columns cover, and the height lost.
        u, v = np.meshgrid(np.linspace(-1, 1, 21), np.linspace(-1, 1, 21))
        keep = np.hypot(u, v) <= 1 if kind == "can" else np.ones(u.shape, bool)
        px, py = x + a * u[keep] * np.cos(turn) - b * v[keep] * np.sin(turn), y + a * u[keep] * np.sin(turn) + b * v[keep] * np.cos(turn)
        top = np.zeros(px.shape)
        for _, bx, by, _, ba, bb, bc, _ in boxes:
            top = np.maximum(top, np.where((abs(px - bx) <= ba) & (abs(py - by) <= bb), 2 * bc, 0))
        miss.append((round(float(np.mean(top == 0)), 3), round(1000 * (2 * h - float(np.median(top))), 1)))
    out["miss"] = miss
    out["false"] = sum(min(np.hypot(*(c.middle(t) - th[1:3])) - np.hypot(th[4], th[5]) for th in things) > .02 for t in seen["things"])
    t = time.perf_counter()
    blind, _ = c.preview(dict(seen), [])
    aware, why = c.preview(dict(seen), seen["things"])
    out["preview_s"] = time.perf_counter() - t
    out["blind"] = c.carry_out(blind, row["pose"], things) if blind else None
    out["aware"], out["why"] = c.carry_out(aware, row["pose"], things) if aware else None, why
    return out


if __name__ == "__main__":
    count, begin = int(sys.argv[1]), time.time()
    with ProcessPoolExecutor(20) as pool:
        rows = list(pool.map(run, layouts(count, SEED)))
    print(round(time.time() - begin), "s; unseen", Counter(r["unseen"] for r in rows if "unseen" in r))
    ok = [r for r in rows if "unseen" not in r]
    if not ok:
        raise SystemExit("nothing seen")
    e = np.array([r["error"] for r in ok])
    print("seen", len(ok), "xy error mid/max", np.round(np.percentile(np.hypot(e[:, 0], e[:, 1]), [50, 100]), 1), "heading max", abs(e[:, 2]).max(), "look s", round(np.mean([r["look_s"] for r in ok]), 1), "previews s", round(np.mean([r["preview_s"] for r in ok]), 1))
    m = np.array([v for r in ok for v in r["miss"]])
    print("things", len(m), "outline uncovered mid/90%/max", np.percentile(m[:, 0], [50, 90, 100]), "never seen", int(np.sum(m[:, 0] > .9)), "height short mm mid/max", np.percentile(m[m[:, 0] < .5, 1], [50, 100]), "false things", sum(r["false"] for r in ok), "boxes mid/max", np.percentile([r["boxes"] for r in ok], [50, 100]))
    for name in ("blind", "aware"):
        ready = [r[name] for r in ok if r[name]]
        print(name, "ready", len(ready), "done", sum(d for d, _ in ready), Counter(w for d, w in ready if not d))
    print("aware refusals", Counter(w for r in ok if not r["aware"] for w in r["why"]).most_common(8))
    for r in ok:
        if r["aware"] and not r["aware"][0]:
            print("FAIL", r["seed"], r["pose"], r["things"], r["miss"], r["error"], r["aware"], r["blind"])
