"""Other things on the table: can "I can do it" be trusted, and does the advice what to take away work?

Two ways to advise see the same table, and a simulated person does what each says, up to ROUNDS times:
  ours     fewest changes whose full preview passes
  touched  take away the thing that the furthest failed preview ran into
When a way has no thing to name, it gives the turning advice of today's console. The person puts a turned mug down up to 3 mm and
4 degrees off, takes named things off the table, and touches nothing else.

Fixed before the confirming run (`round1 160 20261600`, new layouts, cameras about 2 mm off, noise as in depth_noise):
  1. Of all runs announced as possible (first look or after our advice) at most 10 % fail (research plan of 2026-12-24).
  2. After doing our first advice, at least 75 % of the refused layouts are finished.
  3. Our first advice finishes more of them than `touched`, sign test p < 0.05.
Tries on 80 other layouts while writing this: 5 % failed, 48 of 53 finished after one advice against 25 with `touched`. A third way,
taking the nearest thing, finished 4 of 29 and was dropped. The layouts have 2 to 4 boxes or cans 30 to 120 mm high.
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

WAYS, ROUNDS = ("ours", "touched"), 3
OUT = Path(__file__).resolve().parents[2] / "research/reports"


def layouts(count, seed):
    from research.protocols.turn_advice_check import gap_mm

    rng, rows = random.Random(seed), []
    while len(rows) < count:
        pose = [round(rng.uniform(320, 390), 1), round(rng.uniform(-30, 30), 1), round(rng.uniform(-20, 200) % 360, 1)]
        off = [rng.choice((-3, 3)), rng.choice((-3, 3)), rng.choice((-4, 4))]
        if gap_mm(*pose) > 0:
            rows.append(dict(seed=seed + len(rows), pose=pose, off=off, count=rng.choice((2, 3, 4))))
    return rows


def advice_of(way, seen, runs):
    from research.protocols import clutter as c

    things = seen["things"]
    if way == "ours":
        return c.advise(seen, things)
    if way == "touched":
        _, owner = c.owned(things)
        named = [r for r in runs if r["touched"]]
        if named:
            worst = max(named, key=lambda r: len(r["facts"]["phase_checkpoints"]))
            return dict(turn=0., take=[owner[int(worst["touched"][0].split("_")[1])]])
    return c.turn_only(seen)


def follow(pose, things, seen, advice, off):
    """The table after the person did it: (pose, things, number of things taken)."""
    from research.protocols import clutter as c
    from research.protocols.turn_advice_check import gap_mm

    spots = [c.middle(seen["things"][k]) for k in advice["take"]]
    cells = [np.array(list(seen["things"][k])) for k in advice["take"]]
    keep = []
    for th in things:  # A named patch group can cover two things that stand close together; both go.
        at = np.floor(np.array(th[1:3]) / c.mp.CELL_M)
        if not any(np.min(np.abs(g - at).max(axis=1)) <= 1 for g in cells):
            keep.append(th)
    taken = len(things) - len(keep)
    if spots and not taken:
        raise RuntimeError("the named thing does not exist")
    if advice["turn"]:
        x, y, yaw = pose[0] + off[0], pose[1] + off[1], (pose[2] + advice["turn"] + off[2]) % 360
        if gap_mm(x, y, yaw) <= 0:
            y = pose[1] + abs(off[1])  # Nobody can set a mug down through the tray rim.
        pose = [x, y, yaw]
    return pose, keep, taken


def run(row):
    from research.protocols import clutter as c, depth_noise as dn

    things, calibration = c.draw_things(random.Random(row["seed"]), row["count"], row["pose"]), dn.draw_calibration(
        np.random.default_rng([row["seed"], 0]), .002, .2)
    out, begin = dict(row, things=things, ways={}), time.perf_counter()

    def view(pose, things, k):
        seen = c.look(c.capture(pose, things, calibration, np.random.default_rng([row["seed"], 1 + k])))
        return seen, *c.preview(seen, seen["things"])

    try:
        first = view(row["pose"], things, 0)
    except ValueError as e:
        return dict(out, unseen=str(e))
    out["seen"] = len(first[0]["things"])
    blind = c.preview(first[0], [])[0]
    out["blind"] = c.carry_out(blind, row["pose"], things) if blind else None
    if first[1]:
        out["ready"] = c.carry_out(first[1], row["pose"], things)
        return out
    for way in WAYS:
        pose, left, now, log = row["pose"], things, first, dict(steps=[], taken=0, turned=0)
        for k in range(1, ROUNDS + 1):
            t = time.perf_counter()
            advice = advice_of(way, now[0], now[2])
            log.setdefault("think_s", round(time.perf_counter() - t, 2))
            if advice is None:
                log["end"] = "no advice"
                break
            words = c.say(now[0], now[0]["things"], advice)
            pose, left, taken = follow(pose, left, now[0], advice, row["off"])
            log["taken"] += taken
            log["turned"] += bool(advice["turn"])
            log["steps"].append(words)
            try:
                now = view(pose, left, k)
            except ValueError as e:
                log["end"] = "unseen: " + str(e)
                break
            if now[1]:
                log["end"], log["reason"] = "ready", None
                log["done"], log["reason"] = c.carry_out(now[1], pose, left)
                break
        else:
            log["end"] = "still refused"
        out["ways"][way] = log
    out["wall_s"] = round(time.perf_counter() - begin, 1)
    return out


def above(k, n, level=.95):
    """One-sided upper bound of a failure share (Clopper-Pearson)."""
    if n == 0 or k == n:
        return 1.
    lo, hi = k / n, 1.
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sum(comb(n, i) * mid ** i * (1 - mid) ** (n - i) for i in range(k + 1)) > 1 - level else (lo, mid)
    return hi


def sign_p(a, b):
    n = a + b
    return min(1., 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n) if n else 1.


def summary(rows):
    out = dict(layouts=len(rows), unseen=dict(Counter(r["unseen"] for r in rows if "unseen" in r)))
    for name in ("blind", "ready"):
        got = [r[name] for r in rows if r.get(name)]
        bad = sum(not d for d, _ in got)
        out[name] = dict(said_yes=len(got), failed=bad, share=round(bad / max(1, len(got)), 3), upper95=round(above(bad, len(got)), 3),
                         reasons=dict(Counter(w for d, w in got if not d)))
    asked = [r for r in rows if r["ways"]]
    yes = [r["ready"][0] for r in rows if r.get("ready")] + [r["ways"]["ours"]["done"] for r in asked if "done" in r["ways"]["ours"]]
    bad = sum(not d for d in yes)
    out["said_yes"] = dict(count=len(yes), failed=bad, share=round(bad / max(1, len(yes)), 3), upper95=round(above(bad, len(yes)), 3))
    out["refused"], out["things_there"] = len(asked), sum(len(r.get("things", [])) for r in asked)
    for way in WAYS:
        logs = [r["ways"][way] for r in asked]
        good = [w for w in logs if w.get("done")]
        out[way] = dict(done=len(good), done_after_one=sum(len(w["steps"]) == 1 for w in good), failed=sum(w.get("done") is False for w in logs),
                        ends=dict(Counter(w["end"] for w in logs)), actions_when_done=round(float(np.mean([w["taken"] + w["turned"] for w in good] or [0])), 2),
                        taken=sum(w["taken"] for w in logs), turned=sum(w["turned"] for w in logs), think_s=round(float(np.mean([w["think_s"] for w in logs] or [0])), 1))
    for other in WAYS[1:]:
        one = [[len(r["ways"][w]["steps"]) == 1 and bool(r["ways"][w].get("done")) for w in ("ours", other)] for r in asked]
        a, b = sum(x and not y for x, y in one), sum(y and not x for x, y in one)
        out["first_time_vs_" + other] = dict(only_ours=a, only_other=b, p=sign_p(a, b))
    return out


if __name__ == "__main__":
    name, count, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    target = OUT / f"20261225-clutter-{name}.json"
    if target.exists():
        raise SystemExit(f"{target.name} exists, not overwriting")
    begin = time.time()
    with ProcessPoolExecutor(20) as pool:
        rows = list(pool.map(run, layouts(count, seed)))
    result = dict(seed=seed, seconds=round(time.time() - begin), summary=summary(rows), rows=rows)
    if name != "try":
        target.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=1), result["seconds"], "s")
    for r in rows:
        bad = {w: v for w, v in r["ways"].items() if w == "ours" and not v.get("done")}
        if bad or (r.get("ready") and not r["ready"][0]):
            print(r["seed"], r["pose"], r.get("ready"), bad)
