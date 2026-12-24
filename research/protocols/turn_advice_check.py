"""Repeat of the 2026-12-23 console advice check on layouts that can exist: the mug never overlaps the tray.

Written before the run, after diagnosing the five old failures as overlapping layouts:
- expected: no run that was confirmed after a passing preview touches anything it should not (0 failures)
- expected: at least 90 % of the refused layouts get a turning advice
- a single confirmed run that fails means the preview is still not trustworthy, and is reported as such
Added after the first run, which had one failure: --flip repeats the same 80 layouts with the other precheck.
Same sampler as before otherwise: 80 layouts, both prechecks, half tray and half lift only, person 3 mm and 4 degrees off.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import re
import sys

import mujoco
import numpy as np

SEED, COUNT, WORKERS = 20261225, 80, 14
TRAY = (.355, -.120)
OUT = Path(__file__).resolve().parents[2] / "research/reports/20261224-turn-advice-check.json"
ASK = "把带把手的杯子放到托盘里", "把杯子拿起来"


def gap_mm(x, y, yaw):
    """Smallest distance between any part of the mug and the tray as placed, negative when they overlap."""
    from first_robots import mug

    task = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
    task["tray_xy_m"] = TRAY
    task["cylinder"]["initial_center_world_m"][:2] = [x / 1000, y / 1000]
    model, data = mug.scene(task["model"], task, yaw)
    cup = [g for g in range(model.ngeom) if model.geom_bodyid[g] == model.body("task_cylinder").id]
    rim = [g for g in range(model.ngeom) if model.geom(g).name.startswith("tray_")]
    return 1000 * min(mujoco.mj_geomDistance(model, data, a, b, .2, np.zeros(6)) for a in cup for b in rim)


def draw():
    rng, rows, rejected = random.Random(SEED), [], 0
    while len(rows) < COUNT:
        x, y, yaw = round(rng.uniform(320, 390), 1), round(rng.uniform(-30, 30), 1), round(rng.uniform(65, 150), 1)
        off = rng.choice((-3, 3)), rng.choice((-3, 3)), rng.choice((-4, 4))
        if gap_mm(x, y, yaw) <= 0:
            rejected += 1
            continue
        k = len(rows)
        rows.append(dict(cup_mm=[x, y], yaw_deg=yaw, held_check=k % 2 == 1, ask=ASK[k % 4 >= 2], off=off))
    return rows, rejected


def run(row):
    from first_robots.mug_session import MugSession, TrayScene

    (x, y), yaw, (dx, dy, da) = row["cup_mm"], row["yaw_deg"], row["off"]
    session = MugSession(None, yaw, tray=TrayScene(TRAY), continuous_heading=True, staged=True, held_check=row["held_check"])
    session.config["fixture"]["source_xy_m"] = [x / 1000, y / 1000]
    reply = session.turn(row["ask"])
    row = dict(row, gap_mm=round(gap_mm(x, y, yaw), 2), first=reply["status"], message=reply["message"])
    advice = re.search(r"把(逆|顺)时针转约 (\d+)°", reply["message"])
    if reply["status"] == "blocked" and advice:
        turn = int(advice[2]) * (1 if advice[1] == "逆" else -1)
        yaw = (yaw + turn + da) % 360
        if gap_mm(x + dx, y + dy, yaw) <= 0:
            dy = abs(dy)  # Nobody can set a mug down through the tray rim.
        session.yaw, session.config["fixture"]["source_xy_m"] = yaw, [(x + dx) / 1000, (y + dy) / 1000]
        row.update(turn_deg=turn, placed=[x + dx, y + dy, yaw], placed_gap_mm=round(gap_mm(x + dx, y + dy, yaw), 2))
        reply = session.turn("重新观察")
        row["again"] = reply["status"]
    if session.plan:
        reply = session.confirm(session.plan)
        row.update(done=reply["status"], reason=reply.get("report", {}).get("reason"))
    return row


if __name__ == "__main__":
    layouts, rejected = draw()
    flip = "--flip" in sys.argv
    if flip:
        layouts = [dict(r, held_check=not r["held_check"]) for r in layouts]
        OUT = OUT.with_name(OUT.stem + "-flipped.json")
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(run, layouts))
    refused = [r for r in rows if r["first"] == "blocked"]
    advised = [r for r in refused if "turn_deg" in r]
    summary = dict(layouts=len(rows), overlapping_draws_rejected=rejected, first=Counter(r["first"] for r in rows), advised=len(advised),
                   after_advice=Counter(r.get("done") or r["again"] for r in advised),
                   without_advice=Counter(r["done"] for r in rows if r["first"] == "ready"),
                   confirmed_runs=sum("done" in r for r in rows), failed_runs=sum(r.get("done") == "failed" for r in rows))
    OUT.write_text(json.dumps(dict(seed=SEED, summary=summary, rows=rows), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False))
    for r in rows:
        if r["first"] == "unobserved" or (r["first"] == "blocked" and "turn_deg" not in r) or r.get("done", "x") == "failed" or r.get("again") not in (None, "ready"):
            print(r)
