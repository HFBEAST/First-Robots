"""Acceptance of the console's tolerant mode (PD-20261224-28), through the same session object the console uses.

Written before the run. Three versions on the same new layouts:
  old    session as it was: outline recognition, old grasp points
  shift  shape fit, grasp points moved to the middle, old jaw command
  new    shape fit, grasp points moved to the middle, deeper jaw command: what the owner agreed to
Sets:
  tray   put into the tray, clean cameras as in the console, one advice followed 3 mm and 4 degrees off
  lift   pick up, move 2 cm up, then put into the tray or back in place, clean cameras
  noisy  like tray, but cameras about 2 mm and 0.2 degrees off with noisy depth. `old` cannot recognise anything there
The deeper jaw command was so far only measured on other mugs. Accept `new` when, against `shift`, it finishes no fewer
layouts and fails no more often, both counted over all three sets with a tolerance of 2 %, and against `old` it finishes at
least as many clean layouts and fails no more often. Otherwise the console keeps the better version and the owner is told.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import re
import sys
import time
from unittest.mock import patch
import zlib

import numpy as np

SEED = 20261270
SETS = {"tray": 100, "lift": 80, "noisy": 100}
WAYS = ("old", "shift", "new")
TRAY = (.355, -.12)
OUT = Path(__file__).resolve().parents[2] / "research/reports/20261224-console-tolerant.json"


def session_for(row, way):
    from first_robots.mug_session import MugSession, TrayScene

    s = MugSession(None, row["yaw"], tray=TrayScene(TRAY), continuous_heading=True, staged=True, tolerant=way != "old")
    if way == "shift":
        for part, close in (("body", .7), ("handle", .15)):
            s.config["fixture"][part]["close_rad"] = close
    s.config["fixture"]["source_xy_m"] = [v / 1000 for v in row["xy"]]
    return s


def run(job):
    from first_robots import mug_session as ms
    from research.protocols import depth_noise as dn
    from research.protocols.turn_advice_check import gap_mm

    row, way = job
    begin, out = time.perf_counter(), dict(way=way, set=row["set"], seed=row["seed"])
    plain = ms.capture_mug_depth
    wrong = dn.draw_calibration(np.random.default_rng([row["seed"], 0]), .002, .2)

    def camera(task, xy, yaw):
        """The same still scene gives the same picture, so looking twice is not a change."""
        rng = np.random.default_rng([row["seed"], zlib.crc32(repr((list(xy), yaw)).encode())])
        return dn.shoot(plain(task, xy, yaw), rng, 1., 3, wrong)

    with patch.object(ms, "capture_mug_depth", camera if row["set"] == "noisy" else plain):
        s = session_for(row, way)
        reply = s.turn("把杯子拿起来" if row["set"] == "lift" else "把带把手的杯子放到托盘里")
        out["first"] = reply["status"]
        advice = re.search(r"把(逆|顺)时针转约 (\d+)°", reply["message"])
        if reply["status"] == "blocked" and advice:
            (x, y), (dx, dy, da) = row["xy"], row["off"]
            turn = int(advice[2]) * (1 if advice[1] == "逆" else -1)
            yaw = (row["yaw"] + turn + da) % 360
            if gap_mm(x + dx, y + dy, yaw) <= 0:
                dy = abs(dy)
            s.yaw, s.config["fixture"]["source_xy_m"] = yaw, [(x + dx) / 1000, (y + dy) / 1000]
            out["turn"] = turn
            reply = s.turn("重新观察")
        steps = [None] + (["向上移 2 厘米", row["then"]] if row["set"] == "lift" else [])
        for text in steps:
            if text:
                reply = s.turn(text)
            if not s.plan:
                out.update(end="refused", why=reply["status"], message=reply["message"], step=text)
                break
            out["part"] = s.plan.part
            reply = s.confirm(s.plan)
            if reply["status"] not in ("completed", "holding"):
                out.update(end="failed", why=reply.get("report", {}).get("reason", reply["status"]), step=text)
                break
        else:
            out.update(end="done", off_mm=round(1000 * reply["report"]["evaluation_only_radial_error_to_b_m"], 1))
    return dict(out, seconds=round(time.perf_counter() - begin, 1))


def layouts(name, count):
    from research.protocols.turn_advice_check import gap_mm

    rng, rows = random.Random(f"{SEED}-{name}"), []
    while len(rows) < count:
        x, y, yaw = round(rng.uniform(320, 390), 1), round(rng.uniform(-30, 30), 1), round(rng.uniform(-20, 200) % 360, 1)
        off, then = (rng.choice((-3, 3)), rng.choice((-3, 3)), rng.choice((-4, 4))), rng.choice(("放进托盘", "放回原位"))
        if gap_mm(x, y, yaw) > 0:
            rows.append(dict(set=name, seed=SEED + 1000 * list(SETS).index(name) + len(rows), xy=[x, y], yaw=yaw, off=off, then=then))
    return rows


def tally(rows):
    ends = Counter(r["end"] for r in rows)
    return dict(layouts=len(rows), done=ends["done"], failed=ends["failed"], refused=ends["refused"],
                first_look_ready=sum(r["first"] == "ready" for r in rows),
                off_mm=float(np.median([r["off_mm"] for r in rows if "off_mm" in r] or [0])),
                why=Counter((r["why"] if r["end"] == "failed" else r.get("message", "")[:40]) + f"@{r['step'] or '第一步'}" for r in rows if r["end"] != "done"))


if __name__ == "__main__":
    name = sys.argv[1]  # One set per call, so a stop loses little.
    begin, smoke = time.time(), "--smoke" in sys.argv
    if smoke:
        SEED = 5
    rows = layouts(name, 6 if smoke else SETS[name])
    with ProcessPoolExecutor(20) as pool:
        got = list(pool.map(run, [(r, w) for r in rows for w in WAYS]))
    summary = {w: tally([g for g in got if g["way"] == w]) for w in WAYS}
    print(name, round(time.time() - begin), "s")
    for w, v in summary.items():
        print("  ", w, json.dumps(v, ensure_ascii=False))
    if not smoke:
        store = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else dict(seed=SEED, summary={}, layouts={}, rows=[])
        assert name not in store["summary"], "already run"
        store["summary"][name], store["layouts"][name] = summary, rows
        store["rows"] += got
        OUT.write_text(json.dumps(store, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
