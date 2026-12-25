"""Acceptance of the console's handling of other things on the table (PD-20261225-29), through the console's own session object.

Two versions on the same new layouts, clean cameras as in the console:
  old  what the console did until now: it refuses while anything else lies on the table, so the person clears all of it
  new  MugSession(clutter=True): plans around things, or names the ones to take away
Sets:
  clear   nothing else on the table; tray tasks and staged lifts. The new mode must not make this worse
  things  1 to 4 boxes and cans from the scene editor at random, 30 to 120 mm high, sometimes right next to the mug
The person follows advice up to ROUNDS times, puts a turned mug down 3 mm and 4 degrees off, and takes named things away.
Asked to clear 2 cm around the mug, the person takes away whatever stands closer than that.

Fixed before the run (`things 80 20261300 --keep`, `clear 60 20261300 --keep`). Accept when all hold:
  1. clear: `new` fails no more often than `old` and finishes at most one layout fewer.
  2. things: no executed run touches a thing, and at most 5 % of the layouts end in a failed run.
  3. things: at least 85 % of the layouts are finished, with at most half of the things taken away. `old` takes all of them.
Pilot on 40 and 20 other layouts, before two messages were reworded: 36 of 40 finished, none failed, 15 of 100 things taken;
clear tables ended the same in both versions, 19 of 20.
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

import numpy as np

ROUNDS = 3
TRAY = (.355, -.12)
OUT = Path(__file__).resolve().parents[2] / "research/reports"


def layouts(name, count, seed):
    from first_robots import mug_things
    from first_robots.mug_demo import THING_FIELDS, solids
    from research.protocols.turn_advice_check import gap_mm

    rng, rows = random.Random(f"{seed}-{name}"), []
    task = dict(json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8")), tray_xy_m=TRAY)
    while len(rows) < count:
        x, y, yaw = round(rng.uniform(320, 390), 1), round(rng.uniform(-30, 30), 1), round(rng.uniform(-20, 200) % 360, 1)
        row = dict(n=len(rows), xy=[x, y], yaw=yaw, off=[rng.choice((-3, 3)), rng.choice((-3, 3)), rng.choice((-4, 4))],
                   lift=len(rows) % 3 == 2, then=rng.choice(("放进托盘", "放回原位")), things=[])
        if gap_mm(x, y, yaw) <= 0:
            continue
        while name == "things" and len(row["things"]) < 1 + len(rows) % 4:
            new = dict(kind=rng.choice(("box", "can")), **{k: rng.randint(*v) for k, v in THING_FIELDS.items()})
            if not mug_things.clash(dict(task, things=solids([*row["things"], new])), [x / 1000, y / 1000], yaw):
                row["things"].append(new)
        rows.append(row)
    return rows


def near_mug(session, gap=.02):
    """Things a person would call closer than 2 cm to the mug."""
    from first_robots import mug_things

    task, xy = dict(session.task, tray_xy_m=None), session.config["fixture"]["source_xy_m"]
    wider = [(k, x, y, z, a + gap, b + gap, c, t) for k, x, y, z, a, b, c, t in session.things]
    return [n for n, thing in enumerate(wider) if "杯子" in (mug_things.clash(dict(task, things=[thing]), xy, session.yaw) or "")]


def run(job):
    from first_robots import mug_session as ms
    from first_robots.mug_demo import named, solids
    from research.protocols.turn_advice_check import gap_mm

    row, way = job
    begin, out = time.perf_counter(), dict(n=row["n"], way=way, lift=row["lift"], there=len(row["things"]), taken=0, turned=0, rounds=0, said=[])
    s = ms.MugSession(None, row["yaw"], tray=ms.TrayScene(TRAY), continuous_heading=True, staged=True, tolerant=True, clutter=way == "new")
    s.config["fixture"]["source_xy_m"], s.things = [v / 1000 for v in row["xy"]], solids(row["things"])
    ask = "把杯子拿起来" if row["lift"] else "把带把手的杯子放到托盘里"
    if way == "old" and row["things"]:
        plain = ms.capture_mug_depth
        with patch.object(ms, "capture_mug_depth", lambda task, xy, yaw: plain(dict(task, things=s.things), xy, yaw)):
            first = s.turn(ask)
        out["first"], out["said"] = first["status"], [first["message"]]
        if first["status"] == "ready":
            return dict(out, end="did not notice")
        out.update(taken=len(s.things), rounds=1)  # It cannot say which one, so all of them go.
        s.things = ()
        reply = s.turn("重新观察")
    else:
        reply = s.turn(ask)
        out["first"] = reply["status"]
    while not s.plan and out["rounds"] < ROUNDS:
        out["said"].append(reply["message"])
        close = near_mug(s) if "空出约 2 cm" in reply["message"] else []
        turn = re.search(r"把(逆|顺)时针转约 (\d+)°", reply["message"])
        gone = named(s) or close
        if not (turn or gone):
            break
        out["rounds"] += 1
        out["taken"] += len(gone)
        s.things = tuple(t for k, t in enumerate(s.things) if k not in gone)
        if turn:
            (x, y), (dx, dy, da) = (1000 * np.array(s.config["fixture"]["source_xy_m"])).tolist(), row["off"]
            yaw = (s.yaw + int(turn[2]) * (1 if turn[1] == "逆" else -1) + da) % 360
            if gap_mm(x + dx, y + dy, yaw) <= 0:
                dy = abs(dy)
            s.yaw, s.config["fixture"]["source_xy_m"] = yaw, [(x + dx) / 1000, (y + dy) / 1000]
            out["turned"] += 1
        reply = s.turn("重新观察")
    for text in [None] + (["向上移 2 厘米", row["then"]] if row["lift"] else []):
        if text:
            reply = s.turn(text)
        if not s.plan:
            out.update(end="refused", why=reply["message"], step=text)
            break
        out["part"] = s.plan.part
        reply = s.confirm(s.plan)
        if reply["status"] not in ("completed", "holding"):
            report = reply.get("report", {})
            blocked = (report.get("phase_checkpoints") or [{}])[-1].get("blocking_contacts", [])
            out.update(end="failed", why=report.get("reason", reply["status"]), step=text, hit=any(str(v).startswith("thing_") for b in blocked for v in b[:2]))
            break
    else:
        out.update(end="done", off_mm=round(1000 * reply["report"]["evaluation_only_radial_error_to_b_m"], 1))
    return dict(out, seconds=round(time.perf_counter() - begin, 1))


def tally(rows):
    ends, good = Counter(r["end"] for r in rows), [r for r in rows if r["end"] == "done"]
    return dict(layouts=len(rows), done=ends["done"], failed=ends["failed"], refused=ends["refused"], did_not_notice=ends["did not notice"],
                hit_a_thing=sum(bool(r.get("hit")) for r in rows), first_ready=sum(r["first"] == "ready" for r in rows),
                done_after_at_most_one=sum(r["rounds"] <= 1 for r in good), things_there=sum(r["there"] for r in rows),
                taken=sum(r["taken"] for r in rows), turned=sum(r["turned"] for r in rows),
                why=dict(Counter((r["why"] if r["end"] == "failed" else r["why"][:46]) + f"@{r['step'] or '第一步'}" for r in rows if r["end"] in ("failed", "refused"))))


if __name__ == "__main__":
    name, count, seed, keep = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), "--keep" in sys.argv
    target, begin = OUT / f"20261225-console-things-{name}.json", time.time()
    if keep and target.exists():
        raise SystemExit("already run")
    rows = layouts(name, count, seed)
    with ProcessPoolExecutor(20) as pool:
        got = list(pool.map(run, [(r, w) for r in rows for w in ("new", "old")]))
    summary = {w: tally([g for g in got if g["way"] == w]) for w in ("old", "new")}
    pairs = Counter((a["end"], b["end"]) for a in got if a["way"] == "old" for b in got if b["way"] == "new" and b["n"] == a["n"])
    summary["old then new"] = {" / ".join(k): v for k, v in pairs.items()}
    print(name, round(time.time() - begin), "s", json.dumps(summary, ensure_ascii=False, indent=1))
    if keep:
        target.write_text(json.dumps(dict(seed=seed, summary=summary, layouts=rows, rows=got), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    else:
        for g in got:
            if g["way"] == "new" and g["end"] != "done":
                print(g["n"], rows[g["n"]]["xy"], rows[g["n"]]["yaw"], rows[g["n"]]["things"], {k: g[k] for k in ("said", "why", "step", "taken", "turned") if k in g})
