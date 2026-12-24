"""Last round: how often does a passing preview still end in a collision, over all visible handle headings?

Written before the run. 170 layouts with the mug clear of the tray, handle heading -20 to 200 degrees, tray task, no advice.
Every layout the console calls ready is executed three ways of deciding:
  default    the console as it is
  neighbors  also require the same preview to pass 1 degree and 1 mm either side (6 extra previews), about
             2 to 4 times the largest pose error measured without sensor noise
  held       the existing optional held-object prediction, which may also stop during the run
A good layout is one that finishes under the default. Decision:
  at least 3 default collisions, all avoided, and at most 5 % of good layouts lost -> worth proposing to the owner;
  both qualify -> propose the existing held option, no new code; fewer than 3 collisions -> no change is proposed.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import time

SEED, COUNT, WORKERS = 20261226, 170, 14
OUT = Path(__file__).resolve().parents[2] / "research/reports/20261224-preview-margin-check.json"
NEAR = [(0, 0, 1), (0, 0, -1), (.001, 0, 0), (-.001, 0, 0), (0, .001, 0), (0, -.001, 0)]


def once(row, held):
    from first_robots.mug_session import MugSession, TrayScene
    from research.protocols.turn_advice_check import ASK, TRAY

    session = MugSession(None, row["yaw_deg"], tray=TrayScene(TRAY), continuous_heading=True, staged=True, held_check=held)
    session._turn_advice = lambda *_: "-"  # Not needed here and slow.
    session.config["fixture"]["source_xy_m"] = [v / 1000 for v in row["cup_mm"]]
    begin = time.perf_counter()
    reply = session.turn(ASK[0])
    out = dict(first=reply["status"], seconds=round(time.perf_counter() - begin, 2))
    if not session.plan:
        return out
    plan, seen = session.plan, reply["observation"]
    out["part"] = plan.part
    if not held:
        x, y = seen["center_xy_m"]
        out["neighbors"] = [bool(session._candidate(dict(observation=seen), (seen["yaw"] + a) % 360, (x + dx, y + dy), "托盘", plan.part)[0])
                            for dx, dy, a in NEAR]
    done = session.confirm(plan)
    out.update(done=done["status"], reason=done.get("report", {}).get("reason"))
    return out


def run(row):
    row = dict(row, default=once(row, False))
    if row["default"]["first"] == "ready":
        row["held"] = once(row, True)
    return row


if __name__ == "__main__":
    from research.protocols.turn_advice_check import gap_mm

    rng, layouts = random.Random(SEED), []
    while len(layouts) < COUNT:
        x, y, yaw = round(rng.uniform(320, 390), 1), round(rng.uniform(-30, 30), 1), round(rng.uniform(-20, 200) % 360, 1)
        if gap_mm(x, y, yaw) > 0:
            layouts.append(dict(cup_mm=[x, y], yaw_deg=yaw))
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(run, layouts))
    ready = [r for r in rows if r["default"]["first"] == "ready"]
    good = [r for r in ready if r["default"]["done"] == "completed"]
    bad = [r for r in ready if r["default"]["done"] != "completed"]
    keep = lambda r: all(r["default"]["neighbors"])
    collided = lambda r: str(r["held"].get("reason", "")).startswith("forbidden_actual")
    summary = dict(layouts=len(rows), first=Counter(r["default"]["first"] for r in rows), ready=len(ready), finished=len(good), failed=len(bad),
                   failed_reasons=Counter(r["default"]["reason"] for r in bad),
                   neighbors=dict(failures_still_run=sum(map(keep, bad)), good_lost=sum(not keep(r) for r in good)),
                   held=dict(refused_first=sum(r["held"]["first"] != "ready" for r in ready), stopped_midway=sum(str(r["held"].get("reason", "")).startswith("held_") for r in ready),
                             collisions=sum(map(collided, ready)), good_lost=sum(r["held"].get("done") != "completed" for r in good)),
                   mean_seconds=dict(default=round(sum(r["default"]["seconds"] for r in ready) / max(len(ready), 1), 2),
                                     held=round(sum(r["held"]["seconds"] for r in ready) / max(len(ready), 1), 2)))
    OUT.write_text(json.dumps(dict(seed=SEED, near_m_deg=NEAR, summary=summary, rows=rows), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False))
    for r in bad:
        print(r)
