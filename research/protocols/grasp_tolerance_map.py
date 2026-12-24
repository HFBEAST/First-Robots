"""Pilot, not evidence: where does the mug have to be, relative to where the robot thinks it is, for the run to finish?

No camera. Plan on the exact pose, then run the same plan with the mug moved over a grid. If the finishing area is not
centred on zero, the fixed grasp offsets in config/sim_mug.json sit near an edge and a small shift would add tolerance.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

DX, DY = range(-10, 9, 2), range(8, -19, -2)
GRID = [(dx, dy) for dy in DY for dx in DX]
SPOTS = [(345, 0), (370, 0), (345, 20), (370, 20)]
CASES = [("杯身", a) for a in (0, 25, 50)] + [("杯把", a) for a in (170, 185)]  # Heading in degrees
OUT = Path(__file__).resolve().parents[2] / "research/reports/20261224-grasp-tolerance-map.json"


def run(job):
    from first_robots.mug_session import MugSession, Plan, TrayScene, placed
    from research.protocols.turn_advice_check import TRAY

    part, yaw, (x, y), (dx, dy) = job
    session = MugSession(None, yaw, tray=TrayScene(TRAY), continuous_heading=True, staged=True)
    session.config["fixture"]["source_xy_m"] = [(x + dx) / 1000, (y + dy) / 1000]
    report = session.simulate(Plan(0, float(yaw), "托盘", part, (x / 1000, y / 1000), TRAY, None, TRAY[0]), execute=True)[1]
    phases = report["phase_checkpoints"]
    return dict(part=part, yaw=yaw, cup_mm=[x, y], moved_mm=[dx, dy], done=bool(placed(report, part)), reason=report["reason"],
                contacts=[c[:2] for c in (phases[-1].get("blocking_contacts") or [])[:3]] if phases else [])


if __name__ == "__main__":
    old = json.loads(OUT.read_text(encoding="utf-8"))["rows"] if OUT.exists() else []
    key = lambda part, yaw, spot, move: (part, yaw, *spot, *move)
    have = {key(r["part"], r["yaw"], r["cup_mm"], r["moved_mm"]) for r in old}
    jobs = [j for j in ((part, yaw, spot, move) for part, yaw in CASES for spot in SPOTS for move in GRID) if key(*j) not in have]
    with ProcessPoolExecutor(20) as pool:
        rows = old + list(pool.map(run, jobs, chunksize=4))
    OUT.write_text(json.dumps(dict(rows=rows), ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for part, yaw in CASES:
        mine = [r for r in rows if r["part"] == part and r["yaw"] == yaw]
        print("body" if part == "杯身" else "handle", yaw, "finished of", len(SPOTS), "spots; columns dx", *DX)
        for dy in DY:
            print("   dy %3d " % dy, *(sum(r["done"] for r in mine if r["moved_mm"] == [dx, dy]) for dx in DX))
        good = np.array([r["moved_mm"] for r in mine if r["done"]])
        print("   centre of finishing area", good.mean(0).round(1) if len(good) else None)
        why = lambda r: r["reason"].split("_", 1)[-1] + " " + " / ".join(map(str, r["contacts"][0] if r["contacts"] else []))
        print("   ", Counter(why(r) for r in mine if not r["done"]).most_common(6))
