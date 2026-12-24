"""Side check, written after round 2: with perfect cameras and the console's own recognition, do the shifted grasp points cost anything?

120 new layouts, tray task, same advice and person as trust_centred.py. Expected: both finish at least 95 %, difference under 3 layouts.
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

SEED, COUNT = 20261231, 120
OUT = Path(__file__).resolve().parents[2] / "research/reports/20261224-centred-grasp-clean-check.json"


def see(pose):
    from first_robots import mug_vision
    from research.protocols.turn_advice_check import TRAY

    task = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
    seen = mug_vision.estimate_handle_heading(mug_vision.capture_mug_depth(dict(task, tray_xy_m=TRAY, tile=None), [pose[0] / 1000, pose[1] / 1000], pose[2]), with_tray=True)
    return dict(seen, yaw=seen["heading_deg"])


def run(row):
    from research.protocols import trust_centred as t

    pose, out = [*row["cup_mm"], row["yaw_deg"]], dict(row)
    for name in ("now", "centred"):
        try:
            seen = see(pose)
            found, turn = t.plans(seen, pose, name == "centred"), None
            if not found:
                turn = t.advise(seen, name == "centred")
                if turn is not None:
                    moved = t.placed_by_person(row, turn)
                    found = t.plans(see(moved), moved, name == "centred")
            out[name] = dict(turn=turn, plan=found[0] if found else None)
        except ValueError as e:
            out[name] = dict(unseen=str(e), plan=None)
    return out


if __name__ == "__main__":
    from research.protocols.turn_advice_check import gap_mm

    rng, rows = random.Random(SEED), []
    while len(rows) < COUNT:
        x, y, yaw = round(rng.uniform(320, 390), 1), round(rng.uniform(-30, 30), 1), round(rng.uniform(-20, 200) % 360, 1)
        off = rng.choice((-3, 3)), rng.choice((-3, 3)), rng.choice((-4, 4))
        if gap_mm(x, y, yaw) > 0:
            rows.append(dict(cup_mm=[x, y], yaw_deg=yaw, off=off))
    with ProcessPoolExecutor(20) as pool:
        rows = list(pool.map(run, rows))
    summary = {}
    for name in ("now", "centred"):
        plans = [r[name]["plan"] for r in rows if r[name]["plan"]]
        summary[name] = dict(layouts=len(rows), ready=len(plans), finished=sum(p["done"] for p in plans), failed=[p["reason"] for p in plans if not p["done"]],
                             ready_at_first_look=sum(bool(r[name]["plan"]) and not r[name].get("turn") for r in rows), unseen=sum("unseen" in r[name] for r in rows))
    OUT.write_text(json.dumps(dict(seed=SEED, summary=summary, rows=rows), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False))
