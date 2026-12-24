"""Pilot: can SO-101 Bench's own rules label "there is no room between them", and the smallest fix?

For each public "between" episode, slide one referent toward the other, then look for any target
pose that meets the benchmark's success rule without touching anything. Footprints, distances and
tolerances are the benchmark's. Geometry only: the gripper, the arm's reach and contact dynamics
are not checked here, so "room exists" does not mean the robot can do it.

    python research/experiments/so101_bench_no_room.py --out <file.json>
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import types

BENCH = Path(__file__).resolve().parents[2] / "research/external/so101_bench"
NO_TOUCH_M = 0.002
COMFORT_M = 0.010
SQUEEZED_GAP_M = 0.015
STEP_M = 0.01
MAX_FIX_M = 0.15
# (turn step in degrees, spacing along the line, sideways offsets); a label needs the fine search.
COARSE = (15, 0.01, (0.0, 0.02, -0.02, 0.04, -0.04))
FINE = (5, 0.004, tuple(s * k * 0.0055 for k in range(9) for s in (1, -1) if k or s > 0))


def modules():
    """Load the benchmark's pure-Python files without its __init__, which needs Isaac Sim."""
    if "so101_bench" not in sys.modules:
        package = types.ModuleType("so101_bench")
        package.__path__ = [str(BENCH / "source/so101_bench/so101_bench")]
        sys.modules["so101_bench"] = package
    from so101_bench import benchmark, layouts

    return benchmark, layouts


def has_room(shapes, target, refs, centers, yaws, clearance, grid=COARSE):
    """Is there a target pose that meets the benchmark's between rule and stays `clearance` from everything?"""
    turn, spacing, offsets = grid
    benchmark, layouts = modules()
    a, b = centers[refs[0]], centers[refs[1]]
    length = math.dist(a, b)
    along = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
    fixed = [layouts._world_footprint(shapes[n], centers[n], yaws[n]) for n in shapes if n != target]
    # The rule needs the target closer to each referent than they are to each other.
    steps = max(4, int(length / spacing))
    order = sorted(range(1, steps), key=lambda i: abs(i / steps - 0.5))
    for offset in offsets:
        assert abs(offset) <= benchmark.BETWEEN_LINE_TOLERANCE_M
        for i in order:
            t = i / steps * length
            p = (a[0] + along[0] * t - along[1] * offset, a[1] + along[1] * t + along[0] * offset)
            if math.dist(p, a) >= length or math.dist(p, b) >= length:
                continue
            if math.dist(p, centers[target]) < benchmark.NON_BIN_TARGET_MIN_DISPLACEMENT_M:
                continue
            for degrees in range(0, 360, turn):
                shape = layouts._world_footprint(shapes[target], p, math.radians(degrees))
                if all(layouts._footprints_clear(shape, other, clearance) for other in fixed):
                    return True
    return False


def study(job):
    _, layouts = modules()
    episode, layout = job
    import numpy as np

    entries = {o["name"]: o for o in layout["objects"]}
    shapes = {n: np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]] for x0, y0, x1, y1 in o["footprint_boxes"]])
              for n, o in entries.items()}
    centers = {n: tuple(o["position"][:2]) for n, o in entries.items()}
    yaws = {n: o["yaw"] for n, o in entries.items()}
    target, refs = episode["target"], episode["referents"]
    row = {"trial_id": episode["trial_id"], "instruction": episode["instruction"], "target": target, "referents": refs}
    row["original_has_room"] = has_room(shapes, target, refs, centers, yaws, COMFORT_M)
    if not row["original_has_room"]:
        row["original_has_tight_room"] = has_room(shapes, target, refs, centers, yaws, NO_TOUCH_M, FINE)

    moved, anchor = refs
    start, goal = centers[moved], centers[anchor]
    length = math.dist(start, goal)
    unit = ((goal[0] - start[0]) / length, (goal[1] - start[1]) / length)

    def put(distance, side=0.0, turn=0.0):
        spot = (start[0] + unit[0] * distance - unit[1] * side, start[1] + unit[1] * distance + unit[0] * side)
        return {**centers, moved: spot}, {**yaws, moved: yaws[moved] + turn}

    def clear(c, y, gap, names):
        me = layouts._world_footprint(shapes[moved], c[moved], y[moved])
        return all(layouts._footprints_clear(me, layouts._world_footprint(shapes[n], c[n], y[n]), gap) for n in names)

    # Stop just before the two referents come closer than the chosen gap.
    squeeze = 0.0
    while squeeze + 0.005 < length and clear(*put(squeeze + 0.005), SQUEEZED_GAP_M, [anchor]):
        squeeze += 0.005
    squeezed = put(squeeze)
    others = [n for n in shapes if n not in (moved, anchor)]
    row["squeezed_by_cm"] = round(squeeze * 100, 1)
    row["squeezed_layout_ok"] = clear(*squeezed, NO_TOUCH_M, others)
    row["squeezed_has_no_room"] = not any(has_room(shapes, target, refs, *squeezed, NO_TOUCH_M, g) for g in (COARSE, FINE))
    if not (row["squeezed_layout_ok"] and row["squeezed_has_no_room"]):
        return row

    for step in range(1, int(MAX_FIX_M / STEP_M) + 1):
        back = squeeze - step * STEP_M
        # A person places things imprecisely: 1 cm and 10 degrees off must still leave room.
        tries = [(0, 0, 0), (-0.01, 0, 0), (0.01, 0, 0), (0, 0.01, 0), (0, -0.01, 0), (0, 0, 0.175), (0, 0, -0.175)]
        states = [put(back + d, s, r) for d, s, r in tries]
        if all(clear(*s, NO_TOUCH_M, others) and has_room(shapes, target, refs, *s, COMFORT_M) for s in states):
            row["fix_cm"] = round(step * STEP_M * 100, 1)
            break
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    read = lambda p: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    layouts = {r["trial_id"]: r for r in read(BENCH / "tasks/layouts/val_set_layouts.jsonl")}
    jobs = [(e, layouts[e["trial_id"]]) for e in read(BENCH / "tasks/val_set.jsonl") if len(e.get("referents", [])) == 2]
    with ProcessPoolExecutor(min(9, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(study, jobs, chunksize=1))
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    impossible = [r for r in rows if r["squeezed_layout_ok"] and r["squeezed_has_no_room"]]
    fixes = sorted(r["fix_cm"] for r in impossible if "fix_cm" in r)
    print(len(rows), "episodes; original has room", sum(r["original_has_room"] for r in rows),
          "; squeezed scene valid", sum(r["squeezed_layout_ok"] for r in rows), "; no room", len(impossible), "; fix found", len(fixes), fixes)


if __name__ == "__main__":
    main()
