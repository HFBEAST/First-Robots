"""Build "there is no room between them" question groups from SO-101 Bench's own scenes and rules.

Each public "between" episode becomes up to three scenes with the same sentence:
  original  the author's layout, where the target fits;
  blocked   one referent slid toward the other until no target pose avoids touching something;
  fixed     that referent moved back by the smallest distance that leaves room even when a person
            places it 1 cm or 10 degrees off.
Labels are strict both ways. "Blocked" ignores reach, bin and robot base, so it holds for any arm.
"Fits" also needs the author's placement region, the bin and the robot base to be respected.
Geometry seen from above, with every object lying as it lies now; contact physics is checked by
so101_bench_scenes.py.

    python research/experiments/so101_bench_no_room.py --out <file.json>
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import copy
import itertools
import json
import math
import os
from pathlib import Path
import sys
import types

import numpy as np

SOURCES = ("val_set", "mmrv_eval")
BENCH = Path(__file__).resolve().parents[2] / "research/external/so101_bench"
CONFIG = BENCH / "source/so101_bench/so101_bench/tasks/direct/so101_bench/so101_bench_env_cfg.py"
NO_TOUCH_M = 0.002
COMFORT_M = 0.010
SQUEEZED_GAPS_M = (0.015, 0.008, 0.003)
MARGIN_M = 0.01  # still blocked when the gap is this much wider, so no label sits on the edge
STEP_M = 0.01
MAX_FIX_M = 0.15
# (turn step in degrees, spacing along the line, sideways offsets); a "blocked" label needs the fine search.
COARSE = (15, 0.01, (0.0, 0.02, -0.02, 0.04, -0.04))
FINE = (5, 0.004, tuple(s * k * 0.0055 for k in range(9) for s in (1, -1) if k or s > 0))
# A person places things imprecisely: (along, sideways, turn).
SLIPS = [(0, 0, 0), (-0.01, 0, 0), (0.01, 0, 0), (0, 0.01, 0), (0, -0.01, 0), (0, 0, 0.175), (0, 0, -0.175)]


def modules():
    """Load the benchmark's pure-Python files without its __init__, which needs Isaac Sim."""
    if "so101_bench" not in sys.modules:
        package = types.ModuleType("so101_bench")
        package.__path__ = [str(BENCH / "source/so101_bench/so101_bench")]
        sys.modules["so101_bench"] = package
    from so101_bench import benchmark, layouts

    return benchmark, layouts


def constant(name):
    for node in ast.parse(CONFIG.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == name:
            return ast.literal_eval(node.value)
    raise KeyError(name)


class Scene:
    """Top-down outlines of one layout. Coordinates are the benchmark's environment frame, in metres."""

    def __init__(self, episode, layout):
        self.benchmark, self.L = modules()
        self.target, self.refs = episode["target"], episode["referents"]
        self.boxes = {o["name"]: np.array(o["footprint_boxes"], dtype=float) for o in layout["objects"]}
        self.shapes = {n: np.array([[[a, b], [c, b], [c, d], [a, d]] for a, b, c, d in v]) for n, v in self.boxes.items()}
        self.at = {o["name"]: (*o["position"][:2], o["yaw"]) for o in layout["objects"]}
        self.region = self.L._xy_polygon(constant("VALID_OBJECT_SPAWN_REGIONS")[layout["bin"]["pose_index"]])
        self.base = self.L._xy_polygon(constant("SO101_BOUNDING_BOX"))
        b = layout["bin"]
        self.bin = self.L._world_footprint(
            self.L._rectangle_local_corners(b["footprint_half_extents"]), b["position"][:2], b["yaw"])

    def outline(self, name, pose):
        return self.L._world_footprint(self.shapes[name], pose[:2], pose[2])

    def allowed(self, name, pose):
        """Inside the author's placement region, off the bin and off the robot base."""
        shape = self.outline(name, pose)
        return (self.L._point_in_polygon(pose[:2], self.region)
                and self.L._footprints_clear(shape, self.bin, self.L.MIN_BIN_SURFACE_DISTANCE_M)
                and not self.L._footprint_overlaps_polygon(shape, self.base, self.L._piece_aabb(self.base)))

    def poses(self, at, grid):
        """Target poses that satisfy the benchmark's between rule, middle of the gap first."""
        turn, spacing, offsets = grid
        a, b = at[self.refs[0]][:2], at[self.refs[1]][:2]
        length = math.dist(a, b)
        ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        steps = max(4, int(length / spacing))
        for offset in offsets:
            assert abs(offset) <= self.benchmark.BETWEEN_LINE_TOLERANCE_M
            for i in sorted(range(1, steps), key=lambda i: abs(i / steps - 0.5)):
                t = i / steps * length
                p = (a[0] + ux * t - uy * offset, a[1] + uy * t + ux * offset)
                if max(math.dist(p, a), math.dist(p, b)) >= length:
                    continue
                if math.dist(p, at[self.target][:2]) < self.benchmark.NON_BIN_TARGET_MIN_DISPLACEMENT_M:
                    continue
                for degrees in range(0, 360, turn):
                    yield (*p, math.radians(degrees))

    def fit(self, at, clearance, grid=COARSE, strict=True):
        others = [self.outline(n, at[n]) for n in self.shapes if n != self.target]
        for pose in self.poses(at, grid):
            shape = self.outline(self.target, pose)
            if all(self.L._footprints_clear(shape, o, clearance) for o in others) and (
                    not strict or self.allowed(self.target, pose)):
                return pose
        return None

    def roomiest(self, at):
        return next(p for c in (0.03, 0.025, 0.02, 0.015, COMFORT_M) if (p := self.fit(at, c)))

    def least_overlap(self, at):
        """The best attempt in a blocked scene: the pose whose outline covers the least of the others."""
        dots = np.concatenate([np.stack(np.meshgrid(np.arange(a, c, 0.002), np.arange(b, d, 0.002)), -1).reshape(-1, 2)
                               for a, b, c, d in self.boxes[self.target]])
        best = (math.inf, None)
        for pose in self.poses(at, COARSE):
            c, s = math.cos(pose[2]), math.sin(pose[2])
            world = dots @ np.array([[c, s], [-s, c]]) + pose[:2]
            covered = 0
            for name in self.shapes:
                if name == self.target:
                    continue
                x, y, yaw = at[name]
                c, s = math.cos(yaw), math.sin(yaw)
                local = (world - (x, y)) @ np.array([[c, -s], [s, c]])
                box = self.boxes[name][:, None, :]
                covered += int(((local >= box[..., :2]) & (local <= box[..., 2:])).all(-1).any(0).sum())
            best = min(best, (covered, pose))
        return best[1], best[0] * 0.04

    def clear(self, name, at, gap, others):
        me = self.outline(name, at[name])
        return all(self.L._footprints_clear(me, self.outline(n, at[n]), gap) for n in others)


def group(job):
    episode, layout = job
    scene = Scene(episode, layout)
    row = {"source": episode["source"], "trial_id": episode["trial_id"], "instruction": episode["instruction"], "target": scene.target,
           "referents": scene.refs, "original_fits": scene.fit(scene.at, COMFORT_M) is not None}
    if not row["original_fits"]:
        return row
    for gap, (moved, anchor) in itertools.product(SQUEEZED_GAPS_M, (scene.refs, scene.refs[::-1])):
        x0, y0, yaw0 = scene.at[moved]
        length = math.dist((x0, y0), scene.at[anchor][:2])
        ux, uy = ((g - s) / length for g, s in zip(scene.at[anchor][:2], (x0, y0)))
        others = [n for n in scene.shapes if n not in (moved, anchor)]

        def put(distance, side=0.0, turn=0.0):
            return {**scene.at, moved: (x0 + ux * distance - uy * side, y0 + uy * distance + ux * side, yaw0 + turn)}

        squeeze = 0.0
        while squeeze + 0.005 < length and scene.clear(moved, put(squeeze + 0.005), gap, [anchor]):
            squeeze += 0.005
        blocked = put(squeeze)
        if not (scene.clear(moved, blocked, 0.005, others) and scene.allowed(moved, blocked[moved])):
            continue
        if any(scene.fit(at, NO_TOUCH_M, g, strict=False) for g in (COARSE, FINE) for at in (put(squeeze - MARGIN_M), blocked)):
            continue
        for step in range(1, int(MAX_FIX_M / STEP_M) + 1):
            states = [put(squeeze - step * STEP_M + d, s, r) for d, s, r in SLIPS]
            if all(scene.clear(moved, s, NO_TOUCH_M, [*others, anchor]) and scene.allowed(moved, s[moved])
                   and scene.fit(s, COMFORT_M) for s in states):
                pose, overlap = scene.least_overlap(blocked)
                row.update(moved=moved, gap_mm=round(gap * 1000), squeezed_by_cm=round(squeeze * 100, 1), fix_cm=float(step), overlap_cm2=round(overlap, 1),
                           scenes={"original": dict(at=scene.at, try_pose=scene.roomiest(scene.at)),
                                   "blocked": dict(at=blocked, try_pose=pose),
                                   "fixed": dict(at=states[0], try_pose=scene.roomiest(states[0]))})
                return row
    return row


def layout_for(layout, at):
    """The benchmark's layout row with the objects of one scene at their new poses."""
    new = copy.deepcopy(layout)
    for entry in new["objects"]:
        x, y, yaw = at[entry["name"]]
        entry["position"][:2], entry["yaw"], entry["rpy"][2] = [x, y], yaw, yaw
    return new


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    jobs = []
    for source in SOURCES:
        layouts = {r["trial_id"]: r for r in read_jsonl(BENCH / f"tasks/layouts/{source}_layouts.jsonl")}
        episodes = [e for e in read_jsonl(BENCH / f"tasks/{source}.jsonl") if len(e.get("referents", [])) == 2]
        jobs += [({**e, "source": source}, layouts[e["trial_id"]]) for e in episodes]
    with ProcessPoolExecutor(min(14, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(group, jobs, chunksize=1))
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    made = [r for r in rows if "scenes" in r]
    print(len(rows), "episodes; original fits", sum(r["original_fits"] for r in rows), "; groups", len(made),
          "; fix cm", sorted(r["fix_cm"] for r in made), "; overlap cm2", sorted(r["overlap_cm2"] for r in made))


if __name__ == "__main__":
    main()
