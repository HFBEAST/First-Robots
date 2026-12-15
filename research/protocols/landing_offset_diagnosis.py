"""Read-only split of tray landing offsets from preserved traces. No simulation, model or new run.

Usage: python -X utf8 -m research.protocols.landing_offset_diagnosis
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRACES = ("EXP-20261215-021-mug-tray", "EXP-20261215-022-mug-tray-dialogue", "EXP-20261215-025-mug-tray-placement")


def _yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))


def _rotate(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def split(trace):
    """Return offset parts in mm. Planning holds the grasp offset fixed in world XY."""
    phase, cup, site, qpos = trace["phase"], trace["cylinder_center_m"][:, :2], trace["site_world_m"][:, :2], trace["qpos"]
    grasp, lower = np.where(phase == "close")[0][-1], np.where(phase == "lower")[0][-1]
    offset = cup[grasp] - site[grasp]
    planned = site[lower] + offset
    heading = -(qpos[lower, 0] - qpos[grasp, 0])  # shoulder pan is negative for counter-clockwise turns here
    cup_turn = (_yaw(qpos[lower, 9:13]) - _yaw(qpos[grasp, 9:13]) + np.pi) % (2 * np.pi) - np.pi
    rigid = site[lower] + _rotate(offset, heading)
    mm = lambda a, b: float(np.linalg.norm(a - b) * 1000)
    return dict(grasp_offset_mm=float(np.linalg.norm(offset) * 1000), heading_deg=float(np.degrees(heading)),
                cup_turn_deg=float(np.degrees(cup_turn)), heading_mm=mm(rigid, planned), sag_mm=mm(cup[lower], rigid),
                release_mm=mm(cup[-1], cup[lower]), total_mm=mm(cup[-1], planned))


def main():
    rows = {}
    for run in TRACES:
        for path in sorted((ROOT / "research/artifacts" / run).glob("*.npz")):
            rows[f"{run}/{path.stem}"] = split(np.load(path))
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
