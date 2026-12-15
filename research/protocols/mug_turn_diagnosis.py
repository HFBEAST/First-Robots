"""R9 read-only diagnosis: where does the extra mug turn in 030 shift come from?

Replays saved qpos through mj_forward only (no mj_step, no new run). For each trace, compares
the gripper's horizontal heading change (gripperframe x axis, the same axis the side-pose IK uses)
with the mug's yaw change between the last 'close' sample and the last 'lower' sample, and tracks
the mug yaw relative to the gripper through each phase. Usage:

    python -X utf8 -m research.protocols.mug_turn_diagnosis --out <json>
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from first_robots import mug
from research.protocols.pick_place_evidence import ROOT, read_json

RESULT = "research/reports/EXP-20261215-030-mug-zone-compensation.result.json"
TRACES = {
    "030_new": "research/artifacts/EXP-20261215-030-mug-zone-compensation/{}.npz",
    "018_old": "research/artifacts/EXP-20261215-018-mug-joint/{}.npz",
}
CASES = [("030_new", n) for n in ("gold", "handle", "shift", "reverse", "yi_body")] + \
        [("018_old", n) for n in ("gold", "handle", "shift", "reverse")]


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def quat_yaw(q):
    w, x, y, z = q
    return math.degrees(math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z)))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diagnose(model, data, trace):
    site = model.site("gripperframe").id
    phase, qpos = trace["phase"], trace["qpos"]
    heading, tilt, mug_yaw = [], [], []
    for q in qpos:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        axis = data.site_xmat[site].reshape(3, 3)[:, 0]
        heading.append(math.degrees(math.atan2(axis[1], axis[0])))
        tilt.append(math.degrees(math.asin(max(-1.0, min(1.0, axis[2])))))
        mug_yaw.append(quat_yaw(q[9:13]))
    heading, tilt, mug_yaw = map(np.array, (heading, tilt, mug_yaw))
    rel = np.array([wrap(m - h) for m, h in zip(mug_yaw, heading)])
    grasp, lower = np.where(phase == "close")[0][-1], np.where(phase == "lower")[0][-1]
    phases = []
    for name in dict.fromkeys(phase.tolist()):
        idx = np.where(phase == name)[0]
        phases.append(dict(phase=name, end_heading_deg=float(heading[idx[-1]]), end_mug_yaw_deg=float(mug_yaw[idx[-1]]),
                           end_relative_deg=float(rel[idx[-1]]), max_abs_tilt_deg=float(np.max(np.abs(tilt[idx])))))
    return dict(
        grasp_index=int(grasp), lower_index=int(lower),
        gripper_heading_grasp_deg=float(heading[grasp]), gripper_heading_lower_deg=float(heading[lower]),
        gripper_turn_deg=float(wrap(heading[lower] - heading[grasp])),
        mug_turn_deg=float(wrap(mug_yaw[lower] - mug_yaw[grasp])),
        slip_in_grip_deg=float(wrap(rel[lower] - rel[grasp])),
        max_abs_tilt_close_to_lower_deg=float(np.max(np.abs(tilt[grasp:lower + 1]))),
        phases=phases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    result = read_json(ROOT / RESULT)
    conditions = result["observations"]["conditions"]
    task = read_json(ROOT / "config/sim_pick_place.json")
    model, data = mug.scene(ROOT / task["model"], task, 0)
    rows, inputs = {}, {RESULT: sha256(ROOT / RESULT)}
    for source, name in CASES:
        rel_path = TRACES[source].format(name)
        path = ROOT / rel_path
        inputs[rel_path] = sha256(path)
        trace = np.load(path)
        if trace["qpos"].shape[1] != model.nq:
            raise SystemExit(f"{rel_path}: qpos width {trace['qpos'].shape[1]} != model.nq {model.nq}")
        row = diagnose(model, data, trace)
        arm = "new" if source == "030_new" else "old"
        reported = conditions[name][arm]
        row["reported_mug_turn_deg"] = reported["mug_turn_deg"]
        row["reported_rigid_mm"] = reported["rigid_mm"]
        comp = reported.get("compensation")
        if comp:
            row["ik_expected_turn_deg"] = comp["place_heading_deg"] - comp["grasp_heading_deg"]
            row["ik_grasp_heading_deg"] = comp["grasp_heading_deg"]
            row["ik_place_heading_deg"] = comp["place_heading_deg"]
        rows[f"{source}/{name}"] = row
        print(f"{source}/{name}: gripper {row['gripper_turn_deg']:.2f} mug {row['mug_turn_deg']:.2f} "
              f"slip {row['slip_in_grip_deg']:.2f} ik {row.get('ik_expected_turn_deg', float('nan')):.2f}", flush=True)
    out.write_text(json.dumps(dict(
        purpose="R9 read-only replay of saved 030/018 traces with mj_forward; no mj_step, no new run.",
        method="gripper heading = atan2 of gripperframe x axis (same axis as side-pose IK); mug yaw from free-joint quaternion; "
               "turn = last 'lower' sample minus last 'close' sample; slip = change of (mug yaw - gripper heading).",
        model=task["model"], inputs=inputs, cases=rows), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
