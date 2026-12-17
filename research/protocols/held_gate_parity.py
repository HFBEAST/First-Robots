"""Check that the product opt-in held check equals the research gate validated in 047-050.

Read-only engineering acceptance for CHG-20261217-014. For registered 049 cells, the product controller with
``held_check`` and the research replica with the 047 ensemble gate must give the same reason (codes renamed),
the same stop payload and identical traces. Without the flag, the product must still equal the pre-change
controller (the research replica, verified bit for bit in 049). Usage: python -B -X utf8 -m research.protocols.held_gate_parity
"""
import json
import sys

import numpy as np

from first_robots import held_prediction
from research.protocols.mug_gated_regrid import ensemble_gate, episode, same_run
from research.protocols.mug_held_prediction import fixture_for
from research.protocols.mug_heading_grasp_map import PARTS
from research.protocols.pick_place_evidence import ROOT, read_json, verified_result

# (heading, part, offset mm, execute in the true scene)
CASES = [(285, "body", [0, 0], False), (285, "body", [0, 0], True), (270, "body", [0, 2], False),
         (270, "body", [0, 2], True), (165, "handle", [0, 0], False), (120, "handle", [0, 0], False),
         (30, "body", [0, 0], True), (180, "handle", [0, 0], True)]


def main():
    _, r045 = verified_result("EXP-20261217-045-mug-lateral-search", [])
    base = read_json(ROOT / "config/sim_pick_place.json")
    styles = {k: read_json(ROOT / "config/sim_mug.json")["fixture"][k] for k in PARTS}
    members = [(f, m) for f in (0.5, 1.5) for m in (0.5, 2.0)]
    if tuple(members) != held_prediction.MEMBERS:
        raise SystemExit("Product ensemble differs from 047")
    rows, ok = [], True
    for yaw, part, offset, execute in CASES:
        row = r045["conditions"][f"yaw_{yaw}"]
        est = dict(center_xy_m=row["center_xy_m"], heading_deg=row["heading_deg"],
                   tray=dict(center_xy_m=row["tray_est_xy_m"], landing_x_m=[row["tray_est_xy_m"][0]]))
        tray = row["tray_xy_m"] if execute else row["tray_est_xy_m"]
        physical = ([0.355, 0.0], yaw) if execute else None
        fixture = fixture_for(styles, est, part, *offset)
        product = episode(dict(base, held_check=True), est, part, fixture, tray, physical, product=True)
        gate = ensemble_gate(members, part, base["motion"])
        research = episode(base, est, part, fixture, tray, physical, gate=gate)
        (_, rp, tp), (_, rr, tr) = product, research
        same_reason = rp["reason"].replace("held_contact_predicted", "gate_predicted_contact") == rr["reason"]
        stop_p = rp["phase_checkpoints"][-1].get("held_prediction") if rp["phase_checkpoints"] else None
        stop_r = rr["phase_checkpoints"][-1].get("gate") if rr["phase_checkpoints"] else None
        same_stop = (stop_p is None) == (stop_r is None) and (stop_p is None or all(
            stop_p[k] == stop_r[k] for k in ("friction", "mass", "event", "step", "blocking_contacts")))
        same_trace = tp.keys() == tr.keys() and all(np.array_equal(tp[k], tr[k]) for k in tp)
        default_unchanged = same_run(episode(base, est, part, fixture, tray, physical, product=True),
                                     episode(base, est, part, fixture, tray, physical))
        passed = same_reason and same_stop and same_trace and default_unchanged
        ok &= passed
        rows.append(dict(yaw=yaw, part=part, offset_mm=offset, execute=execute, reason=rp["reason"],
                         default_unchanged=default_unchanged, passed=passed))
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    print("ALL_EQUAL" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
