"""Frozen evidence for one handled mug. The product never reads this protocol."""
from pathlib import Path

import numpy as np

from research.protocols import mug
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def physical(params, out, recorder):
    task = params["task"]
    cases = params["experiment"]["cases"]
    rows = []
    for yaw, part in cases:
        name = f"{yaw}-{part}"
        row = {"id": name, "yaw": yaw, "part": part}
        rows.append(row)
        try:
            facts, report, trace = mug.trial(ROOT / task["model"], task, yaw, part, params["fixture"])
            row.update(facts=facts, report=report)
            if trace:
                file = out / f"{name}.npz"
                np.savez_compressed(file, **trace)
                recorder.add_artifact(file)
                row["trace"] = file.relative_to(ROOT).as_posix()
            if report["completed"]:
                pts = {s["phase"]: s for s in report["phase_checkpoints"]}
                row["checks"] = {
                    "full": len(trace["qpos"]) == 5810 and len(trace) == 10,
                    "selected_contact": all(pts[p]["contacts"]["mug_contact"]
                        and all(g.startswith(part + "_") for g in pts[p]["contacts"]["mug_contact"])
                        and all(pts[p]["contacts"][j] > 0 for j in mug.JAW.values()) for p in ("close","lift","transfer")),
                    "lifted": all(pts[p]["cylinder_bottom_z_m"] > 0 and pts[p]["contacts"]["floor_support_force_n"] == 0
                                  for p in ("lift","transfer")),
                    "placed": report["region_b_contains_cylinder"] and report["released_on_support"]
                }
            else:
                row["checks"] = {
                    "outside_required_successes": name not in ("0-body", "180-handle"),
                    "collision_stop": report["reason"] == "forbidden_sampled_penetration:descend"
                        and bool(report["phase_checkpoints"][-1].get("blocking_contacts"))
                        and "close" not in trace["phase"]
                }
            row["passed"] = all(row["checks"].values())
            print(name, report["reason"], row["checks"], flush=True)
        except Exception as error:
            row.update(passed=False, error=repr(error))
        if not row["passed"]:
            print(row.get("error", "Invariant mismatch"))
            break
    return {"conditions": rows, "skipped": cases[len(rows):]}, len(rows) == len(cases) and all(r["passed"] for r in rows)


def run(script, config, llm_python=None, weights=None):
    exp = read_json(config)
    base = ROOT / "config/sim_pick_place.json"
    fixture = ROOT / "research/configs/mug-fixture.json"
    inputs = [base, fixture, Path(__file__), Path(mug.__file__), ROOT / "research/experiments/mug.plan.md"]
    previous, prior = verified_result(exp["predecessor"], inputs)
    params = dict(experiment=exp, task=read_json(base), fixture=read_json(fixture))
    if exp["stage"] != "contact" or prior["skipped_condition_ids"]:
        raise ValueError("Expected the verified cylinder control")
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    with start_run(script, config, params, inputs, "Check actual mug grasp outcomes in a bounded simulation.") as rec:
        out.mkdir(parents=True)
        result, passed = physical(params, out, rec)
        rec.add_metric("conditions_recorded", len(result["conditions"]), "count")
        finish_run(rec, result, passed, "Two reference transfers and classified contact outcomes, no missing cases.")
    if not passed:
        raise SystemExit("Mug stage blocked")
