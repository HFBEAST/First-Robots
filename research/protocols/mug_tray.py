"""Validate image-bound tray actions and invalidation with a controlled instruction."""
from pathlib import Path

import numpy as np

from first_robots.mug_session import MugSession, TrayScene
from first_robots.mug_vision import CAMERAS
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def verify_execution(s, row, expected, physical, out, rec):
    last = row["turns"][-1]
    require(last["status"] == "completed" and last["completed"] and last["part"] == "杯把"
            and last["observation"] == expected, "Unexpected completion")
    task = row["task"] = s.executed_task
    target = expected["tray"]["center_xy_m"]
    site = np.array(target) + [-.067, -.006]
    require(task["placement_region"]["center_world_m"][:2] == target and target != physical
            and list(task["tray_xy_m"]) == physical and all(np.allclose(task[k + "_site_world_m"][:2],
            site, rtol=0, atol=1e-12) for k in ("transfer", "place")), "Destination not image-bound")
    trace = s.trace
    report = last["report"]
    path = out / (row["name"] + ".npz")
    np.savez_compressed(path, **trace)
    rec.add_artifact(path)
    row["trace"] = path.relative_to(ROOT).as_posix()
    # Project the bottom cylinder directly from the free joint, independent of geom.xpos.
    _, _, _, _, _, _, x, y, _, w, i, j, k = trace["qpos"][-1]
    axis = np.array([2*(i*k + w*j), 2*(j*k - w*i)])
    footprint = .035*np.sqrt(1-axis**2) + .003*np.abs(axis)
    margin = [.100, .071] - np.abs([x, y] - .052*axis - physical) - footprint
    row["independent_margin_mm"] = (1000 * margin).tolist()
    require(np.all(margin >= 0) and np.allclose(margin, report["tray"]["margin_xy_m"])
            and report["released_on_support"] and report["region_b_contains_cylinder"]
            and trace["tray_support_force_n"][-1] > 0 and trace["floor_support_force_n"][-1] == 0
            and trace["fixed_jaw_force_n"][-1] == trace["moving_jaw_force_n"][-1] == 0,
            "Footprint or load transfer failed")
    phases = {p["phase"]: p for p in report["phase_checkpoints"]}
    for phase in ("close", "lift", "transfer"):
        c = phases[phase]["contacts"]
        require(c["fixed_jaw_force_n"] > 0 and c["moving_jaw_force_n"] > 0 and c["mug_contact"]
                and all(item.startswith("handle_") for item in c["mug_contact"]), "Wrong grip")
        if phase != "close":
            require(phases[phase]["cylinder_bottom_z_m"] > 0 and
                    c["floor_support_force_n"] == c["tray_support_force_n"] == 0, "Not lifted")


def run(script, config):
    exp = read_json(config)
    files = [Path(__file__), ROOT / CAMERAS, ROOT / "config/sim_pick_place.json", ROOT / "config/sim_mug.json",
             ROOT / "research/protocols/mug_revision.py"]
    parent, vision = verified_result(exp["predecessor"], files)
    params = dict(parent["execution"]["parameters"], experiment=exp)
    require(not vision["skipped"] and len(vision["conditions"]) == 9, "Incomplete perception")
    scenes = {t[0]: t[1] for t in parent["execution"]["parameters"]["experiment"]["tests"]}
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    summary = dict(conditions={}, skipped=[t[0] for t in exp["tests"]])
    with start_run(script, config, params, files, "Observe tray, recheck, execute or decline in simulation.") as rec:
        passed = False
        try:
            out.mkdir(parents=True)
            for name, initial, change, outcome in exp["tests"]:
                scene = TrayScene(scenes[initial])
                s = MugSession(None, 180, tray=scene)
                s.config["zones"].clear()
                row = summary["conditions"][name] = dict(name=name, turns=[])

                def turn(text, status):
                    result = s.turn(text)
                    row["turns"].append(result)
                    print(name, text, result["status"], flush=True)
                    require(result["status"] == status and "model" not in result, "Unexpected response")
                    if status != "completed":
                        require(not s.trace and not result["motion_started"] and not result["completed"]
                                and (s.plan is not None) == (status == "ready"), "Dispatch mismatch")
                    return result

                ref = vision["conditions"][initial]
                first = turn("把带把手的杯子放到托盘里", "ready" if change or outcome == "completed" else outcome)
                if "estimate" in ref:
                    require(first["observation"] == ref["estimate"], "Visual estimate changed")
                else:
                    require(ref["rejection"] in first["message"] and not first["previews"], "Missing feedback")
                if outcome == "blocked":
                    require(len(first["previews"]) == 2 and "移近" in first["message"] and all(
                        p["reason"] == "endpoint_preflight_blocked:transfer" for p in first["previews"]),
                        "Not the expected reach refusal")
                if s.plan:
                    require(list(s.plan.tray_xy_m) == ref["estimate"]["tray"]["center_xy_m"], "Stale plan")
                if change:
                    scene.xy_m = scenes[change]
                    rejected = turn("确认执行", outcome)
                    ref = vision["conditions"][change]
                    require("撤回" in rejected["message"] and (ref["rejection"] in rejected["message"]
                            if "rejection" in ref else rejected["observation"] == ref["estimate"]), "Stale result")
                if outcome != "completed":
                    turn("确认执行", "no_plan")
                if outcome == "changed":
                    fresh = turn("重新观察", "ready")
                    require(fresh["revision"] > first["revision"] and fresh["observation"] == ref["estimate"]
                            and list(s.plan.tray_xy_m) == ref["estimate"]["tray"]["center_xy_m"], "Stale replan")
                if outcome in ("completed", "changed"):
                    turn("确认执行", "completed")
                    verify_execution(s, row, ref["estimate"], scene.xy_m, out, rec)
                    if change:
                        with np.load(ROOT / summary["conditions"][change]["trace"]) as earlier:
                            require(np.array_equal(earlier["qpos"], s.trace["qpos"]), "New trajectory mismatch")
                summary["skipped"].remove(name)
            passed = len(summary["conditions"]) == 8 and not summary["skipped"]
        except Exception as exc:
            summary["error"] = repr(exc)
            print(summary["error"], summary["skipped"])
        rec.add_metric("checked", len(exp["tests"]) - len(summary["skipped"]), "count")
        finish_run(rec, summary, passed, "Three locations, refusals, plan revocation and confirmed replanning.")
    if not passed:
        raise SystemExit("Review first tray session discrepancy")
