"""Single-variable approach comparisons. Use the product's optional held-object check throughout."""
import json
import math
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from first_robots import held_prediction, mug
from first_robots.mug_vision import CAMERAS, capture_mug_depth, estimate_handle_heading
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_gated_regrid import episode, outcome
from research.protocols.mug_heading import settled_truth, wrap
from research.protocols.mug_heading_grasp_map import PARTS, side_for
from research.protocols.mug_held_prediction import fixture_for
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def grid_statistics(ref, shifted):
    layouts = [ref["conditions"]] + [{f"yaw_{k}": v["ensemble"] for k, v in x["rows"].items()} for x in shifted["layouts"].values()]
    counts = {}
    for yaw in range(0, 360, 15):
        row = counts[str(yaw)] = {"both": 0}
        reasons = {part: [] for part in ("handle", "body")}
        for grid in layouts:
            for part in reasons:
                test = grid[f"yaw_{yaw}"]["default"][part]["preview"]
                if test["reason"].endswith(":descend"):
                    pair = test["blocking"][0][:2] if test["blocking"] else ["?", "?"]
                    reasons[part].append([test["reason"], *pair])
            row["both"] += int(all(grid[f"yaw_{yaw}"]["default"][p]["preview"]["reason"].endswith(":descend") for p in reasons))
        row.update(reasons)
    return counts


def history(ref, shifted):
    counts = grid_statistics(ref, shifted)
    body, handle = ([a for v in counts.values() for a in v[p]] for p in ("body", "handle"))
    require(len(body) == 69 and all(a[1].startswith("handle_") for a in body), "Body contact counts")
    require(len(handle) == 90 and sum(a[1].startswith("body_wall") for a in handle) == 71
            and sum(a[2] == "floor" for a in handle) == 14
            and sum(a[0] == "endpoint_preflight_blocked:descend" for a in handle) == 5, "Handle contact counts")
    require(sum(c["both"] for c in counts.values()) == 39, "Both blocked counts")
    return counts


def classify(blocks):
    if blocks[-1]:
        return "endpoint_blocked"
    return "path_only" if any(blocks) else "clear"


def inspect_descent(task, yaw, part, report, trace):
    """Repeat the controller's sampled precheck on a copy. Never step a blocked path."""
    model, _ = mug.scene(Path(task["model"]), task, yaw)
    data = mujoco.MjData(model)
    initial = trace["qpos"][np.flatnonzero(trace["phase"] == "descend")[0]]
    goal = np.array(report["side_pose_solutions"]["descend"]["qpos_rad"])
    fractions = np.linspace(0, 1, task["motion"]["path_check_samples"])
    blocks = []
    for fraction in fractions:
        data.qpos[:] = initial
        data.qpos[:6] += fraction * (goal - initial[:6])
        mujoco.mj_forward(model, data)
        require(np.isfinite(data.qpos).all() and np.isfinite(data.qacc).all()
                and not any(w.number for w in data.warning), "Invalid static sample")
        blocks.append(mug.contacts(model, data, part)["forbidden_penetrations"])
    first = next((i for i, pairs in enumerate(blocks) if pairs), None)
    if report["reason"] == "forbidden_sampled_penetration:descend":
        last = report["phase_checkpoints"][-1]
        require(first is not None and fractions[first] == last["path_fraction"]
                and blocks[first] == last["blocking_contacts"], "First interference differs")
    else:
        require(report["completed"] and first is None, "Unexpected reference interference")
    return dict(classification=classify(blocks), first_index=first, start=initial.tolist(),
                goal=goal.tolist(), blocked_by_sample=blocks)


def trial(base, styles, est, part, physical=None, *, inspect=False):
    fixture = fixture_for(styles, est, part)
    tray = est["tray"]["center_xy_m"] if physical is None else physical[2]
    pose = None if physical is None else physical[:2]
    task, report, trace = episode(base, est, part, fixture, tray, pose, product=True,
                                  entry_xz_mm=base.get("entry_xz_mm"))
    result = outcome(task, report, trace, part)
    result["sites"] = {k: v for k, v in task.items() if k.endswith("_site_world_m")}
    if inspect:
        result["static_path"] = inspect_descent(task, est["heading_deg"], part, report, trace)
    roll = base["side_pose_ik"]["wrist_roll_rad"]
    require(task["held_check"] and all(v["qpos_rad"][4] == roll for v in report["side_pose_solutions"].values()),
            "Unexpected wrist roll or disabled held check")
    opening = base["initial_qpos_rad"][5]
    require(task["initial_qpos_rad"][5] == opening and task["closed_gripper_command_rad"] == styles[part]["close_rad"]
            and all(v["qpos_rad"][5] == opening for k, v in report["side_pose_solutions"].items()
                    if k in ("pregrasp", "descend", "retreat")), "Unexpected jaw command")
    result.update(open_rad=opening, close_rad=task["closed_gripper_command_rad"])
    phases = report["phase_checkpoints"]
    result["descend_end"] = next((v for v in phases if v["phase"] == "descend" and "contacts" in v), None)
    last = phases[-1] if phases else {}
    prediction = last.get("held_prediction")
    if prediction:
        require(prediction["event"] not in ("simulator_warning", "nonfinite_simulation_state"), "Invalid prediction")
    result.update(part=part, roll_deg=math.degrees(roll), held_prediction=prediction,
                  descended=any(v["phase"] == "descend" and "contacts" in v for v in phases),
                  solved=list(report["side_pose_solutions"]))
    if not result["landed"]:
        result["error_mm"] = None
    if physical is not None:
        result["checkpoints"] = phases
    return result


def compare(result, old):
    fields = ["site_m", "accepted", "landed", "blocking", "final_forces_n"]
    if old["landed"]:
        fields += ["error_mm", "margin_xy_m"]
    require(result["reason"] == old["reason"] and all(result[k] == old[k] for k in fields), "049 result changed")


def options(base, exp):
    if "entry_xz_mm" in exp:
        require("roll_deg" not in exp and "opening_rad" not in exp, "Choose one variable")
        for delta in exp["entry_xz_mm"]:
            yield dict(base, entry_xz_mm=delta), "body"
        return
    if "opening_rad" in exp:
        require("roll_deg" not in exp, "Choose one variable")
        for angle in exp["opening_rad"]:
            variant = deepcopy(base)
            variant["initial_qpos_rad"][5] = angle
            yield variant, "handle"
        return
    for angle in exp["roll_deg"]:
        variant = deepcopy(base)
        variant["side_pose_ik"]["wrist_roll_rad"] = math.radians(angle)
        for part in PARTS:
            yield variant, part


def search(base, exp, styles, est, physical, row):
    attempts = row["attempts"] = []
    for variant, part in options(base, exp):
        test = trial(variant, styles, est, part)
        attempts.append(test)
        require(test["site_m"] == row["default"][part]["site_m"], "Changed grasp site")
        if "entry_xz_mm" in variant:
            expected = dict(row["default"][part]["sites"])
            x, y, z = test["site_m"]
            dx, dz = variant["entry_xz_mm"]
            expected["pregrasp_site_world_m"] = [x + dx / 1000, y, z + dz / 1000]
            require(test["sites"] == expected, "Unexpected approach or destination")
        if test["accepted"]:
            executed = row["execution"] = trial(variant, styles, est, part, physical)
            require(executed["site_m"] == test["site_m"] and executed.get("sites") == test.get("sites"),
                    "Changed control")
            return "recovered" if executed["landed"] else "execution_failed"
    return "no_plan"


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json", ROOT / CAMERAS, ROOT / "config/sim_pick_place.json",
             ROOT / "config/sim_mug.json"]
    files += [ROOT / f"research/protocols/{name}.py" for name in
              ("mug_gated_regrid", "mug_held_prediction", "mug_grasp_search", "mug_heading",
               "mug_heading_grasp_map", "mug", "mug_revision", "check_handoff")]
    _, ref = verified_result(exp["reference"], files)
    diagnostic = exp["stage"] == "descent_endpoint"
    run_search = search
    if "planner" in exp:
        from research.protocols import mug_approach
        files.append(Path(mug_approach.__file__))
        run_search = mug_approach.search
        _, previous = verified_result(exp["predecessor"], files)
        old = previous["conditions"]["yaw_90"]
        if exp["stage"] == "tray_clearance":
            require(old["stop"] == "exit_exhausted" and len(old["attempts"]) == 10
                    and all(a["reason"] == "forbidden_actual_penetration:withdraw"
                            for a in old["attempts"][2:]), "057 differs")
            run_search = mug_approach.search_landing
            replay = old["attempts"][:3]
        elif exp["stage"] == "side_withdrawal":
            require(old["stop"] == "inspect_exit" and len(old["attempts"]) == 2
                    and old["attempts"][-1]["reason"] == "forbidden_sampled_penetration:retreat",
                    "056 differs")
            run_search = mug_approach.search_exit
            replay = old["attempts"]
        elif exp["stage"] == "entry_axis":
            require(old["status"] == "no_plan" and len(old["attempts"]) == 6
                    and all(t["reason"] == "held_contact_predicted:transfer" for t in old["attempts"]),
                    "055 differs")
            replay = old["attempts"][0]
        else:
            require(old["status"] == "no_plan" and len(old["attempts"]) == 6
                    and all(t["reason"].endswith(":pregrasp") for t in old["attempts"]), "054 differs")
        manifest, shifted = verified_result(exp["holdout"], files)
    elif "entry_xz_mm" in exp:
        _, previous = verified_result(exp["predecessor"], files)
        for y in exp["targets"]:
            trials = previous["conditions"][f"yaw_{y}"]["default"]
            require(trials["body"]["static_path"]["classification"] == "path_only"
                    and trials["handle"]["static_path"]["classification"] == "endpoint_blocked",
                    "Entry rationale differs")
        manifest, shifted = verified_result(exp["holdout"], files)
    elif diagnostic:
        _, previous = verified_result(exp["predecessor"], files)
        require(all(previous["conditions"][f"yaw_{y}"]["status"] == "no_plan" for y in exp["targets"]),
                "Opening study differs")
        manifest, shifted = verified_result(exp["holdout"], files)
    elif "opening_rad" in exp:
        _, previous = verified_result(exp["predecessor"], files)
        for yaw in exp["targets"]:
            row = previous["conditions"][f"yaw_{yaw}"]
            require(row["status"] == "no_plan" and len(row["attempts"]) == 20
                    and not any(t["accepted"] for t in row["attempts"]), "Wrist study differs")
        manifest, shifted = verified_result(exp["holdout"], files)
    else:
        manifest, shifted = verified_result(exp["predecessor"], files)
    prior = manifest["execution"]["parameters"]
    grid = prior["grid"]
    require(prior["task"] == read_json(ROOT / "config/sim_pick_place.json")
            and prior["mug"] == read_json(ROOT / "config/sim_mug.json")
            and prior["calibration"] == read_json(ROOT / CAMERAS), "Scene inputs changed")
    ensemble = prior["experiment"]["ensemble"]
    require(held_prediction.MEMBERS == tuple((f, m) for f in ensemble["friction_scale"]
                                             for m in ensemble["mass_scale"]), "Ensemble differs")
    base = dict(prior["task"], held_check=True)
    styles = {k: prior["mug"]["fixture"][k] for k in PARTS}
    xy = grid["source_xy_m"]
    cases = exp["controls"] + [[y, None] for y in exp["targets"]]
    searches = [] if diagnostic else exp["targets"]
    rows, scenes = {}, {}
    summary = dict(conditions=rows, unfinished=[f"baseline_{y}" for y, _ in cases]
                   + [f"search_{y}" for y in searches])
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    progress = out / "progress.jsonl"
    objective = ("Does the default open-jaw pose still interfere at the descent endpoint?" if diagnostic else
                 "Can an alternative approach complete a transfer after both descents failed?")
    with start_run(script, config, dict(prior, experiment=exp, task=base), files, objective) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        out.mkdir(parents=True)
        passed = False

        def save(tag, row):
            with progress.open("a", encoding="utf8", newline="\n") as stream:
                print(json.dumps(dict(tag=tag, row=row), allow_nan=False), file=stream)
            summary["unfinished"].remove(tag)
            print(tag, row["status"], len(row.get("attempts", [])), flush=True)

        try:
            summary["history"] = history(ref, shifted)
            for yaw, control in cases:
                key = f"yaw_{yaw}"
                old = ref["conditions"][key]["default"]
                tray = grid["trays"][side_for(grid, yaw)]
                scene = dict(deepcopy(base), tray_xy_m=tray)
                pairs = capture_mug_depth(scene, xy, yaw)
                est = estimate_handle_heading(pairs, with_tray=True)
                if exp["stage"] == "tray_clearance" and not control:
                    est["bed_views"] = mug_approach.observed_bed(pairs, est)
                truth, _ = settled_truth(scene, xy, yaw)
                require(abs(wrap(est["heading_deg"] - truth)) <= grid["perception_limit_deg"]
                        and est["tray"]["landing_x_m"] == [est["tray"]["center_xy_m"][0]], "Perception drift")
                physical = (xy, yaw, tray)
                scenes[yaw] = (est, physical)
                row = rows[key] = dict(observed=est["heading_deg"], center_xy_m=est["center_xy_m"],
                                       tray_est_xy_m=est["tray"]["center_xy_m"], tray_xy_m=tray, default={})
                for part in ([control] if control else PARTS):
                    probe = row["default"][part] = trial(base, styles, est, part, inspect=diagnostic)
                    compare(probe, old[part]["preview"])
                    if control:
                        require(probe["accepted"], "Control refused")
                        row["execution"] = trial(base, styles, est, part, physical)
                        compare(row["execution"], old[part]["execution"])
                        require(row["execution"]["landed"], "Control did not land")
                    else:
                        require(probe["reason"] == "forbidden_sampled_penetration:descend", "Unexpected baseline")
                row["status"] = "retained" if control else "blocked"
                save(f"baseline_{yaw}", row)
            for yaw in searches:
                row = rows[f"yaw_{yaw}"]
                start = perf_counter()
                if exp["stage"] in ("entry_axis", "side_withdrawal", "tray_clearance"):
                    row["status"] = run_search(base, exp, styles, *scenes[yaw], row, replay=replay)
                else:
                    row["status"] = run_search(base, exp, styles, *scenes[yaw], row)
                row["elapsed_s"] = perf_counter() - start
                save(f"search_{yaw}", row)
            if diagnostic:
                for label in ("path_only", "endpoint_blocked", "clear"):
                    rec.add_metric(label, sum(t["static_path"]["classification"] == label
                                              for r in rows.values() for t in r["default"].values()), "count")
            else:
                rec.add_metric("recovered", sum(r["status"] == "recovered" for r in rows.values()), "count")
            passed = not summary["unfinished"]
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        description = ("Static descent samples checked against controller decisions." if diagnostic else
                       "Baselines reproduced and each alternative search recorded, including failures.")
        finish_run(rec, summary, passed, description,
                   note="Deterministic offline simulation with null seed. Diagnostic set only. Pending human review.")
    if not passed:
        raise SystemExit("Review partial evidence. Do not repeat this ID.")
