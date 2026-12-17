"""046. Offline paired diagnosis of one lift. Never feed diagnostic state to the controller."""
from copy import copy, deepcopy
import json
from pathlib import Path

import mujoco
import numpy as np

from first_robots import grasping, mug
from first_robots.mug_vision import CAMERAS, capture_mug_depth, estimate_handle_heading
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_grasp_search import candidate
from research.protocols.mug_heading import settled_truth, wrap
from research.protocols.mug_heading_grasp_map import landed
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def swap(code, estimate, physical):
    require(len(code) == 3 and set(code) <= {"T", "E"}, "Invalid scene")
    return tuple(deepcopy(t if flag == "T" else e) for flag, e, t in zip(code, estimate, physical, strict=True))


def targets(styles, pose, exp):
    xy, heading, tray = pose
    est = dict(center_xy_m=xy, tray=dict(center_xy_m=tray, landing_x_m=[tray[0]]))
    return candidate(styles, est, exp["part"], exp["dy_mm"], axis=1)


def controlled(base, scene, control, styles, exp, snapshot=None):
    xy, yaw, tray = scene

    def observe(model, data, phase):
        if phase == "lift" and not snapshot:
            snapshot.update(model=model, data=copy(data))

    facts, report, trace = mug.trial(
        Path(base["model"]), dict(base, tray_xy_m=tray, tile=None), control[1], exp["part"],
        targets(styles, control, exp), physical_pose=(xy, yaw), continuous_heading=True,
        on_step=observe if snapshot is not None else None)
    task = facts["task"]
    require(not report["reason"].startswith(("nonfinite_simulation_state", "simulator_warning")), report["reason"])
    checkpoints = report["phase_checkpoints"]
    result = dict(scene=scene, control=control, reason=report["reason"], landed=landed(report, trace, exp["part"]),
                  sites={k: v for k, v in task.items() if k.endswith("_site_world_m")},
                  close=next((p for p in checkpoints if p["phase"] == "close"), None),
                  last=checkpoints[-1] if checkpoints else None,
                  samples=int(np.sum(trace.get("phase", np.array([], dtype=str)) == "lift")))
    if snapshot is not None:
        require(snapshot and "lift" in report["side_pose_solutions"], "Did not reach lift check")
        snapshot.update(goal=np.array(report["side_pose_solutions"]["lift"]["qpos_rad"]),
                        trace={k: trace[k][trace["phase"] == "lift"] for k in ("qpos", "qvel", "ctrl")})
    return result


def frozen_contact(model, scratch, qpos, cup):
    scratch.qpos[:] = qpos
    scratch.qpos[6:] = cup
    mujoco.mj_forward(model, scratch)
    return mug.contacts(model, scratch, "body")["forbidden_penetrations"]


def path_check(snapshot, motion):
    model, data, goal = (snapshot[k] for k in ("model", "data", "goal"))
    scratch = mujoco.MjData(model)
    q = data.qpos.copy()
    for f in np.linspace(0, 1, motion["path_check_samples"]):
        q[:6] = data.qpos[:6] + f * (goal - data.qpos[:6])
        hits = frozen_contact(model, scratch, q, data.qpos[6:])
        if hits:
            return dict(phase="lift", path_fraction=float(f), blocking_contacts=hits)
    return None


def free_lift(snapshot, base, verify):
    """Replay only lift in a separate MjData. Stop at any forbidden contact. No transfer."""
    model, original, goal = (snapshot[k] for k in ("model", "data", "goal"))
    data = copy(original)
    scratch = mujoco.MjData(model)
    start = original.qpos.copy()
    motion = base["motion"]
    duration = motion["move_duration_s"]
    dt = model.opt.timestep
    steps = int(np.ceil((duration + motion["hold_s"]) / dt))
    limits = grasping.robot_limits(model)
    result = dict(dt_s=dt, commands=steps + 1, frozen_first=None, free_first=None, lost_contact_samples=0,
                  start_qpos=start.tolist(), goal=goal.tolist(), verified_reference=verify)
    if verify:
        require(len(snapshot["trace"]["qpos"]) == steps + 1, "Lift trace length changed")
    for step in range(steps + 2):
        # Product captures the start before sampling. The final extra read is the next phase boundary.
        if step:
            mujoco.mj_forward(model, data)
        if verify and step <= steps:
            for k, a in snapshot["trace"].items():
                require(np.array_equal(getattr(data, k), a[step]), f"Reference lift diverged at {step} {k}")
        q = data.qpos
        require(np.isfinite(q).all() and np.isfinite(data.qvel).all() and np.isfinite(data.ctrl).all()
                and not any(w.number for w in data.warning), "Invalid dynamic state")
        require(np.all((q[:6] >= limits[:, 0]) & (q[:6] <= limits[:, 1])), "Joint limit")
        c = mug.contacts(model, data, "body")
        if not all(c[k] > 0 for k in mug.JAW.values()):
            result["lost_contact_samples"] += 1
        point = dict(step=step, t_s=step * dt, qpos=q.tolist(), contacts=c)
        if result["frozen_first"] is None:
            hits = frozen_contact(model, scratch, q, start[6:])
            if hits:
                result["frozen_first"] = dict(point, blocking_contacts=hits)
        if c["forbidden_penetrations"]:
            result["free_first"] = point
            break
        if step == steps + 1:
            break
        frac = min(1.0, step * dt / duration)
        data.ctrl[:] = start[:6] + frac ** 2 * (3 - 2 * frac) * (goal - start[:6])
        mujoco.mj_step(model, data)
    body = data.body("task_cylinder")
    axis = body.xmat.reshape(3, 3)[:, 2]
    cylinder = base["cylinder"]
    bottom = float(body.xpos[2] - cylinder["half_height_m"] * abs(axis[2])
                   - cylinder["radius_m"] * np.sqrt(max(0, 1 - axis[2] ** 2)))
    result.update(last=point, bottom_m=bottom, lifted=bool(
        not result["free_first"] and bottom > 0 and all(c[k] > 0 for k in mug.JAW.values())
        and c["mug_contact"] and all(g.startswith("body_") for g in c["mug_contact"])
        and c["floor_support_force_n"] == c["tray_support_force_n"] == 0))
    require(np.array_equal(start, original.qpos), "Source state mutated")
    if verify:
        require(result["lifted"], "Successful control not reproduced")
    return result


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json", ROOT / CAMERAS, ROOT / "config/sim_pick_place.json",
             ROOT / "config/sim_mug.json"]
    files += [ROOT / f"research/protocols/{name}.py" for name in
              ("mug_grasp_search", "mug_heading", "mug_heading_grasp_map", "mug", "mug_revision", "check_handoff")]
    source, prior = verified_result(exp["predecessor"], files)
    params = source["execution"]["parameters"]
    base = params["task"]
    require(base == read_json(ROOT / "config/sim_pick_place.json") and params["mug"] == read_json(ROOT / "config/sim_mug.json")
            and params["calibration"] == read_json(ROOT / CAMERAS), "045 inputs changed")
    styles = {k: params["mug"]["fixture"][k] for k in ("body", "handle")}
    yaw = exp["yaw_deg"]
    ref = prior["conditions"][f"yaw_{yaw}"]
    choice = ref["search"][-1]
    require(choice["passed"] and choice["part"] == exp["part"] == "body" and choice["dx_mm"] == 0
            and choice["dy_mm"] == exp["dy_mm"] and ref["outcome"] == "execution_failed", "Wrong 045 case")
    physical = (params["grid"]["source_xy_m"], yaw, ref["tray_xy_m"])
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    progress = out / "progress.jsonl"
    summary = dict(cases={}, path={}, dynamics={}, unfinished=["endpoints", "scene", "control", "path", "dynamics"])
    with start_run(script, config, dict(params, experiment=exp), files, "Separate observed pose and frozen-cup checks at 285 degrees.") as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        out.mkdir(parents=True)
        passed = False

        def save(tag, result):
            with progress.open("a", encoding="utf8", newline="\n") as stream:
                print(json.dumps(dict(tag=tag, result=result), allow_nan=False), file=stream)
            print(tag, result.get("reason", result.get("lifted")), flush=True)

        try:
            scene = dict(base, tray_xy_m=physical[2])
            est = estimate_handle_heading(capture_mug_depth(scene, physical[0], yaw), with_tray=True)
            observed = (est["center_xy_m"], est["heading_deg"], est["tray"]["center_xy_m"])
            require(observed == (ref["center_xy_m"], ref["heading_deg"], ref["tray_est_xy_m"])
                    and est["tray"]["landing_x_m"] == [observed[2][0]], "045 observation changed")
            angle, center = settled_truth(scene, physical[0], yaw)
            truth = (center, angle, physical[2])
            summary.update(observed=observed, initial=physical, settled=truth,
                           center_error_mm=(1000 * np.subtract(observed[0], center)).tolist(),
                           heading_error_deg=wrap(observed[1] - angle),
                           tray_error_mm=(1000 * np.subtract(observed[2], physical[2])).tolist())
            snapshots = {"EEE": {}, "TTT": {}}
            rows = summary["cases"]

            def trial(name, pose, control=observed):
                result = controlled(base, pose, control, styles, exp, snapshots.get(name))
                rows[name] = result
                save(name, result)
                if control == observed:
                    require(result["sites"] == rows["EEE"]["sites"], "Control changed")
                return result

            preview = trial("EEE", observed)
            real = trial("TTT", physical)
            old = ref["execution"]
            require(preview["landed"] and preview["sites"]["grasp_site_world_m"] == choice["site_m"]
                    and real["last"] == old["checkpoints"][-1] and real["close"] == old["checkpoints"][-2]
                    and real["reason"] == old["reason"] == "forbidden_sampled_penetration:lift", "045 mismatch")
            summary["unfinished"].remove("endpoints")

            for name in exp["forward"]:
                trial(name, swap(name, observed, physical))
            if any(not rows[k]["landed"] for k in exp["forward"]):
                for name in exp["reverse"]:
                    trial(name, swap(name, observed, physical))
            if not rows["TEE"]["landed"]:
                for i, name in enumerate(("only_x", "only_y")):
                    pose = deepcopy(observed)
                    pose[0][i] = physical[0][i]
                    trial(name, pose)
            summary["unfinished"].remove("scene")
            for name, field in zip(exp["forward"], exp["fields"], strict=True):
                trial("control_" + field, physical, swap(name, observed, truth))
            summary["unfinished"].remove("control")

            for key, snapshot in snapshots.items():
                hit = path_check(snapshot, base["motion"])
                summary["path"][key] = hit
                require(hit == (None if key == "EEE" else real["last"]), "Sample replay differs")
            summary["unfinished"].remove("path")
            for key, snapshot in snapshots.items():
                summary["dynamics"][key] = free_lift(snapshot, base, verify=key == "EEE")
                save("copy_" + key, summary["dynamics"][key])
            summary["unfinished"].remove("dynamics")
            rec.add_metric("controlled_cases", len(rows), "count")
            passed = not summary["unfinished"]
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        finish_run(rec, summary, passed, "045 endpoints, paired input checks and lift replay controls recorded.",
                   note="Deterministic offline diagnostic, null seed. No deployment or change to controller. Pending review.")
    if not passed:
        raise SystemExit("Inspect partial evidence. Do not retry this ID.")
