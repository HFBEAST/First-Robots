"""047. Research-side comparison of pre-phase collision predictors while the gripper is closed.

Predictions never reach the controller. Every run keeps the product precheck and step checks unchanged.
A sample is the full simulator state at the start of a gripping phase plus the goal the controller solved.
Truth is the same phase stepped from an exact state copy with the nominal model and no precheck.
"""
from copy import copy, deepcopy
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from first_robots import grasping, mug, tray
from first_robots.mug_vision import CAMERAS, capture_mug_depth, estimate_handle_heading
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_grasp_search import candidate
from research.protocols.mug_heading_grasp_map import PARTS, accepted, side_for
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result

PHASES = [p for p, _, _ in grasping.PICK_PLACE_PHASES]
GRIPPING = tuple(p for p, _, g in grasping.PICK_PLACE_PHASES if g)
TARGETED = {p: t is not None for p, t, _ in grasping.PICK_PLACE_PHASES}
PREDICTORS = ("frozen", "rigid", "ensemble")
STOP = ("nonfinite_simulation_state", "simulator_warning")


def reached_gripping(reason):
    """Recorded reasons whose run started at least one gripping phase. Endpoint refusals never moved."""
    if reason.startswith("endpoint_preflight") or ":" not in reason:
        return reason in ("pick_place_completed", "placement_postcondition_failed")
    phase = reason.rsplit(":", 1)[1]
    return phase in PHASES and PHASES.index(phase) >= PHASES.index("close")


def fixture_for(styles, est, part, dx=0, dy=0):
    require(not (dx and dy), "Single axis only")
    return candidate(styles, est, part, dy or dx, axis=int(bool(dy)))


def probe_spec(base, ref_trace, tray_xy, offset, half):
    """Static box standing where the carried mug is halfway through the reference transfer.

    The top sits `offset` above the mug bottom at that instant. Inside the tray it stands on the tray bed.
    """
    index = np.flatnonzero(ref_trace["phase"] == "transfer")
    require(len(index) > 0, "Reference run has no transfer")
    mid = index[len(index) // 2]
    centre = ref_trace["cylinder_center_m"][mid]
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, ref_trace["qpos"][mid][9:13])
    axis = rot.reshape(3, 3)[:, 2]
    cyl = base["cylinder"]
    bottom = float(centre[2] - cyl["half_height_m"] * abs(axis[2])
                   - cyl["radius_m"] * np.sqrt(max(0., 1 - axis[2] ** 2)))
    inside = bool(np.all(np.abs(centre[:2] - np.asarray(tray_xy)) <= tray.HALF - tray.WALL))
    floor = tray.BED if inside else 0.
    top = bottom + offset
    require(top - floor > 0.002, "Probe too short")
    spec = mujoco.MjSpec.from_file(base["model"])
    geom = spec.worldbody.add_geom()
    geom.name = "probe_box"
    geom.type = mujoco.mjtGeom.mjGEOM_BOX
    geom.size = [half, half, (top - floor) / 2]
    geom.pos = [float(centre[0]), float(centre[1]), (top + floor) / 2]
    geom.rgba = [.5, .5, .5, 1]
    info = dict(xy_m=centre[:2].tolist(), mug_bottom_m=bottom, top_m=top, on_tray=inside, trace_index=int(mid))
    return spec, info


def episode(base, est, part, fixture, scene_tray, physical=None, spec=None):
    """mug_heading_grasp_map.simulate plus a read-only hook that copies each gripping-phase start."""
    path = Path(base["model"])
    task = dict(base, tray_xy_m=list(scene_tray), tile=None)
    task = mug.configure(task, est["heading_deg"], part, fixture, model=mujoco.MjModel.from_xml_path(str(path)))
    yaw = est["heading_deg"]
    if physical is not None:
        task["cylinder"]["initial_center_world_m"][:2] = physical[0]
        yaw = physical[1]
    model, data = mug.scene(path, task, yaw, scene_spec=spec)
    starts = {}

    def hook(m, d, phase):
        if phase in GRIPPING and phase not in starts:
            starts[phase] = copy(d)

    report, trace = grasping._simulate_scene(model, data, task, lambda m, d: mug.contacts(m, d, part), on_step=hook)
    require(report["reason"].split(":")[0] not in STOP, report["reason"])
    return task, model, report, trace, starts


def goal_for(phase, start, report, task):
    if TARGETED[phase]:
        goal = np.asarray(report["side_pose_solutions"][phase]["qpos_rad"])
    else:
        goal = start.qpos[:6].copy()
    require(goal[5] == task["closed_gripper_command_rad"] or not TARGETED[phase], "Jaw goal")
    goal = goal.copy()
    goal[5] = task["closed_gripper_command_rad"]
    return goal


def trimmed(hits, keep=3):
    return [list(h) for h in hits[:keep]]


def frozen(model, start, goal, part, samples):
    """Replica of the product precheck: joints interpolated, mug left at the phase start."""
    scratch = mujoco.MjData(model)
    s = start.qpos[:6].copy()
    for f in np.linspace(0, 1, samples):
        scratch.qpos[:] = start.qpos
        scratch.qpos[:6] = s + f * (goal - s)
        mujoco.mj_forward(model, scratch)
        hits = mug.contacts(model, scratch, part)["forbidden_penetrations"]
        if hits:
            return dict(path_fraction=float(f), blocking_contacts=hits)
    return None


def held(model, start, part):
    forces = mug.contacts(model, start, part)
    return all(forces[k] > 0 for k in mug.JAW.values())


def rigid(model, start, goal, part, samples):
    """Same interpolation, but a held mug keeps its start pose relative to the fixed-jaw body."""
    if not held(model, start, part):
        result = frozen(model, start, goal, part, samples)
        return None if result is None else dict(result, fallback="not_held")
    scratch = mujoco.MjData(model)
    jaw, cup = model.body("gripper").id, model.body("task_cylinder").id
    r0, p0 = start.xmat[jaw].reshape(3, 3), start.xpos[jaw]
    r_rel = r0.T @ start.xmat[cup].reshape(3, 3)
    p_rel = r0.T @ (start.xpos[cup] - p0)
    s = start.qpos[:6].copy()
    quat = np.empty(4)
    for f in np.linspace(0, 1, samples):
        scratch.qpos[:] = start.qpos
        scratch.qpos[:6] = s + f * (goal - s)
        mujoco.mj_kinematics(model, scratch)
        r, p = scratch.xmat[jaw].reshape(3, 3).copy(), scratch.xpos[jaw].copy()
        scratch.qpos[6:9] = p + r @ p_rel
        mujoco.mju_mat2Quat(quat, (r @ r_rel).ravel())
        scratch.qpos[9:13] = quat
        mujoco.mj_forward(model, scratch)
        hits = mug.contacts(model, scratch, part)["forbidden_penetrations"]
        if hits:
            return dict(path_fraction=float(f), blocking_contacts=hits)
    return None


def perturbed(model, friction, mass):
    """Independent model copy with every sliding friction and the mug mass/inertia scaled."""
    other = copy(model)
    other.geom_friction[:, 0] *= friction
    cup = other.body("task_cylinder").id
    other.body_mass[cup] *= mass
    other.body_inertia[cup] *= mass
    return other


def rollout(model, start, goal, part, motion, phase, physics=None):
    """Step one phase without the precheck, in the product order of checks. Nominal uses an exact copy."""
    sim = physics or model
    if physics is None:
        data = copy(start)
    else:
        data = mujoco.MjData(sim)
        for name in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart"):
            getattr(data, name)[:] = getattr(start, name)
        data.time = start.time
    limits = grasping.robot_limits(sim)
    duration = motion["move_duration_s"] if TARGETED[phase] else motion["jaw_duration_s"]
    dt = sim.opt.timestep
    steps = int(np.ceil((duration + motion["hold_s"]) / dt))
    s = start.qpos[:6].copy()
    for step in range(steps + 1):
        if step:
            mujoco.mj_forward(sim, data)
            event = None
            if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all() and np.isfinite(data.ctrl).all()):
                event = "nonfinite_simulation_state"
            elif any(w.number > 0 for w in data.warning):
                event = "simulator_warning"
            elif np.any(data.qpos[:6] < limits[:, 0]) or np.any(data.qpos[:6] > limits[:, 1]):
                event = "actual_joint_limit_violation"
            else:
                hits = mug.contacts(sim, data, part)["forbidden_penetrations"]
                if hits:
                    return dict(event="forbidden_actual_penetration", step=step, t_s=step * dt, blocking_contacts=hits)
            if event:
                return dict(event=event, step=step, t_s=step * dt, blocking_contacts=[])
        if step == steps:
            break
        f = min(1.0, step * dt / duration)
        data.ctrl[:] = s + f ** 2 * (3 - 2 * f) * (goal - s)
        mujoco.mj_step(sim, data)
    return None


def label(truth):
    if truth is None:
        return "clear"
    return "collide" if truth["event"] == "forbidden_actual_penetration" else "invalid"


def product_reference(phase, report):
    """What the unmodified controller itself showed for this phase, if anything."""
    block = next((c for c in report["phase_checkpoints"] if c["phase"] == phase and "path_fraction" in c), None)
    done = any(c["phase"] == phase and "contacts" in c for c in report["phase_checkpoints"])
    stepped_stop = report["reason"].endswith(":" + phase) and report["reason"].split(":")[0] not in (
        "forbidden_sampled_penetration", "phase_ik_failed", "no_opposed_jaw_contact", "object_not_lifted")
    return block, done, stepped_stop


def assess(model, start, goal, part, motion, phase, ensemble, report):
    row = {}
    t = perf_counter()
    row["frozen"] = frozen(model, start, goal, part, motion["path_check_samples"])
    row["frozen_s"] = perf_counter() - t
    t = perf_counter()
    row["rigid"] = rigid(model, start, goal, part, motion["path_check_samples"])
    row["rigid_s"] = perf_counter() - t
    row["held_at_start"] = held(model, start, part)
    truth = rollout(model, start, goal, part, motion, phase)
    row["truth"], row["label"] = truth, label(truth)
    t = perf_counter()
    members = []
    friction_before = model.geom_friction.copy()
    for f, m in ensemble:
        members.append(dict(friction=f, mass=m, first=rollout(model, start, goal, part, motion, phase, perturbed(model, f, m))))
    require(np.array_equal(friction_before, model.geom_friction), "Ensemble mutated the nominal model")
    row["ensemble"] = members
    row["ensemble_s"] = perf_counter() - t
    row["verdict"] = dict(frozen="block" if row["frozen"] else "pass", rigid="block" if row["rigid"] else "pass",
                          ensemble="block" if any(x["first"] for x in members) else "pass")
    # Faithfulness: the replica must reproduce the controller's own precheck and stepping wherever it ran.
    block, done, stepped_stop = product_reference(phase, report)
    if block is not None:
        require(row["frozen"] == {k: block[k] for k in ("path_fraction", "blocking_contacts")}, f"{phase} precheck replica")
    else:
        require(row["frozen"] is None, f"{phase} precheck replica passed a block")
        if done:
            require(truth is None, f"{phase} truth disagrees with completed stepping")
        elif stepped_stop:
            require(truth is not None and truth["event"] == report["reason"].split(":")[0]
                    and truth["blocking_contacts"] == report["phase_checkpoints"][-1].get("blocking_contacts", []),
                    f"{phase} truth disagrees with stepped stop")
    row["product"] = dict(precheck_block=block is not None, stepped=done or stepped_stop)
    for key in ("frozen", "rigid"):
        if row[key]:
            row[key] = dict(row[key], blocking_contacts=trimmed(row[key]["blocking_contacts"]))
    if truth:
        truth["blocking_contacts"] = trimmed(truth["blocking_contacts"])
    for x in members:
        if x["first"]:
            x["first"]["blocking_contacts"] = trimmed(x["first"]["blocking_contacts"])
    return row


def confusion(samples):
    out = {}
    for name in PREDICTORS:
        table = dict(must_block=0, clear=0, false_release=[], false_rejection=[], true_block=0, true_pass=0)
        for s in samples:
            unsafe = s["label"] != "clear"
            block = s["verdict"][name] == "block"
            table["must_block" if unsafe else "clear"] += 1
            if unsafe and not block:
                table["false_release"].append(s["id"])
            elif block and not unsafe:
                table["false_rejection"].append(s["id"])
            elif block:
                table["true_block"] += 1
            else:
                table["true_pass"] += 1
        out[name] = table
    return out


def errors(table, name):
    return len(table[name]["false_release"]) + len(table[name]["false_rejection"])


def decide(table, order=("ensemble", "rigid")):
    """Registered rule: no false release, and fewer total misjudgments than the frozen check."""
    ok = [p for p in order if not table[p]["false_release"] and errors(table, p) < errors(table, "frozen")]
    return min(ok, key=lambda p: (errors(table, p), order.index(p))) if ok else None


def decide_draft(table, order=("ensemble", "rigid")):
    """Draft rule written before the dev check, kept for comparison: fewer false rejections only."""
    base = len(table["frozen"]["false_rejection"])
    ok = [p for p in order if not table[p]["false_release"] and len(table[p]["false_rejection"]) < base]
    return min(ok, key=lambda p: (len(table[p]["false_rejection"]), order.index(p))) if ok else None


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json", ROOT / CAMERAS, ROOT / "config/sim_pick_place.json",
             ROOT / "config/sim_mug.json"]
    files += [ROOT / f"research/protocols/{name}.py" for name in
              ("mug_grasp_search", "mug_heading", "mug_heading_grasp_map", "mug_lift_diagnosis", "mug_revision",
               "check_handoff")]
    _, d046 = verified_result(exp["predecessor"], files)
    _, r045 = verified_result(exp["lateral"], files)
    _, r044 = verified_result(exp["axial"], files)
    m032, _ = verified_result(exp["benchmark"], files)
    grid = m032["execution"]["parameters"]["experiment"]
    base = read_json(ROOT / "config/sim_pick_place.json")
    mug_cfg = read_json(ROOT / "config/sim_mug.json")
    require(base == m032["execution"]["parameters"]["task"] and mug_cfg == m032["execution"]["parameters"]["mug"]
            and read_json(ROOT / CAMERAS) == m032["execution"]["parameters"]["calibration"], "032 inputs changed")
    styles = {k: mug_cfg["fixture"][k] for k in PARTS}
    motion = base["motion"]
    ensemble = [(f, m) for f in exp["ensemble"]["friction_scale"] for m in exp["ensemble"]["mass_scale"]]
    require(len(ensemble) == 4 and (1.0, 1.0) not in ensemble, "Nominal physics must stay out of the ensemble")
    xy = grid["source_xy_m"]
    yaws = sorted(grid["yaws"])
    require(yaws == list(range(0, 360, 15)), "Unexpected heading grid")
    params = dict(experiment=exp, task=base, mug=mug_cfg, grid=grid, calibration=m032["execution"]["parameters"]["calibration"])
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    progress = out / "progress.jsonl"
    summary = dict(observations={}, runs=[], samples=[],
                   unfinished=["observe", "default_preview", "search_preview", "execution", "probe", "tables"])
    with start_run(script, config, params, files, "Do held-object collision predictors cut false rejections without releasing true collisions?") as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        out.mkdir(parents=True)
        passed = False

        def save(kind, payload):
            with progress.open("a", encoding="utf8", newline="\n") as stream:
                print(json.dumps(dict(kind=kind, **payload), allow_nan=False), file=stream)

        def collect(group, key, part, offset, task, model, report, starts, only=None):
            summary["runs"].append(dict(group=group, key=key, part=part, offset_mm=offset, reason=report["reason"],
                                        phases=[p for p in GRIPPING if p in starts]))
            for phase in GRIPPING:
                if phase not in starts or (only and phase not in only):
                    continue
                goal = goal_for(phase, starts[phase], report, task)
                row = assess(model, starts[phase], goal, part, motion, phase, ensemble, report)
                row.update(id=f"{group}/{key}/{part}/{offset[0]:+g},{offset[1]:+g}/{phase}", group=group, key=key,
                           part=part, offset_mm=offset, phase=phase, run_reason=report["reason"])
                summary["samples"].append(row)
                save("sample", row)
                print(row["id"], row["label"], row["verdict"], flush=True)

        try:
            estimates, trays = {}, {}
            for yaw in yaws:
                key = f"yaw_{yaw}"
                tray_xy = grid["trays"][side_for(grid, yaw)]
                est = estimate_handle_heading(capture_mug_depth(dict(deepcopy(base), tray_xy_m=tray_xy), xy, yaw),
                                              with_tray=True)
                old = r045["conditions"][key]
                require((est["heading_deg"], est["center_xy_m"], est["tray"]["center_xy_m"], tray_xy)
                        == (old["heading_deg"], old["center_xy_m"], old["tray_est_xy_m"], old["tray_xy_m"])
                        and est["tray"]["landing_x_m"] == [est["tray"]["center_xy_m"][0]], key + " observation")
                estimates[yaw], trays[yaw] = est, tray_xy
                summary["observations"][key] = dict(heading_deg=est["heading_deg"], center_xy_m=est["center_xy_m"],
                                                    tray_est_xy_m=est["tray"]["center_xy_m"], tray_xy_m=tray_xy)
            summary["unfinished"].remove("observe")

            for yaw in yaws:
                key, est = f"yaw_{yaw}", estimates[yaw]
                for part in PARTS:
                    old = next(a for a in r044["conditions"][key]["baseline"] if a["part"] == part)
                    task, model, report, _, starts = episode(base, est, part, fixture_for(styles, est, part),
                                                             est["tray"]["center_xy_m"])
                    require((accepted(report, part), report["reason"]) == (old["passed"], old["reason"]), key + " default")
                    collect("default_preview", key, part, [0, 0], task, model, report, starts)
            summary["unfinished"].remove("default_preview")

            for source, axis in ((r044, "dx_mm"), (r045, "dy_mm")):
                for yaw in yaws:
                    key, est = f"yaw_{yaw}", estimates[yaw]
                    for a in source["conditions"][key].get("search", []):
                        if not reached_gripping(a["reason"]):
                            continue
                        delta = a[axis]
                        offset = [delta, 0] if axis == "dx_mm" else [0, delta]
                        task, model, report, _, starts = episode(
                            base, est, a["part"], fixture_for(styles, est, a["part"], *offset), est["tray"]["center_xy_m"])
                        require(report["reason"] == a["reason"] and task["grasp_site_world_m"] == a["site_m"], key + " search")
                        collect("search_preview", key, a["part"], offset, task, model, report, starts)
            summary["unfinished"].remove("search_preview")

            references = {}
            for yaw in yaws:
                key, est = f"yaw_{yaw}", estimates[yaw]
                rows = []
                if r044["conditions"][key].get("execution"):
                    rows.append((r044["conditions"][key]["execution"], [0, 0]))
                ex = r045["conditions"][key].get("execution")
                if ex and r045["conditions"][key]["outcome"] != "retained":  # 045 re-ran the 044 defaults
                    rows.append((ex, [0, ex["dy_mm"]]))
                for ex, offset in rows:
                    task, model, report, trace, starts = episode(
                        base, est, ex["part"], fixture_for(styles, est, ex["part"], *offset), trays[yaw],
                        physical=(xy, yaw))
                    require(report["reason"] == ex["reason"] and task["grasp_site_world_m"] == ex["site_m"], key + " execution")
                    collect("execution", key, ex["part"], offset, task, model, report, starts)
                    if offset == [0, 0] and report["reason"] == "pick_place_completed":
                        references[yaw] = (ex["part"], trace)
            ttt = next(s for s in summary["samples"] if s["group"] == "execution" and s["key"] == "yaw_285" and s["phase"] == "lift")
            require(ttt["frozen"]["path_fraction"] == d046["path"]["TTT"]["path_fraction"]
                    and d046["dynamics"]["TTT"]["free_first"] is None and ttt["label"] == "clear", "046 cross-check")
            require(len(references) == exp["expected_default_executions"], "Default execution count")
            summary["unfinished"].remove("execution")

            for yaw, (part, trace) in references.items():
                key, est = f"yaw_{yaw}", estimates[yaw]
                for tag, offset in exp["probe"]["top_offsets_m"].items():
                    spec, info = probe_spec(base, trace, trays[yaw], offset, exp["probe"]["half_size_m"])
                    task, model, report, _, starts = episode(base, est, part, fixture_for(styles, est, part), trays[yaw],
                                                             physical=(xy, yaw), spec=spec)
                    summary["runs"].append(dict(group="probe_scene", key=key, part=part, tag=tag, probe=info,
                                                reason=report["reason"]))
                    collect("probe_" + tag, key, part, [0, 0], task, model, report, starts, only=("transfer", "lower"))
            summary["unfinished"].remove("probe")

            groups = sorted({s["group"] for s in summary["samples"]})
            tables = dict(all=confusion(summary["samples"]),
                          by_group={g: confusion([s for s in summary["samples"] if s["group"] == g]) for g in groups},
                          by_phase={p: confusion([s for s in summary["samples"] if s["phase"] == p]) for p in GRIPPING})
            summary["tables"] = tables
            summary["decision"] = dict(selected=decide(tables["all"]), rule=exp["decision_rule"],
                                       draft_rule_selected=decide_draft(tables["all"]), draft_rule=exp["draft_rule"],
                                       errors={p: errors(tables["all"], p) for p in PREDICTORS})
            summary["timing_s"] = {k: dict(median=float(np.median([s[k + "_s"] for s in summary["samples"]])),
                                           max=float(max(s[k + "_s"] for s in summary["samples"])))
                                   for k in PREDICTORS}
            summary["unfinished"].remove("tables")
            rec.add_metric("samples", len(summary["samples"]), "count")
            for name in PREDICTORS:
                rec.add_metric(f"{name}_false_release", len(tables["all"][name]["false_release"]), "count")
                rec.add_metric(f"{name}_false_rejection", len(tables["all"][name]["false_rejection"]), "count")
            passed = not summary["unfinished"]
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        finish_run(rec, summary, passed, "All registered samples assessed by three predictors against nominal stepping truth.",
                   note="Deterministic simulation, null seed. Research sidecar only, product gate unchanged. Pending review.")
    if not passed:
        raise SystemExit("Inspect partial evidence. Do not retry this ID.")
