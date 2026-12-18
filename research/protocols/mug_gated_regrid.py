"""048–049. Re-evaluate the 24-heading tray grid with the 047-selected precheck in gripping phases.

048 stopped on a code defect (an endpoint refusal has no final pose). 049 reruns the same design with the
fix and must reproduce every row 048 had already written, timing aside.

Research replica of grasping._simulate_scene (segment "full" only). With gate=None it must reproduce the
product controller bit for bit. With a gate, only the pre-phase check of close, lift, transfer and lower
changes. Every step check, phase acceptance and placement check stays as in the product.
"""
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from first_robots import grasping, mug, tray
from first_robots.mug_vision import CAMERAS, capture_mug_depth, estimate_handle_heading
from first_robots.reachability import preflight_pick_place_endpoints
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_held_prediction import GRIPPING, TARGETED, fixture_for, perturbed, rollout
from research.protocols.mug_heading_grasp_map import PARTS, accepted, landed, side_for
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, sha256_bytes, start_run, verified_result

STOP = ("nonfinite_simulation_state", "simulator_warning")


def ensemble_gate(ensemble, part, motion):
    """Block a gripping phase if any perturbed copy shows a stopping event. Nominal physics excluded."""
    log = []

    def gate(model, data, goal, phase):
        start = perf_counter()
        members = [(f, m, rollout(model, data, goal, part, motion, phase, perturbed(model, f, m))) for f, m in ensemble]
        hit = next(((f, m, first) for f, m, first in members if first), None)
        log.append(dict(phase=phase, blocked=hit is not None, s=perf_counter() - start,
                        members=[dict(friction=f, mass=m, event=None if x is None else x["event"],
                                      step=None if x is None else x["step"]) for f, m, x in members]))
        if hit is None:
            return None
        f, m, first = hit
        return dict(gate="ensemble", friction=f, mass=m, event=first["event"], step=first["step"],
                    blocking_contacts=[list(c) for c in first["blocking_contacts"][:3]])
    gate.log = log
    return gate


def simulate(model, data, configuration, contact_check, gate=None):
    """grasping._simulate_scene for segment="full", with the gripping-phase precheck replaceable."""
    limits = grasping.robot_limits(model)
    motion = configuration["motion"]
    region = configuration["placement_region"]
    region_center = np.asarray(region["center_world_m"], dtype=float)
    closed = configuration["closed_gripper_command_rad"]
    sequence = grasping.PICK_PLACE_PHASES
    preflight = preflight_pick_place_endpoints(model, configuration, sequence=sequence)
    if preflight["status"] != "ready":
        return {"reason": "endpoint_preflight_" + preflight["status"] + ":" + preflight["blocking_phase"], "completed": False,
                "motion_started": False, "preflight": preflight, "phase_checkpoints": [], "side_pose_solutions": {}}, {}
    body_id = model.body("task_cylinder").id
    site_id = model.site("gripperframe").id
    trace = {name: [] for name in ("time_s", "qpos", "qvel", "ctrl", "cylinder_center_m", "site_world_m", "phase",
                                   "fixed_jaw_force_n", "moving_jaw_force_n", "floor_support_force_n")}
    checkpoints, solutions = [], {}
    if "tray_xy_m" in configuration:
        trace["tray_support_force_n"] = []

    def capture(phase):
        mujoco.mj_forward(model, data)
        contacts = contact_check(model, data)
        values = {"time_s": float(data.time), "qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "ctrl": data.ctrl.copy(),
                  "cylinder_center_m": data.xpos[body_id].copy(), "site_world_m": data.site_xpos[site_id].copy(), "phase": phase,
                  **{name: contacts[name] for name in ("fixed_jaw_force_n", "moving_jaw_force_n", "floor_support_force_n")}}
        if "tray_support_force_n" in trace:
            values["tray_support_force_n"] = contacts["tray_support_force_n"]
        for name, value in values.items():
            trace[name].append(value)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or not np.isfinite(data.ctrl).all():
            return "nonfinite_simulation_state"
        if any(warning.number > 0 for warning in data.warning):
            return "simulator_warning"
        if np.any(data.qpos[:6] < limits[:, 0]) or np.any(data.qpos[:6] > limits[:, 1]):
            return "actual_joint_limit_violation"
        if contacts["forbidden_penetrations"]:
            checkpoints.append({"phase": phase, "blocking_contacts": contacts["forbidden_penetrations"]})
            return "forbidden_actual_penetration"
        return None

    def execute_phase(phase, goal, duration, hold):
        error = capture(phase)
        if error:
            return error
        start = data.qpos[:6].copy()
        if gate is not None and phase in GRIPPING:
            blocked = gate(model, data, goal, phase)
            if blocked:
                checkpoints.append({"phase": phase, "gate": blocked})
                return "gate_predicted_contact"
        else:
            scratch = mujoco.MjData(model)
            for fraction in np.linspace(0, 1, motion["path_check_samples"]):
                scratch.qpos[:] = data.qpos
                scratch.qpos[:6] = start + fraction * (goal - start)
                mujoco.mj_forward(model, scratch)
                blocked = contact_check(model, scratch)["forbidden_penetrations"]
                if blocked:
                    checkpoints.append({"phase": phase, "path_fraction": float(fraction), "blocking_contacts": blocked})
                    return "forbidden_sampled_penetration"
        steps = int(np.ceil((duration + hold) / model.opt.timestep))
        for step in range(steps + 1):
            if step > 0:
                error = capture(phase)
                if error:
                    return error
            if step == steps:
                break
            fraction = min(1.0, step * model.opt.timestep / duration)
            smooth = fraction ** 2 * (3 - 2 * fraction)
            data.ctrl[:] = start + smooth * (goal - start)
            mujoco.mj_step(model, data)
        contacts = contact_check(model, data)
        axis = data.xmat[body_id].reshape(3, 3)[:, 2]
        cylinder = configuration["cylinder"]
        bottom_z = float(data.xpos[body_id, 2] - cylinder["half_height_m"] * abs(axis[2])
                         - cylinder["radius_m"] * np.sqrt(max(0, 1 - axis[2] ** 2)))
        checkpoints.append({"phase": phase, "cylinder_center_world_m": data.xpos[body_id].tolist(),
                            "cylinder_bottom_z_m": bottom_z, "contacts": contacts})
        return None

    reason = "pick_place_completed"
    error = execute_phase("fixture_settle", data.qpos[:6].copy(), configuration["fixture_settle_s"], motion["hold_s"])
    if error:
        reason = error
    if not error:
        for phase, target_name, gripping in sequence:
            goal = data.qpos[:6].copy()
            goal[5] = closed if gripping else configuration["initial_qpos_rad"][5]
            duration = motion["jaw_duration_s"] if target_name is None else motion["move_duration_s"]
            if target_name:
                pose = grasping.solve_side_pose(model, configuration[target_name], goal.tolist(), configuration["side_pose_ik"])
                solutions[phase] = pose
                if not pose["converged"]:
                    reason = "phase_ik_failed:" + phase
                    break
                goal = np.asarray(pose["qpos_rad"])
            error = execute_phase(phase, goal, duration, motion["hold_s"])
            if error:
                reason = error + ":" + phase
                break
            last = checkpoints[-1]
            contacts = last["contacts"]
            if phase in ("close", "lift", "transfer") and not (contacts["fixed_jaw_force_n"] > 0 and contacts["moving_jaw_force_n"] > 0):
                reason = "no_opposed_jaw_contact:" + phase
                break
            if phase in ("lift", "transfer") and not (last["cylinder_bottom_z_m"] > 0 and contacts["floor_support_force_n"] == 0
                                                     and contacts.get("tray_support_force_n", 0) == 0):
                reason = "object_not_lifted:" + phase
                break
        if reason == "pick_place_completed":
            error = execute_phase("final_settle", data.qpos[:6].copy(), motion["final_settle_s"], motion["hold_s"])
            if error:
                reason = error
    final_center = data.xpos[body_id].copy()
    radial_error = float(np.linalg.norm(final_center[:2] - region_center[:2]))
    region_contains = bool(radial_error + configuration["cylinder"]["radius_m"] <= region["radius_m"])
    contacts = contact_check(model, data)
    on_tray = "tray_xy_m" in configuration
    support = "tray_support_force_n" if on_tray else "floor_support_force_n"
    released = bool(contacts[support] > 0 and contacts["fixed_jaw_force_n"] == 0 and contacts["moving_jaw_force_n"] == 0)
    if on_tray:
        margin = tray.margin_xy(model, data)
        region_contains = bool(np.all(margin >= 0))
        released &= bool(contacts["floor_support_force_n"] == 0)
    if reason == "pick_place_completed" and not (region_contains and released):
        reason = "placement_postcondition_failed"
    report = {"reason": reason, "completed": reason == "pick_place_completed", "motion_started": bool(data.time > 0),
              "preflight": preflight, "phase_checkpoints": checkpoints, "side_pose_solutions": solutions,
              "final_cylinder_center_world_m": final_center.tolist(), "evaluation_only_radial_error_to_b_m": radial_error,
              "region_b_contains_cylinder": region_contains, "released_on_support": released,
              "final_cylinder_free_joint_velocity": data.qvel[6:].tolist()}
    if on_tray:
        report["tray"] = dict(margin_xy_m=margin.tolist(), support_n=contacts[support])
    return report, {name: np.asarray(values) for name, values in trace.items()}


def scene(base, est, part, fixture, scene_tray, physical=None):
    path = Path(base["model"])
    task = dict(base, tray_xy_m=list(scene_tray), tile=None)
    task = mug.configure(task, est["heading_deg"], part, fixture, model=mujoco.MjModel.from_xml_path(str(path)))
    yaw = est["heading_deg"]
    if physical is not None:
        task["cylinder"]["initial_center_world_m"][:2] = physical[0]
        yaw = physical[1]
    model, data = mug.scene(path, task, yaw)
    return task, model, data


def episode(base, est, part, fixture, scene_tray, physical=None, gate=None, product=False, *, entry_xz_mm=None):
    task, model, data = scene(base, est, part, fixture, scene_tray, physical)
    if entry_xz_mm is not None:
        x, y, z = task["grasp_site_world_m"]
        dx, dz = entry_xz_mm
        task["pregrasp_site_world_m"] = [x + dx / 1000, y, z + dz / 1000]
    check_fn = lambda m, d: mug.contacts(m, d, part)
    if product:
        report, trace = grasping._simulate_scene(model, data, task, check_fn)
    else:
        report, trace = simulate(model, data, task, check_fn, gate)
    require(report["reason"].split(":")[0] not in STOP, report["reason"])
    return task, report, trace


def same_run(a, b):
    """Replica faithfulness: identical reason, checkpoints, IK and every trace array."""
    (ta, ra, xa), (tb, rb, xb) = a, b
    keys = ("reason", "phase_checkpoints", "side_pose_solutions", "final_cylinder_center_world_m", "tray")
    return (ta == tb and all(ra.get(k) == rb.get(k) for k in keys) and xa.keys() == xb.keys()
            and all(np.array_equal(xa[k], xb[k]) for k in xa))


def outcome(task, report, trace, part):
    """An endpoint refusal never moves and has no final pose (048 stopped on this)."""
    final = report.get("final_cylinder_center_world_m")
    target = task["placement_region"]["center_world_m"][:2]
    last = report["phase_checkpoints"][-1] if report["phase_checkpoints"] else {}
    return dict(reason=report["reason"], accepted=accepted(report, part),
                landed=bool(trace and landed(report, trace, part)), site_m=task["grasp_site_world_m"],
                error_mm=None if final is None else float(1000 * np.linalg.norm(np.subtract(final[:2], target))),
                margin_xy_m=report.get("tray", {}).get("margin_xy_m"),
                stepped_contact=report["reason"].startswith("forbidden_actual_penetration"),
                blocking=last.get("gate") or last.get("blocking_contacts", [])[:3],
                final_forces_n={k: float(v[-1]) for k, v in trace.items() if k.endswith("_force_n")} if trace else {})


def untimed(value):
    """Drop wall-clock fields so deterministic rows from two runs can be compared."""
    if isinstance(value, dict):
        return {k: untimed(v) for k, v in value.items() if k not in ("s", "seconds")}
    if isinstance(value, list):
        return [untimed(v) for v in value]
    return value


def failed_progress(run_id, inputs):
    """Rows a stopped formal run already wrote. Its manifest must say failed and its hashes must hold."""
    manifest_path = ROOT / "research/runs" / f"{run_id}.json"
    manifest = read_json(manifest_path)
    expected = {item["path"]: item["sha256"] for item in manifest["artifacts"]}
    progress = ROOT / "research/artifacts" / run_id / "progress.jsonl"
    require(manifest["run_id"] == run_id and manifest["level"] == "formal" and manifest["results"]["passed"] is False
            and expected[progress.relative_to(ROOT).as_posix()] == sha256_bytes(progress.read_bytes()), f"Unverified {run_id}")
    inputs.extend([manifest_path, progress])
    rows = {}
    for line in progress.read_text(encoding="utf8").splitlines():
        record = json.loads(line)
        rows[(record["kind"], record["key"])] = untimed(record["row"])
    return rows


def search(base, styles, est, offsets, axis, gate_for, attempts):
    """Same order as 044/045: each offset tries handle then body. Stop at the first accepted preview."""
    for delta in offsets:
        offset = [delta, 0] if axis == 0 else [0, delta]
        for part in PARTS:
            gate = gate_for(part)
            task, report, trace = episode(base, est, part, fixture_for(styles, est, part, *offset), est["tray"]["center_xy_m"],
                                          gate=gate)
            row = dict(part=part, offset_mm=offset, **outcome(task, report, trace, part), gate_log=gate.log)
            attempts.append(row)
            if row["accepted"]:
                return part, offset
    return None


def landed_by(row):
    found = [f"default:{p}" for p in row["default_landed"]]
    found += [f"search_{n}:{e['execution']['part']}{e['execution']['offset_mm']}" for n, e in row.get("search", {}).items()
              if e.get("execution", {}).get("landed")]
    return found


def statistics(conditions, yaws, product_outcomes):
    """Cells with at least one landed independent execution, against the product grid (045 outcomes)."""
    executions = [c["execution"] for r in conditions.values() for c in r["default"].values() if "execution" in c]
    executions += [e["execution"] for r in conditions.values() for e in r.get("search", {}).values() if "execution" in e]
    product_cells = sorted(y for y in yaws if product_outcomes[y] in ("retained", "recovered"))
    gated_cells = sorted(y for y in yaws if landed_by(conditions[f"yaw_{y}"]))
    times = [g["s"] for e in executions for g in e["gate_log"]]
    return dict(
        product_cells=product_cells, gated_cells=gated_cells,
        gained=sorted(set(gated_cells) - set(product_cells)), lost=sorted(set(product_cells) - set(gated_cells)),
        landed_by={f"yaw_{y}": landed_by(conditions[f"yaw_{y}"]) for y in gated_cells},
        both_parts_landed=sorted(y for y in yaws if len(conditions[f"yaw_{y}"]["default_landed"]) == 2),
        executions=len(executions), execution_landed=sum(e["landed"] for e in executions),
        stepped_contacts=[e["reason"] for e in executions if e["stepped_contact"]],
        gate_blocks_in_execution=[e["reason"] for e in executions if e["reason"].startswith("gate_predicted_contact")],
        gate_seconds=dict(median=float(np.median(times)), max=float(max(times))) if times else None)


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json", ROOT / CAMERAS, ROOT / "config/sim_pick_place.json",
             ROOT / "config/sim_mug.json"]
    files += [ROOT / f"research/protocols/{name}.py" for name in
              ("mug_held_prediction", "mug_grasp_search", "mug_heading", "mug_heading_grasp_map", "mug_revision", "check_handoff")]
    m047, d047 = verified_result(exp["predecessor"], files)
    m045, r045 = verified_result(exp["lateral"], files)
    m044, r044 = verified_result(exp["axial"], files)
    m032, _ = verified_result(exp["benchmark"], files)
    earlier = failed_progress(exp["failed_attempt"], files)
    matched = []
    require(d047["decision"]["selected"] == exp["gate"] == "ensemble"
            and m047["execution"]["parameters"]["experiment"]["ensemble"] == exp["ensemble"], "047 decision or ensemble differs")
    grid = m032["execution"]["parameters"]["experiment"]
    base = read_json(ROOT / "config/sim_pick_place.json")
    mug_cfg = read_json(ROOT / "config/sim_mug.json")
    require(base == m032["execution"]["parameters"]["task"] and mug_cfg == m032["execution"]["parameters"]["mug"]
            and read_json(ROOT / CAMERAS) == m032["execution"]["parameters"]["calibration"], "032 inputs changed")
    styles = {k: mug_cfg["fixture"][k] for k in PARTS}
    motion = base["motion"]
    ensemble = [(f, m) for f in exp["ensemble"]["friction_scale"] for m in exp["ensemble"]["mass_scale"]]
    gate_for = lambda part: ensemble_gate(ensemble, part, motion)
    offsets = dict(x=(0, m044["execution"]["parameters"]["experiment"]["x_offsets_mm"]),
                   y=(1, m045["execution"]["parameters"]["experiment"]["y_offsets_mm"]))
    xy = grid["source_xy_m"]
    yaws = sorted(grid["yaws"])
    require(yaws == list(range(0, 360, 15)), "Unexpected heading grid")
    params = dict(experiment=exp, task=base, mug=mug_cfg, grid=grid, calibration=m032["execution"]["parameters"]["calibration"])
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    progress = out / "progress.jsonl"
    summary = dict(replica={}, conditions={}, unfinished=["observe", "replica", "default", "search", "tables"])
    with start_run(script, config, params, files, "With the 047-selected gripping-phase precheck, how many of the 24 headings complete?") as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        out.mkdir(parents=True)
        passed = False

        def save(kind, key, payload):
            text = json.dumps(dict(kind=kind, key=key, row=payload), allow_nan=False)
            if (kind, key) in earlier:
                require(untimed(json.loads(text)["row"]) == earlier[(kind, key)], f"{kind} {key} differs from 048")
                matched.append(f"{kind}:{key}")
            with progress.open("a", encoding="utf8", newline="\n") as stream:
                print(text, file=stream)

        try:
            estimates, trays = {}, {}
            for yaw in yaws:
                key = f"yaw_{yaw}"
                tray_xy = grid["trays"][side_for(grid, yaw)]
                est = estimate_handle_heading(capture_mug_depth(dict(deepcopy(base), tray_xy_m=tray_xy), xy, yaw), with_tray=True)
                old = r045["conditions"][key]
                require((est["heading_deg"], est["center_xy_m"], est["tray"]["center_xy_m"], tray_xy)
                        == (old["heading_deg"], old["center_xy_m"], old["tray_est_xy_m"], old["tray_xy_m"]), key + " observation")
                estimates[yaw], trays[yaw] = est, tray_xy
            summary["unfinished"].remove("observe")

            # A. The replica without a gate must equal the product on every registered default run.
            pairs = 0
            for yaw in yaws:
                key, est = f"yaw_{yaw}", estimates[yaw]
                runs = [(part, [0, 0], None) for part in PARTS]
                if r044["conditions"][key].get("execution"):
                    runs.append((r044["conditions"][key]["execution"]["part"], [0, 0], (xy, yaw)))
                ex = r045["conditions"][key].get("execution")
                if ex and r045["conditions"][key]["outcome"] != "retained":
                    runs.append((ex["part"], [0, ex["dy_mm"]], (xy, yaw)))
                for part, offset, physical in runs:
                    scene_tray = trays[yaw] if physical else est["tray"]["center_xy_m"]
                    args = (base, est, part, fixture_for(styles, est, part, *offset), scene_tray, physical)
                    require(same_run(episode(*args, product=True), episode(*args)), f"{key} {part} replica")
                    pairs += 1
            summary["replica"] = dict(identical_pairs=pairs)
            summary["unfinished"].remove("replica")

            # B. Defaults with the gate: preview both parts, execute every accepted part in the true scene.
            for yaw in yaws:
                key, est = f"yaw_{yaw}", estimates[yaw]
                row = summary["conditions"][key] = dict(default={}, product_default={}, product_outcome=r045["conditions"][key]["outcome"])
                for part in PARTS:
                    old = next(a for a in r044["conditions"][key]["baseline"] if a["part"] == part)
                    gate = gate_for(part)
                    task, report, trace = episode(base, est, part, fixture_for(styles, est, part), est["tray"]["center_xy_m"], gate=gate)
                    cell = row["default"][part] = dict(preview=dict(outcome(task, report, trace, part), gate_log=gate.log))
                    row["product_default"][part] = dict(passed=old["passed"], reason=old["reason"])
                    if cell["preview"]["accepted"]:
                        gate = gate_for(part)
                        task, report, trace = episode(base, est, part, fixture_for(styles, est, part), trays[yaw],
                                                      physical=(xy, yaw), gate=gate)
                        cell["execution"] = dict(outcome(task, report, trace, part), gate_log=gate.log)
                row["default_landed"] = [p for p in PARTS if row["default"][p].get("execution", {}).get("landed")]
                save("default", key, row)
                print(key, {p: (row["default"][p]["preview"]["reason"], row["default"][p].get("execution", {}).get("reason"))
                            for p in PARTS}, flush=True)
            summary["unfinished"].remove("default")

            # C. Cells with no accepted default preview: the 044 X and 045 Y searches, each axis on its own.
            for yaw in yaws:
                key, est = f"yaw_{yaw}", estimates[yaw]
                row = summary["conditions"][key]
                if any(row["default"][p]["preview"]["accepted"] for p in PARTS):
                    continue
                row["search"] = {}
                for name, (axis, values) in offsets.items():
                    attempts = []
                    start = perf_counter()
                    choice = search(base, styles, est, values, axis, gate_for, attempts)
                    entry = row["search"][name] = dict(attempts=attempts, seconds=perf_counter() - start)
                    if choice:
                        part, offset = choice
                        gate = gate_for(part)
                        task, report, trace = episode(base, est, part, fixture_for(styles, est, part, *offset), trays[yaw],
                                                      physical=(xy, yaw), gate=gate)
                        entry["execution"] = dict(outcome(task, report, trace, part), part=part, offset_mm=offset, gate_log=gate.log)
                    save("search_" + name, key, entry)
                    print(key, name, len(attempts), choice, entry.get("execution", {}).get("reason"), flush=True)
            summary["unfinished"].remove("search")

            summary["statistics"] = statistics(summary["conditions"], yaws,
                                               {y: r045["conditions"][f"yaw_{y}"]["outcome"] for y in yaws})
            gated_cells = summary["statistics"]["gated_cells"]
            require(len(matched) == len(earlier), "Not every 048 row was reproduced")
            summary["reproduced_048_rows"] = matched
            summary["unfinished"].remove("tables")
            rec.add_metric("gated_cells", len(gated_cells), "count")
            rec.add_metric("stepped_contacts_in_execution", len(summary["statistics"]["stepped_contacts"]), "count")
            passed = not summary["unfinished"]
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        finish_run(rec, summary, passed, "Replica identical without a gate; all 24 headings re-evaluated with the 047 gate.",
                   note="Deterministic simulation, null seed. Research sidecar only, product gate unchanged. Pending review.")
    if not passed:
        raise SystemExit("Inspect partial evidence. Do not retry this ID.")
