"""Old versus heading-compensated tray placement, injected proposals, no model call."""
import math
from pathlib import Path

import mujoco
import numpy as np

from first_robots import mug, tray
from first_robots.mug_session import MugSession, TrayScene, tile_gap
from research.protocols.mug_revision import checked_trace, require
from research.protocols.mug_tray_dialogue import inputs
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def inject(text, context):
    """Choose the first passing part from the real previews. Not a model output."""
    previews = context["previews"]["托盘"]
    passing = [p for p in ("杯把", "杯身") if previews[p]["passed"]]
    return dict(text="搬杯|托盘|未提|" + (passing[0] if passing else "受阻"), eos=True, source="injected")


def _yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))


def split(trace, target):
    """Residual parts in mm against the commanded mug centre. Rigid uses the mug's own turn."""
    phase, cup, site, q = trace["phase"], trace["cylinder_center_m"][:, :2], trace["site_world_m"][:, :2], trace["qpos"]
    grasp, lower = np.where(phase == "close")[0][-1], np.where(phase == "lower")[0][-1]
    turn = _yaw(q[lower, 9:13]) - _yaw(q[grasp, 9:13])
    c, s = math.cos(turn), math.sin(turn)
    rigid = site[lower] + np.array([[c, -s], [s, c]]) @ (cup[grasp] - site[grasp])
    mm = lambda a, b: float(np.linalg.norm(np.asarray(a) - np.asarray(b)) * 1000)
    return dict(rigid_mm=mm(rigid, target), sag_mm=mm(cup[lower], rigid), release_mm=mm(cup[-1], cup[lower]),
                total_mm=mm(cup[-1], target), mug_turn_deg=math.degrees(turn))


def tile_frames(session):
    task = session.executed_task
    model, data = mug.scene(task["model"], task, session.yaw)
    tile, touches = model.geom("tray_tile").id, 0
    for qpos in session.trace["qpos"]:
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        touches += int(any(tile in (ct.geom1, ct.geom2) for ct in data.contact))
    return touches, len(session.trace["qpos"])


def run_arm(name, xy, yaw, tile, outcome, part, text, options):
    s = MugSession(inject, yaw, contextual=True, tray=TrayScene(tuple(xy), tuple(tile) if tile else None), **options)
    first = s.turn(text)
    row = dict(first_status=first["status"], proposal=first.get("model", {}).get("text"),
               landing_trials=first.get("landing_trials", []))
    expected = "ready" if outcome == "completed" else outcome
    require(first["status"] == expected and not s.trace and not first["motion_started"], f"{name}: decision")
    if outcome == "no_space":
        require("model" not in first and not first["previews"], f"{name}: space gate")
    else:
        require(first["model"]["text"].split("|")[-1] == part, f"{name}: injected proposal")
    last = s.turn("确认执行")
    row.update(status=last["status"], motion_started=last["motion_started"], completed=last["completed"])
    if outcome != "completed":
        require(not s.trace and not last["motion_started"] and last["status"] == "no_plan", f"{name}: dispatch")
        return s, row
    report = last["report"]
    require(last["status"] == "completed" and last["part"] == part and report["released_on_support"]
            and min(report["tray"]["margin_xy_m"]) >= 0 and s.trace["tray_support_force_n"][-1] > 0
            and all(s.trace[k][-1] == 0 for k in ("floor_support_force_n", "fixed_jaw_force_n", "moving_jaw_force_n")),
            f"{name}: load transfer")
    target = s.executed_task["placement_region"]["center_world_m"][:2]
    row.update(target_xy_m=target, final_xy_m=report["final_cylinder_center_world_m"][:2],
               wall_margin_mm=float(min(report["tray"]["margin_xy_m"]) * 1000), **split(s.trace, target),
               landing_x_m=s.plan.landing_x_m if s.plan else target[0])
    if "heading_compensation" in s.executed_task:
        row["compensation"] = s.executed_task["heading_compensation"]
    if tile:
        row["tile_gap_mm"] = tile_gap(report, tile) * 1000
        row["tile_contact_frames"], row["replayed_frames"] = tile_frames(s)
    return s, row


def run(script, config):
    exp = read_json(config)
    files = inputs(__file__) + [ROOT / "research/protocols/mug_tray_dialogue.py"]
    parents = {}
    for rid in sorted({t[4] for t in exp["tests"] if t[4]} | {exp["predecessor"]}):
        parents[rid] = verified_result(rid, files)[0]
    refs = {t[0]: checked_trace(parents[t[4]], t[5], files) for t in exp["tests"] if t[5]}
    clearance, limit = exp["tile_clearance_m"], exp["handle_error_limit_m"]
    params = dict(experiment=exp, task=read_json(ROOT / "config/sim_pick_place.json"),
                  proposal_source="injected_from_previews_no_inference", tile_half_m=tray.TILE_HALF,
                  base_radius_m=mug.BASE_RADIUS)
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    arms = dict(old={}, new=dict(heading_compensation=True, tile_clearance_m=clearance))
    summary = dict(conditions={}, skipped=[t[0] for t in exp["tests"]])
    with start_run(script, config, params, files, "Compare fixed and heading-rotated grasp offsets on tray placement.") as rec:
        passed = False
        try:
            out.mkdir(parents=True)
            for name, xy, yaw, tile, _, ref, part, outcome in exp["tests"]:
                row = summary["conditions"][name] = dict(scene=dict(tray_xy_m=xy, yaw=yaw, tile=tile))
                for arm, options in arms.items():
                    s, result = run_arm(name, xy, yaw, tile, outcome, part, exp["instruction"], options)
                    row[arm] = result
                    if outcome != "completed":
                        continue
                    if arm == "old":
                        trace = refs[name]
                        require(set(s.trace) == set(trace) and all(np.array_equal(v, trace[k]) for k, v in s.trace.items()),
                                f"{name}: control differs from saved trace")
                        result["matches_saved_trace"] = ref
                        continue
                    info = result.get("compensation", {})
                    require(info.get("applied") and info["residual_m"] < 1e-5, f"{name}: compensation")
                    if tile:
                        accepted = [t for t in result["landing_trials"] if t["passed"]]
                        require(result["tile_contact_frames"] == 0 and result["tile_gap_mm"] >= clearance * 1000
                                and accepted and all(t["tile_gap_m"] >= clearance for t in accepted), f"{name}: tile clearance")
                    if name == "left":
                        trials = result["landing_trials"]
                        require(trials[0]["reason"] == "tile_clearance_below_minimum" and not trials[0]["contacts"]
                                and trials[1]["passed"], f"{name}: midpoint not rejected by clearance")
                    path = out / f"{name}.npz"
                    np.savez_compressed(path, **s.trace)
                    rec.add_artifact(path)
                    result["trace"] = path.relative_to(ROOT).as_posix()
                if outcome == "completed":
                    old, new = row["old"]["total_mm"], row["new"]["total_mm"]
                    row["hypotheses"] = dict(lower_than_old=new < old,
                                             handle_within_limit=(new <= limit * 1000) if part == "杯把" else None)
                print(name, outcome, {a: round(row[a].get("total_mm", float("nan")), 1) for a in arms}, flush=True)
                summary["skipped"].remove(name)
            done = [r for r in summary["conditions"].values() if "hypotheses" in r]
            summary["hypotheses"] = dict(
                handle_within_limit=[n for n, r in summary["conditions"].items() if r.get("hypotheses", {}).get("handle_within_limit")],
                handle_over_limit=[n for n, r in summary["conditions"].items() if r.get("hypotheses", {}).get("handle_within_limit") is False],
                all_lower_than_old=all(r["hypotheses"]["lower_than_old"] for r in done),
                left_gap_mm=dict(old_025=2.6885205863748443, new=summary["conditions"]["left"]["new"]["tile_gap_mm"]))
            passed = not summary["skipped"]
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
            print(summary["error"], summary["skipped"], flush=True)
        finish_run(rec, summary, passed, "Old arm reproduces saved traces; new arm places with >=10 mm tile gap; same non-executions.",
                   note="Deterministic simulation, injected proposals, no model. Hypothesis metrics are reported only. Pending review.")
    if not passed:
        raise SystemExit("Review partial evidence, no retries")
