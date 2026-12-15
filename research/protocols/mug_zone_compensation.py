"""Old versus heading-compensated placement in the 甲/乙 zones. Injected replies, no model call."""
from pathlib import Path

import numpy as np

from first_robots import mug
from first_robots.mug_session import MugSession
from first_robots.mug_vision import CAMERAS
from research.protocols.mug_landing_compensation import split
from research.protocols.mug_revision import checked_trace, require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def run_arm(name, yaw, dy, text, reply, part, compensation):
    s = MugSession(lambda _: dict(text=reply, eos=True, source="injected"), yaw, vision=True,
                   heading_compensation=compensation)
    s.config["fixture"]["source_xy_m"][1] += dy
    first = s.turn(text)
    require(first["status"] == "ready" and first["part"] == part and not s.trace and not first["motion_started"],
            f"{name}: decision")
    last = s.turn("确认执行")
    report = last["report"]
    require(last["status"] == "completed" and last["part"] == part and report["released_on_support"]
            and report["region_b_contains_cylinder"] and last["observation"] == first["observation"],
            f"{name}: placement")
    target = s.config["zones"][first["zone"]]
    row = dict(zone=first["zone"], observation=first["observation"], target_xy_m=target,
               final_xy_m=report["final_cylinder_center_world_m"][:2], **split(s.trace, target))
    if "heading_compensation" in s.executed_task:
        row["compensation"] = s.executed_task["heading_compensation"]
    return s, row


def run(script, config):
    exp = read_json(config)
    files = [Path(__file__), ROOT / CAMERAS, ROOT / "config/sim_mug.json", ROOT / "config/sim_pick_place.json",
             ROOT / "research/protocols/mug_revision.py", ROOT / "research/protocols/mug_landing_compensation.py"]
    verified_result(exp["predecessor"], files)
    ref_run, _ = verified_result(exp["reference_run"], files)
    refs = {t[0]: checked_trace(ref_run, t[6], files) for t in exp["tests"] if t[6]}
    params = dict(experiment=exp, task=read_json(ROOT / "config/sim_pick_place.json"),
                  zones=read_json(ROOT / "config/sim_mug.json")["zones"],
                  proposal_source="injected_restricted_reply_no_inference")
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    summary = dict(conditions={}, skipped=[t[0] for t in exp["tests"]])
    with start_run(script, config, params, files, "Compare fixed and heading-rotated grasp offsets in the zone task.") as rec:
        passed = False
        try:
            out.mkdir(parents=True)
            for name, yaw, dy, text, reply, part, ref in exp["tests"]:
                row = summary["conditions"][name] = dict(scene=dict(yaw=yaw, dy_m=dy, text=text, reply=reply))
                for arm, compensation in (("old", False), ("new", True)):
                    s, result = run_arm(name, yaw, dy, text, reply, part, compensation)
                    row[arm] = result
                    if arm == "old":
                        require("heading_compensation" not in s.executed_task, f"{name}: old arm compensated")
                        if ref:
                            trace = refs[name]
                            require(set(s.trace) == set(trace) and all(np.array_equal(v, trace[k]) for k, v in s.trace.items()),
                                    f"{name}: old arm differs from saved trace")
                            result["matches_saved_trace"] = ref
                        continue
                    info = result.get("compensation", {})
                    require(info.get("applied") and info["residual_m"] < 1e-5, f"{name}: compensation")
                    path = out / f"{name}.npz"
                    np.savez_compressed(path, **s.trace)
                    rec.add_artifact(path)
                    result["trace"] = path.relative_to(ROOT).as_posix()
                row["lower_than_old"] = row["new"]["total_mm"] < row["old"]["total_mm"]
                print(name, part, {a: round(row[a]["total_mm"], 2) for a in ("old", "new")}, flush=True)
                summary["skipped"].remove(name)
            rows = summary["conditions"].values()
            summary["hypotheses"] = dict(all_lower_than_old=all(r["lower_than_old"] for r in rows),
                                         handle_within_limit_mm=exp["handle_error_limit_m"] * 1000,
                                         handle_new_mm={n: r["new"]["total_mm"] for n, r in summary["conditions"].items()
                                                        if r["new"]["observation"]["yaw"] == 180})
            passed = not summary["skipped"]
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
            print(summary["error"], summary["skipped"], flush=True)
        finish_run(rec, summary, passed, "Old arm reproduces saved 018 traces; both arms complete in the zone; compensation applied.",
                   note="Deterministic simulation, injected restricted replies, no model. Hypotheses reported only. Pending review.")
    if not passed:
        raise SystemExit("Review partial evidence, no retries")
