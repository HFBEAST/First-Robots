"""Replay verified linguistic deltas while recomputing paired-depth observations and contact physics."""
from pathlib import Path

import numpy as np

from first_robots.mug_session import MugSession
from first_robots.mug_vision import CAMERAS
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def replay(rows):
    replies = {row["input"]: row["model"] for row in rows}
    return replies.__getitem__


def run(script, config):
    exp = read_json(config)
    files = [Path(__file__), ROOT / CAMERAS, ROOT / "config/sim_mug.json",
             ROOT / "config/sim_pick_place.json", ROOT / "research/protocols/mug_revision.py"]
    parent, vision = verified_result(exp["predecessor"], files)
    _, language = verified_result(parent["baseline"]["reference"], files)
    params = dict(parent["execution"]["parameters"], experiment=exp)
    require(not vision["skipped"] and not language["skipped"], "Incomplete prerequisite")
    scenes = {t[0]: t[1:3] for t in parent["execution"]["parameters"]["experiment"]["tests"]}
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    summary = dict(conditions={}, skipped=[t[0] for t in exp["tests"]])
    with start_run(script, config, params, files, "Real depth frames with frozen language responses in MuJoCo.") as rec:
        passed = False
        try:
            out.mkdir(parents=True)
            correction = [language["control"], language["conditions"]["correction"]]
            check = MugSession(replay(correction))
            initial, revised = summary["correction"] = [check.turn(r["input"]) for r in correction]
            require(initial["zone"] == "甲" and revised["zone"] == "乙" and revised["restriction"] == "杯把"
                    and revised["status"] == "ready" and not check.trace, "Correction still blocked")
            for name, source, scene, expected, part in exp["tests"]:
                request = language["conditions"][source]
                require(request["fields_match"] and request["decision_match"], "Unverified model output")
                yaw, dy = scenes[scene]
                session = MugSession(replay([request]), yaw, vision=True)
                xy = session.config["fixture"]["source_xy_m"]
                xy[1] += dy
                row = summary["conditions"][name] = {}
                before = row["proposal"] = session.turn(request["input"])
                pose = before["observation"]
                require(pose == vision["conditions"][scene]["estimate"] and not session.trace
                        and before["zone"] == request["zone"] and before["restriction"] == request["restriction"],
                        "Observation or constraints changed")
                if expected == "blocked":
                    require(not session.plan and before["status"] == expected and before["previews"]
                            and all(not c["passed"] for c in before["previews"]), "Unexpected plan")
                    require(session.turn("确认执行")["status"] == "no_plan" and not session.trace, "Blocked dispatch")
                else:
                    require(session.plan and list(session.plan.center_xy_m) == pose["center_xy_m"]
                            and session.plan.yaw == pose["yaw"], "Not image-bound")
                    if name == "changed":
                        xy[1] += scenes["shift"][1]
                    last = row["result"] = session.turn("确认执行")
                    require(last["status"] == expected, "Execution mismatch")
                    if name == "changed":
                        require(not session.trace and session.plan is None and last["observation"] != pose,
                                "Stale dispatch")
                    else:
                        require(last["observation"] == pose and last["part"] == part and last["completed"]
                                and last["report"]["released_on_support"] and last["report"]["region_b_contains_cylinder"],
                                "Placement or release failed")
                        site = row["grasp_site_m"] = session.executed_task["grasp_site_world_m"]
                        expected_site = np.array(params["fixture"]["handle" if part == "杯把" else "body"]["xy_offset_m"])
                        if part == "杯把":
                            expected_site += .067 * np.array([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))])
                        expected_site += pose["center_xy_m"]
                        require(np.array_equal(session.trace["cylinder_center_m"][0, :2], xy)
                                and np.array_equal(site[:2], expected_site), "Target binding failed")
                        path = out / (name + ".npz")
                        np.savez_compressed(path, **session.trace)
                        rec.add_artifact(path)
                        row["trace"] = path.relative_to(ROOT).as_posix()
                print(name, before["status"], row.get("result", {}).get("status"), flush=True)
                summary["skipped"].remove(name)
            passed = len(summary["conditions"]) == 9 and not summary["skipped"]
        except Exception as exc:
            summary["error"] = repr(exc)
            print(summary["error"], summary["skipped"])
        rec.add_metric("checked", len(exp["tests"]) - len(summary["skipped"]), "count")
        finish_run(rec, summary, passed, "Visual binding, verified language restrictions and physical outcomes.")
    if not passed:
        raise SystemExit("Review joint evidence")
