"""Controlled proposals for tray sessions, with real paired depth and physics."""
from pathlib import Path

import numpy as np

from first_robots.mug_session import MugSession, TrayScene
from first_robots.mug_vision import CAMERAS
from research.protocols.mug_revision import checked_trace, require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def inputs(script_file):
    return [Path(script_file), ROOT / CAMERAS, ROOT / "config/sim_mug.json",
            ROOT / "config/sim_pick_place.json", ROOT / "research/protocols/mug_revision.py"]


def check_placement(s, row, scene, reference=None):
    last = row["turns"][-1]
    obs = row["turns"][-2]["observation"]
    report = last["report"]
    target = obs["tray"]["center_xy_m"]
    require(last["completed"] and last["observation"] == obs and last["part"] == row["turns"][-2]["part"]
            and s.executed_task["placement_region"]["center_world_m"][:2] == target and scene != target
            and list(s.executed_task["tray_xy_m"]) == scene and report["released_on_support"]
            and min(report["tray"]["margin_xy_m"]) >= 0 and s.trace["tray_support_force_n"][-1] > 0
            and all(s.trace[k][-1] == 0 for k in ("floor_support_force_n", "fixed_jaw_force_n", "moving_jaw_force_n")),
            "Tray verification failed")
    if reference is not None:
        require(set(s.trace) == set(reference) and all(np.array_equal(v, reference[k]) for k, v in s.trace.items()),
                "Different physical trajectory")


def run(script, config):
    exp = read_json(config)
    files = inputs(__file__)
    parent, prior = verified_result(exp["predecessor"], files)
    require(not prior["skipped"] and len(prior["conditions"]) == 8, "Check 021")
    scenes = {k: prior["conditions"][k]["task"]["tray_xy_m"] for k in ("gold", "opposite")}
    scenes.update(missing=None, far=[.54, -.12])
    refs = {k: checked_trace(parent, prior["conditions"][k]["trace"], files) for k in ("gold", "opposite")}
    params = dict(experiment=exp, task=read_json(ROOT / "config/sim_pick_place.json"), scenes=scenes,
                  proposal_source="injected_test_values_no_inference")
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    summary = dict(conditions={}, skipped=[t[0] for t in exp["tests"]])
    with start_run(script, config, params, files, "Test the tray interface offline, including incorrect proposals.") as rec:
        passed = False
        try:
            out.mkdir(parents=True)
            for name, yaw, scene, turns, end in exp["tests"]:
                row = summary["conditions"][name] = dict(turns=[], calls=[])
                def inject(text, context):
                    expected, reply, _, _ = turns[len(row["calls"])]
                    require(text == expected and reply and set(context["previews"]) == {"托盘"}, "Unexpected inference")
                    row["calls"].append(text)
                    return dict(text=reply, eos=True, source="injected")
                s = MugSession(inject, yaw, contextual=True, tray=TrayScene(scenes[scene]))
                for text, proposed, status, restriction in turns:
                    r = s.turn(text)
                    row["turns"].append(r)
                    require(not s.trace and not r["motion_started"] and r["status"] == status
                            and r["restriction"] == restriction and bool(s.plan) == (status == "ready"), "Wrong decision")
                    if proposed:
                        require(r["yaw"] == yaw and r["model"]["text"] == proposed, "Observation or proposal changed")
                    else:
                        require(not r["previews"] and "托盘" in r["message"], "Missing tray not explained")
                    if s.plan:
                        require(s.plan.part == proposed.split("|")[-1] and s.plan.zone == "托盘" and
                                list(s.plan.tray_xy_m) == r["observation"]["tray"]["center_xy_m"], "Plan not bound")
                if end == "changed":
                    s.tray.xy_m = scenes["opposite"]
                final = s.turn("确认执行")
                row["turns"].append(final)
                require(final["status"] == end, "Unexpected confirmation")
                if end == "completed":
                    check_placement(s, row, scenes[scene], refs[scene] if yaw == 180 else None)
                    path = out / (name + ".npz")
                    np.savez_compressed(path, **s.trace)
                    rec.add_artifact(path)
                    row["trace"] = path.relative_to(ROOT).as_posix()
                else:
                    require(not s.plan and not s.trace and not final["motion_started"], "Unauthorized movement")
                    if end == "changed":
                        again = s.turn("确认执行")
                        fresh = s.turn("重新观察")
                        row["turns"].extend([again, fresh])
                        require(again["status"] == "no_plan" and fresh["status"] == "ready" and fresh["restriction"] == "杯把"
                                and s.plan.tray_xy_m[1] < 0 and not s.trace, "Old plan reused")
                require(len(row["calls"]) == sum(t[1] is not None for t in turns), "Wrong call count")
                summary["skipped"].remove(name)
                print(name, [t["status"] for t in row["turns"]], flush=True)
            passed = len(summary["conditions"]) == 9 and not summary["skipped"]
        except Exception as exc:
            summary["error"] = repr(exc)
            print(summary["error"], summary["skipped"])
        rec.add_metric("checked", len(exp["tests"]) - len(summary["skipped"]), "count")
        finish_run(rec, summary, passed, "Offline proposal gating, reobservation and tray load transfer.")
    if not passed:
        raise SystemExit("Check first discrepancy before any paid inference")
