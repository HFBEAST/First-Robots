"""Live bounded language and depth-driven selection in the occupied tray scene."""
import json
from pathlib import Path

import mujoco
import numpy as np

from first_robots import mug
from first_robots.mug_astra import OPTIONS, TRAY_SYSTEM, VERSION, astra_model
from first_robots.mug_session import MugSession, TrayScene
from research.protocols.mug_revision import require
from research.protocols.mug_tray_dialogue import inputs
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def inspect_trace(session, row, out, rec):
    plan = row["landing_x_m"]
    task = row["task"] = session.executed_task
    report = row["result"]["report"]
    trace = session.trace
    path = out / (row["name"] + ".npz")
    np.savez_compressed(path, **trace)
    rec.add_artifact(path)
    row["trace"] = path.relative_to(ROOT).as_posix()
    require(row["result"]["completed"] and report["released_on_support"] and min(report["tray"]["margin_xy_m"]) >= 0
            and trace["tray_support_force_n"][-1] > 0 and all(trace[k][-1] == 0 for k in
            ("floor_support_force_n", "moving_jaw_force_n", "fixed_jaw_force_n")), "Load transfer")
    require(task["placement_region"]["center_world_m"][0] == plan, "Target changed")
    if task["tile"] is None:
        return
    model, data = mug.scene(task["model"], task, session.yaw)
    tile = model.geom("tray_tile").id
    touches = 0
    for qpos in trace["qpos"]:
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        touches += int(any(tile in (ct.geom1, ct.geom2) for ct in data.contact))
    base = data.geom("body_base")
    axis = base.xmat.reshape(3, 3)[0, 2]
    extent = .035*np.sqrt(1-axis**2) + .003*abs(axis)
    gap = abs(base.xpos[0] - data.geom("tray_tile").xpos[0]) - .04 - extent
    row.update(replayed_frames=len(trace["qpos"]), tile_contact_frames=touches,
               bottom_gap_x_mm=float(gap*1000), bottom_x_m=float(base.xpos[0]))
    require(touches == 0 and gap > 0 and (base.xpos[0]-task["tray_xy_m"][0]) *
            (task["tile"][0]-task["tray_xy_m"][0]) < 0, "Tile contact or wrong side")


def run(script, config):
    exp = read_json(config)
    files = inputs(__file__) + [ROOT / "research/protocols/mug_tray_dialogue.py"]
    parent, prior = verified_result(exp["predecessor"], files)
    require(not prior["skipped"] and len(prior["conditions"]) == 8, "Check 024")
    previous = parent["execution"]["parameters"]
    scenes = {r[0]: r[1:3] for r in previous["experiment"]["tests"]}
    params = dict(experiment=exp, task=previous["task"], center=previous["center"], system=TRAY_SYSTEM,
                  options=OPTIONS, version=VERSION, monthly_reference_jpy=20000)
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    summary = dict(conditions={}, skipped=[r[0] for r in exp["tests"]], attempts=[], prompt_tokens=0,
                   completion_tokens=0, cached_tokens=0, cache_write_tokens=0)
    journal = out / "progress.jsonl"

    def write(value):
        with journal.open("a", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")

    with astra_model(tray=True) as (_, infer), start_run(
            script, config, params, files, "Select and verify placements beside a stationary tile.") as rec:
        passed = False
        out.mkdir(parents=True)
        try:
            def predict(text, context):
                require(name in summary["skipped"] and name not in summary["attempts"] and proposal
                        and context["observation"] == reference and set(context["previews"]) == {"托盘"}, "Request")
                write(dict(attempt=name, text=text, context=context))
                summary["attempts"].append(name)
                raw = infer(text, context)
                write(dict(response=name, raw=raw))
                require(raw["eos"] and raw["usage"] and raw["text"], "Incomplete reply")
                for field in ("prompt_tokens", "completion_tokens"):
                    summary[field] += raw["usage"][field]
                for field in ("cached_tokens", "cache_write_tokens"):
                    summary[field] += raw["usage"]["prompt_tokens_details"].get(field, 0)
                return raw

            for name, scene, proposal, outcome in exp["tests"]:
                yaw, tile = scenes[scene]
                reference = prior["conditions"][scene]["estimate"]
                s = MugSession(predict, yaw, contextual=True, tray=TrayScene(params["center"], tile))
                row = summary["conditions"][name] = dict(name=name)
                text = "请把桌上的杯子放进托盘里。"
                if name == "restricted":
                    text += "只能夹杯把。"
                first = row["first"] = s.turn(text)
                print(name, first.get("model", {}).get("text"), first["status"], flush=True)
                expected = "ready" if outcome in ("changed", "completed") else outcome
                require(first["status"] == expected and first.get("proposal") == proposal
                        and first["observation"] == reference and not s.trace and not first["motion_started"]
                        and bool(s.plan) == (expected == "ready"), "Decision mismatch")
                if proposal:
                    require(first["zone"] == "托盘" and first["restriction"] ==
                            ("杯把" if name == "restricted" else "不限"), "Restriction mismatch")
                else:
                    require(not first["previews"] and "model" not in first and "放不下" in first["message"], "Space gate")
                if name == "restricted":
                    require(first["context"]["previews"]["托盘"]["杯身"]["passed"], "Restriction untested")
                if s.plan:
                    x = row["landing_x_m"] = s.plan.landing_x_m
                    require(x in reference["tray"]["landing_x_m"] and s.plan.part == proposal, "Target binding")
                    if tile:
                        require(list(s.plan.tile) == reference["tray"]["tile"] and s.plan.tile[0] != tile[0],
                                "Plan used fixture")
                    if scene == "left":
                        trials = first["landing_trials"]
                        require(not trials[0]["passed"] and "tray_tile" in str(trials[0]["contacts"])
                                and trials[1]["passed"] and trials[1]["x_m"] == x, "Failed candidate not replaced")
                if outcome == "changed":
                    s.tray.tile = scenes["thick"][1]
                last = row["result"] = s.turn("确认执行")
                if outcome == "completed":
                    require(last["observation"] == reference and last["status"] == outcome, "Placement")
                    inspect_trace(s, row, out, rec)
                    print(name, row.get("bottom_gap_x_mm"), flush=True)
                else:
                    require(not s.trace and not last["motion_started"] and not s.plan and last["status"] ==
                            ("changed" if outcome == "changed" else "no_plan"), "Unexpected dispatch")
                    if outcome == "changed":
                        row["repeat"] = s.turn("确认执行")
                        require(last["observation"] == prior["conditions"]["thick"]["estimate"]
                                and row["repeat"]["status"] == "no_plan" and not s.trace, "Stale dispatch")
                summary["skipped"].remove(name)
            passed = len(summary["conditions"]) == 8 and len(summary["attempts"]) == 7 and not summary["skipped"]
        except Exception as exc:
            summary["error"] = type(exc).__name__
            print(summary["error"], summary["skipped"], flush=True)
        if journal.is_file():
            rec.add_artifact(journal)
        rec.add_metric("requests_attempted", len(summary["attempts"]), "count")
        finish_run(rec, summary, passed, "Three placements, no contact with tile and five non-executions.",
                   note="Cloud inference without seed. Virtual scene and synthetic instructions only. Pending review.")
    if not passed:
        raise SystemExit("Review partial evidence, no retries")
