"""Measure public session behavior. Expected outcomes never enter the model or controller."""
import hashlib
from pathlib import Path

import numpy as np

from first_robots.mug_language import SYSTEM, local_model
from first_robots.mug_session import CONFIG, MugSession
from research.protocols.mug_revision import checked_trace, require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def check_turn(row, session, status):
    require(row["status"] == status and row["message"], "Incorrect turn or missing feedback")
    require(row["motion_started"] == row["completed"] == bool(session.trace) == (status == "completed"),
            "Unexpected execution")
    if "model" in row:
        require(row["model"]["eos"] and len(row["model"]["ids"]) <= 32, "Invalid model output")
    if status == "ready":
        plan = session.plan
        require(plan and plan.revision == row["revision"] and row["previews"][-1]["passed"]
                and plan.zone == row["zone"] and plan.part == row["part"]
                and plan.part in row["message"] and plan.zone + "区" in row["message"], "Plan mismatch")
    else:
        require(session.plan is None, "Stale plan")
    if status == "blocked":
        require(row["previews"] and all(not c["passed"] and c["reason"] == "forbidden_sampled_penetration:descend"
                                        for c in row["previews"]) and "碰撞" in row["message"], "Unexpected blocker")
    elif status != "ready":
        require(not row["previews"], "Unexpected preview")


def evaluate(case, infer, refs, turns):
    name, yaw, inputs, expected, zone, restriction, part = case
    s = MugSession(infer, yaw)
    for text, status in zip(inputs, expected, strict=True):
        row = s.turn(text)
        turns.append(row)
        check_turn(row, s, status)
    last = turns[-1]
    require((last["zone"], last["restriction"], last.get("part")) == (zone, restriction, part),
            "Incorrect final intent")
    if name in ("redirect", "cancel", "withdraw", "unknown"):
        require(turns[0]["zone"] == "甲" and turns[0]["restriction"] == "杯把"
                and turns[0]["revision"] < turns[1]["revision"], "Incorrect initial request or revision")
    if name in ("limited", "blocked", "body"):
        require([p["part"] for p in turns[0]["previews"]] == (["杯身"] if name == "limited" else ["杯把", "杯身"]),
                "Wrong candidate set")
    if name in ("complete", "withdraw"):
        question = turns[0 if name == "complete" else 1]
        require(question["zone"] is None and "甲区" in question["message"] and "乙区" in question["message"],
                "Missing zone question")
    if part:
        report = last["report"]
        require(report["completed"] and report["released_on_support"] and report["region_b_contains_cylinder"]
                and "台面支撑" in last["message"] and zone + "区" in last["message"] and part in last["message"]
                and turns[-2]["revision"] == last["revision"], "Missing placement evidence")
        source, trace = refs[yaw, zone, part]
        require(set(s.trace) == set(trace) and len(trace) == 10
                and all(np.array_equal(s.trace[key], trace[key]) for key in trace), "Different trajectory")
        last["verified_against"] = source


def run(script, config, python, weights):
    exp = read_json(config)
    settings = read_json(CONFIG)
    files = [Path(__file__), ROOT / CONFIG, ROOT / settings["task"], ROOT / "scripts/run.ps1",
             ROOT / "research/protocols/mug_revision.py"]
    _, previous = verified_result(exp["predecessor"], files)
    original, physics = verified_result(exp["physics_run"], files)
    earlier, zones = verified_result(exp["zones_run"], files)
    model, _ = verified_result(exp["model_run"], files)
    policy = model["execution"]["parameters"]["experiment"]
    require(not previous["skipped"] and len(previous["conditions"]) == 8 and len(exp["tests"]) == 11,
            "Incomplete stage")
    refs = {}
    for zone in settings["zones"]:
        source = zones["previews"][zone + "-handle"]["trace"]
        refs[180, zone, "杯把"] = source, checked_trace(earlier, source, files)
    source = next(x["trace"] for x in physics["conditions"] if x["yaw"] == 0 and x["part"] == "body")
    refs[0, "甲", "杯身"] = source, checked_trace(original, source, files)
    params = dict(task=read_json(ROOT / settings["task"]), experiment=exp, settings=settings, system=SYSTEM,
                  generation=dict(do_sample=False, max_new_tokens=32, dtype="bfloat16"),
                  language={k: policy[k] for k in ("model", "revision", "sha256")})
    summary = dict(conditions={}, skipped=[test[0] for test in exp["tests"]])
    with start_run(script, config, params, files, "Integrated single-mug live local language and contact execution.") as rec:
        passed = False
        try:
            for name, digest in policy["sha256"].items():
                with (weights / name).open("rb") as stream:
                    require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, "Weight mismatch")
            with local_model(python, weights) as (runtime, infer):
                summary["runtime"] = runtime
                for case in exp["tests"]:
                    turns = summary["conditions"][case[0]] = []
                    summary["skipped"].remove(case[0])
                    evaluate(case, infer, refs, turns)
                    print(case[0], [row["status"] for row in turns], flush=True)
            rows = [r for turns in summary["conditions"].values() for r in turns]
            require(len(rows) == 27 and sum("model" in r for r in rows) == 16, "Unexpected model count")
            passed = not summary["skipped"]
        except Exception as error:
            summary["error"] = repr(error)
            print(summary["error"], summary["skipped"])
        rec.add_metric("attempted_sessions", len(summary["conditions"]), "count")
        finish_run(rec, summary, passed, "All session transitions, non-dispatch checks and trajectory comparisons match.")
    if not passed:
        raise SystemExit("Review partial session evidence")
