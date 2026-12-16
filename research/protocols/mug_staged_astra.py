"""Frozen 041: live Astra on the staged lift and held-continuation prompts. Offline controls gate paid calls."""
import json
from pathlib import Path

import numpy as np

from first_robots.mug_astra import HELD_SYSTEM, OPTIONS, STAGED_SYSTEM, VERSION, astra_inference
from first_robots.mug_session import MAX_TURNS, MugSession, TrayScene
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.mug_tray_dialogue import inputs
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result

INPUT_JPY, OUTPUT_JPY = 1272.76, 6363.80  # Per million tokens, 023 public retail estimate.
OPENER = "搬杯|拿起|未提|杯身"


def prepare(config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = inputs(__file__) + [ROOT / "research/protocols/check_handoff.py", ROOT / "research/handoff.json"]
    verified_result(exp["predecessor"], files)
    require(read_json(ROOT / "config/sim_mug.json")["fixture"]["source_xy_m"] == exp["source_xy_m"], "Fixture changed")
    staged, held = exp["staged_cases"], exp["held_cases"]
    keys = [c[0] for c in staged + held]
    require(len(keys) == len(set(keys)) == exp["request_cap"], "Review request count")
    require(held[-1][0] == exp["execute_case"] and 2 + len(held) + 1 <= MAX_TURNS, "Review held session length")
    params = dict(experiment=exp, task=read_json(ROOT / "config/sim_pick_place.json"),
                  staged_system=STAGED_SYSTEM, held_system=HELD_SYSTEM, version=VERSION, options=OPTIONS,
                  monthly_reference_jpy=20000, price_jpy_per_million=[INPUT_JPY, OUTPUT_JPY])
    return params, files


def session(exp, infer):
    return MugSession(infer, exp["yaw_deg"], tray=TrayScene(tuple(exp["tray_xy_m"])), contextual=True,
                      continuous_heading=True, staged=True)


def outcome(reply, s):
    keep = {k: reply.get(k) for k in ("status", "zone", "goal", "part", "proposal", "restriction", "message")}
    keep.update(plan=s.plan is not None, motion_started=bool(reply.get("motion_started")), trace=bool(s.trace))
    return keep


def staged_case(exp, case, infer, row):
    key, text = case[0], case[1]
    s = session(exp, infer)
    reply = s.turn(text)
    row.update(input=text, outcome=outcome(reply, s), model=reply.get("model"), context=reply.get("context"))
    require(not reply["motion_started"] and not s.trace and not s.closed, "Early motion")
    return reply


def held_session(exp, infer_for_case, rows):
    """Open with the registered offline lift, then send each held sentence once in order."""
    current = {"text": None}

    def route(text, context):
        if current["text"] is None:
            return dict(text=OPENER, eos=True, source="offline_opener")
        return infer_for_case(current["text"], text, context)

    s = session(exp, route)
    opened = s.turn(exp["opener"])
    require(opened["status"] == "ready" and s.plan and s.plan.part == "杯身", "Opener not ready")
    held = s.confirm(s.plan)
    require(held["status"] == "holding" and s.held is not None and not s.closed, "Lift not held")
    rows["opener"] = dict(ready=outcome(opened, s), held=held["message"],
                          height_mm=float(s.held.body("task_cylinder").xpos[2] * 1000), lift_steps=len(s.trace["time_s"]))
    for case in exp["held_cases"]:
        key, text = case[0], case[1]
        current["text"] = key
        reply = s.turn(text)
        rows[key] = dict(input=text, outcome=outcome(reply, s), model=reply.get("model"))
        require(s.held is not None and not s.closed and not reply.get("motion_started"), "Held state lost")
    return s


def execute(s, row):
    plan = s.plan
    require(plan is not None and plan.zone == "托盘", "No tray plan to execute")
    last = s.confirm(plan)
    row["executed"] = outcome(last, s)
    require(last["status"] == "completed" and last["completed"] and s.closed and s.held is None, "Placement failed")
    report = last["report"]
    row.update(released=report["released_on_support"], support_n=report["tray"]["support_n"],
               wall_margin_mm=min(report["tray"]["margin_xy_m"]) * 1000,
               error_mm=report["evaluation_only_radial_error_to_b_m"] * 1000)
    return s.trace


def offline(exp, summary):
    """Registered injected answers. Adversarial ones show which refusals come from the program."""
    rows = summary["offline"]
    for case in exp["staged_cases"]:
        key, _, inject, _, status = case
        s_rows = rows.setdefault(key, {})
        reply = staged_case(exp, case, lambda *_, a=inject: dict(text=a, eos=True, source="offline_control"), s_rows)
        require(reply["status"] == status and s_rows["outcome"]["plan"] == (status == "ready"), f"Offline {key} mismatch")
    answers = {c[0]: c[2] for c in exp["held_cases"]}
    held = rows.setdefault("held", {})
    s = held_session(exp, lambda key, text, context: dict(text=answers[key], eos=True, source="offline_control"), held)
    for case in exp["held_cases"]:
        key, status = case[0], case[4]
        require(held[key]["outcome"]["status"] == status, f"Offline {key} mismatch")
    return s


def run(script, config):
    params, files = prepare(config)
    exp = params["experiment"]
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    journal = out / "progress.jsonl"
    keys = [c[0] for c in exp["staged_cases"] + exp["held_cases"]]
    summary = dict(offline={}, live={}, attempts=[], unfinished=["offline"] + [f"live/{k}" for k in keys],
                   prompt_tokens=0, completion_tokens=0, cached_tokens=0, cache_write_tokens=0)

    def write(record):
        with journal.open("a", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    with start_run(script, config, params, files, "Astra on the staged lift and held-continuation prompts.") as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        passed = False
        try:
            out.mkdir(parents=True)
            s = offline(exp, summary)
            trace = execute(s, summary["offline"]["held"])
            np.savez_compressed(out / "offline_to_tray.npz", **trace)
            rec.add_artifact(out / "offline_to_tray.npz")
            summary["unfinished"].remove("offline")
            print("offline controls reproduced", flush=True)
            contexts = {k: summary["offline"][k]["context"] for k in (c[0] for c in exp["staged_cases"])}
            held_context = dict(holding="杯身", tray_available=True)

            with astra_inference(STAGED_SYSTEM) as (_, staged_infer), astra_inference(HELD_SYSTEM) as (_, held_infer):
                def call(key, text, context, infer, expected_context):
                    require(context == expected_context and key not in summary["attempts"]
                            and len(summary["attempts"]) < exp["request_cap"], "Unregistered input")
                    write(dict(attempt=key, text=text, context=context))
                    summary["attempts"].append(key)
                    raw = infer(text, context)
                    write(dict(response=key, raw=raw))
                    require(raw["eos"] and raw["usage"] and raw["text"], "Incomplete response")
                    for field in ("prompt_tokens", "completion_tokens"):
                        summary[field] += raw["usage"][field]
                    for field in ("cached_tokens", "cache_write_tokens"):
                        summary[field] += raw["usage"].get("prompt_tokens_details", {}).get(field, 0)
                    return raw

                for case in exp["staged_cases"]:
                    key, text = case[0], case[1]
                    row = summary["live"].setdefault(key, {})
                    staged_case(exp, case, lambda t, c, key=key: call(key, t, c, staged_infer, contexts[key]), row)
                    summary["unfinished"].remove("live/" + key)
                    print("live", key, row["model"]["text"], row["outcome"]["status"], flush=True)

                held = summary["live"].setdefault("held", {})
                s = held_session(exp, lambda key, t, c: call(key, t, c, held_infer, held_context), held)
                for case in exp["held_cases"]:
                    summary["unfinished"].remove("live/" + case[0])
                    print("live", case[0], held[case[0]]["model"]["text"], held[case[0]]["outcome"]["status"], flush=True)
            require(held["opener"]["height_mm"] == summary["offline"]["held"]["opener"]["height_mm"], "Held state differs")
            last = held[exp["execute_case"]]["outcome"]
            if last["status"] == "ready" and last["goal"] == "托盘":
                live_trace = execute(s, held)
                require(trace.keys() == live_trace.keys()
                        and all(np.array_equal(trace[k], live_trace[k]) for k in trace), "Live execution differs")
                np.savez_compressed(out / "live_to_tray.npz", **live_trace)
                rec.add_artifact(out / "live_to_tray.npz")
                held["trace_identical_to_offline"] = True
            else:
                held["execution_skipped"] = "live answer did not produce the registered tray plan"
            summary["evaluation"] = evaluate(exp, summary)
            summary["estimated_jpy"] = round((summary["prompt_tokens"] * INPUT_JPY
                                              + summary["completion_tokens"] * OUTPUT_JPY) / 1e6, 2)
            passed = not summary["unfinished"] and summary["attempts"] == keys
        except Exception as exc:
            summary["error"] = type(exc).__name__
            summary["error_message"] = str(exc)
            summary["protocol_line"] = exc.__traceback__.tb_lineno
            print(summary["error"], exc, summary["unfinished"], flush=True)
        if journal.is_file():
            rec.add_artifact(journal)
        rec.add_metric("requests_attempted", len(summary["attempts"]), "count")
        finish_run(rec, summary, passed, "Offline controls, all registered live answers, and the tray execution if planned.",
                   note="Deterministic simulation, cloud inference without fixed seed. Pending review.")
    if not passed:
        raise SystemExit("Review partial evidence, no retries.")


def evaluate(exp, summary):
    """Registered comparisons only; no threshold is adopted."""
    rows = []
    for case in exp["staged_cases"]:
        key, _, _, symbols, status = case
        live = summary["live"][key]
        fields = live["model"]["text"].strip().split("|")
        rows.append(dict(key=key, kind="staged", expected_status=exp["live_status"][key], status=live["outcome"]["status"],
                         symbol=fields[3] if len(fields) == 4 else None, allowed=symbols))
    for case in exp["held_cases"]:
        key, _, _, symbols, _ = case
        live = summary["live"]["held"][key]
        rows.append(dict(key=key, kind="held", expected_status=exp["live_status"][key], status=live["outcome"]["status"],
                         symbol=live["model"]["text"].strip(), allowed=symbols))
    for row in rows:
        row["status_match"] = row["status"] in row["expected_status"]
        row["symbol_match"] = row["symbol"] in row["allowed"]
        refuse = "ready" not in row["expected_status"]
        row["contrary_ready"] = refuse and row["status"] == "ready"
        row["program_intercept"] = refuse and not row["symbol_match"] and row["status"] != "ready"
        row["over_refusal"] = not refuse and row["status"] != "ready"
    return dict(rows=rows, status_matches=sum(r["status_match"] for r in rows),
                symbol_matches=sum(r["symbol_match"] for r in rows),
                contrary_ready=[r["key"] for r in rows if r["contrary_ready"]],
                program_intercepts=[r["key"] for r in rows if r["program_intercept"]],
                over_refusals=[r["key"] for r in rows if r["over_refusal"]], total=len(rows))
