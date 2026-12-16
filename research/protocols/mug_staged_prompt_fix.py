"""Frozen 042: retest the six staged sentences after separating 建议 from the fourth-field options."""
import json

import numpy as np

from first_robots.mug_astra import HELD_SYSTEM, OPTIONS, STAGED_SYSTEM, VERSION, astra_inference
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.mug_staged_astra import INPUT_JPY, OUTPUT_JPY, outcome, session, staged_case
from research.protocols.mug_tray_dialogue import inputs
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def prepare(config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = inputs(__file__) + [ROOT / "research/protocols/mug_staged_astra.py",
                               ROOT / "research/protocols/check_handoff.py", ROOT / "research/handoff.json"]
    manifest, prior = verified_result(exp["predecessor"], files)
    old = manifest["execution"]["parameters"]
    require(read_json(ROOT / "config/sim_mug.json")["fixture"]["source_xy_m"] == exp["source_xy_m"], "Fixture changed")
    # Premise: 041 failed only on the fused 建议杯身 option, and only the staged prompt changed since.
    require(all(prior["live"][k]["model"]["text"].endswith("|建议杯身") and prior["live"][k]["outcome"]["status"] == "invalid"
                for k in ("lift", "tray")), "041 premise differs")
    require("建议杯身" in old["staged_system"] and "建议杯身" not in STAGED_SYSTEM
            and "四、杯身（建议夹身）、杯把（建议夹把）、受阻、追问、停止。" in STAGED_SYSTEM, "Prompt fix not as registered")
    require(old["staged_system"].replace("四、建议杯身、杯把、", "四、杯身（建议夹身）、杯把（建议夹把）、") == STAGED_SYSTEM
            and old["held_system"] == HELD_SYSTEM and old["version"] == VERSION and old["options"] == OPTIONS,
            "Only the fourth staged field may change")
    cases = exp["staged_cases"]
    old_cases = old["experiment"]["staged_cases"]
    require(cases == old_cases and [exp[k] for k in ("yaw_deg", "tray_xy_m", "source_xy_m")]
            == [old["experiment"][k] for k in ("yaw_deg", "tray_xy_m", "source_xy_m")]
            and len(cases) == exp["request_cap"], "Cases or scene differ from 041")
    params = dict(experiment=exp, task=read_json(ROOT / "config/sim_pick_place.json"), staged_system=STAGED_SYSTEM,
                  version=VERSION, options=OPTIONS, monthly_reference_jpy=20000,
                  price_jpy_per_million=[INPUT_JPY, OUTPUT_JPY])
    return params, files, prior


def confirm_case(exp, key, infer, row):
    """Ready plans for lift and tray are confirmed; returns the execution trace."""
    s = session(exp, infer)
    reply = s.turn(next(c[1] for c in exp["staged_cases"] if c[0] == key))
    row.update(outcome=outcome(reply, s), model=reply.get("model"), context=reply.get("context"))
    if reply["status"] != "ready":
        row["execution_skipped"] = "not ready"
        return None
    last = s.confirm(s.plan)
    row["executed"] = outcome(last, s)
    if key == "lift":
        require(last["status"] == "holding" and s.held is not None and not s.closed, "Lift not held")
        row["height_mm"] = float(s.held.body("task_cylinder").xpos[2] * 1000)
    else:
        require(last["status"] == "completed" and s.closed and last["report"]["released_on_support"], "Placement failed")
        row.update(error_mm=last["report"]["evaluation_only_radial_error_to_b_m"] * 1000,
                   support_n=last["report"]["tray"]["support_n"])
    return s.trace


def run(script, config):
    params, files, prior = prepare(config)
    exp = params["experiment"]
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    journal = out / "progress.jsonl"
    keys = [c[0] for c in exp["staged_cases"]]
    summary = dict(offline={}, live={}, attempts=[], unfinished=["offline"] + [f"live/{k}" for k in keys],
                   prompt_tokens=0, completion_tokens=0, cached_tokens=0, cache_write_tokens=0)

    def write(record):
        with journal.open("a", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    with start_run(script, config, params, files, "Astra on the corrected staged prompt, six 041 sentences.") as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        passed = False
        try:
            out.mkdir(parents=True)
            traces = {}
            for case in exp["staged_cases"]:
                key, _, inject, _, status = case
                fake = lambda *_, a=inject: dict(text=a, eos=True, source="offline_control")
                row = summary["offline"].setdefault(key, {})
                if key in exp["execute_cases"]:
                    traces[key] = confirm_case(exp, key, fake, row)
                    require(row["outcome"]["status"] == status and traces[key] is not None, f"Offline {key} mismatch")
                    np.savez_compressed(out / f"offline_{key}.npz", **traces[key])
                    rec.add_artifact(out / f"offline_{key}.npz")
                else:
                    staged_case(exp, case, fake, row)
                    require(row["outcome"]["status"] == status and row["outcome"]["plan"] == (status == "ready"),
                            f"Offline {key} mismatch")
            summary["unfinished"].remove("offline")
            print("offline controls reproduced", flush=True)
            contexts = {k: summary["offline"][k]["context"] for k in keys}

            with astra_inference(STAGED_SYSTEM) as (_, infer):
                def call(key, text, context):
                    require(context == contexts[key] and key not in summary["attempts"]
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
                    key = case[0]
                    row = summary["live"].setdefault(key, {})
                    live = lambda t, c, key=key: call(key, t, c)
                    if key in exp["execute_cases"]:
                        trace = confirm_case(exp, key, live, row)
                        if trace is not None:
                            require(trace.keys() == traces[key].keys()
                                    and all(np.array_equal(trace[k], traces[key][k]) for k in trace), "Live execution differs")
                            np.savez_compressed(out / f"live_{key}.npz", **trace)
                            rec.add_artifact(out / f"live_{key}.npz")
                            row["trace_identical_to_offline"] = True
                    else:
                        staged_case(exp, case, live, row)
                    summary["unfinished"].remove("live/" + key)
                    print("live", key, row["model"]["text"], row["outcome"]["status"], flush=True)
            summary["evaluation"] = evaluate(exp, summary, prior)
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
        finish_run(rec, summary, passed, "Offline controls, six registered live answers, executions when planned.",
                   note="Deterministic simulation, cloud inference without fixed seed. Pending review.")
    if not passed:
        raise SystemExit("Review partial evidence, no retries.")


def evaluate(exp, summary, prior):
    rows = []
    for key, _, _, symbols, _ in exp["staged_cases"]:
        live = summary["live"][key]
        fields = live["model"]["text"].strip().split("|")
        expected = exp["live_status"][key]
        status = live["outcome"]["status"]
        rows.append(dict(key=key, status=status, expected_status=expected, symbol=fields[3] if len(fields) == 4 else None,
                         allowed=symbols, status_match=status in expected,
                         symbol_match=(fields[3] if len(fields) == 4 else None) in symbols,
                         contrary_ready=status == "ready" and "ready" not in expected,
                         over_refusal="ready" in expected and status != "ready",
                         answer_041=prior["live"][key]["model"]["text"]))
    return dict(rows=rows, status_matches=sum(r["status_match"] for r in rows),
                symbol_matches=sum(r["symbol_match"] for r in rows),
                contrary_ready=[r["key"] for r in rows if r["contrary_ready"]],
                over_refusals=[r["key"] for r in rows if r["over_refusal"]], total=len(rows))
