"""Frozen 043: offline check of the staged compound-request guard. Replays archived Astra answers; no model calls."""
import json
import re

import numpy as np

import first_robots.mug_session as mug_session
from first_robots.mug_astra import STAGED_SYSTEM
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import checked_trace, require
from research.protocols.mug_staged_astra import held_session, outcome, session
from research.protocols.mug_tray_dialogue import inputs
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result

ART = "research/artifacts/{}/{}.npz"


def prepare(config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = inputs(__file__) + [ROOT / "research/protocols/mug_staged_astra.py",
                               ROOT / "research/protocols/check_handoff.py", ROOT / "research/handoff.json"]
    m41, r41 = verified_result(exp["staged_run"], files)
    m42, r42 = verified_result(exp["predecessor"], files)
    require(read_json(ROOT / "config/sim_mug.json")["fixture"]["source_xy_m"] == exp["source_xy_m"], "Fixture changed")
    require(m42["execution"]["parameters"]["staged_system"] == STAGED_SYSTEM, "Staged prompt changed since 042")
    require([c[:2] for c in exp["staged_cases"]] == [c[:2] for c in m41["execution"]["parameters"]["experiment"]["staged_cases"]]
            and exp["held_cases"] == m41["execution"]["parameters"]["experiment"]["held_cases"], "Cases differ from 041")
    traces = {"lift": checked_trace(m42, ART.format(exp["predecessor"], "live_lift"), files),
              "tray": checked_trace(m42, ART.format(exp["predecessor"], "live_tray"), files),
              "to_tray": checked_trace(m41, ART.format(exp["staged_run"], "live_to_tray"), files)}
    params = dict(experiment=exp, task=read_json(ROOT / "config/sim_pick_place.json"), step_pattern=mug_session.STEP.pattern)
    return params, files, r41, r42, traces


def replay_staged(exp, rows_prior, key, text):
    """Feed the archived live answer back; the observation context must be identical."""
    prior = rows_prior[key]

    def infer(t, context):
        require(t == text and json.loads(json.dumps(context)) == prior["context"], f"Replay input differs: {key}")
        return prior["model"]

    s = session(exp, infer)
    return s, s.turn(text)


def run(script, config):
    params, files, r41, r42, traces = prepare(config)
    exp = params["experiment"]
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    summary = dict(guard={}, replay_041={}, replay_042={}, held_041={}, unfinished=["guard", "replay_041", "replay_042", "held_041"])

    with start_run(script, config, params, files, "Offline check of the staged compound-request guard.") as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        passed = False
        try:
            out.mkdir(parents=True)
            # A. Compound sentences with a truncating answer: ready without the guard, refused with it.
            for key, text, answer in exp["compound_cases"]:
                row = summary["guard"][key] = dict(input=text, injected=answer)
                for guarded in (False, True):
                    s = session(exp, lambda *_, a=answer: dict(text=a, eos=True, source="offline_control"))
                    pattern = mug_session.STEP
                    if not guarded:
                        mug_session.STEP = re.compile(r"(?!)")
                    try:
                        reply = s.turn(text)
                    finally:
                        mug_session.STEP = pattern
                    row["guarded" if guarded else "unguarded"] = outcome(reply, s)
                    require(not reply["motion_started"] and not s.trace, "Early motion")
                require(row["unguarded"]["status"] == "ready" and row["unguarded"]["plan"], f"{key}: gap not reproduced")
                require(row["guarded"]["status"] == "clarify" and not row["guarded"]["plan"]
                        and "一次只做一步" in row["guarded"]["message"], f"{key}: guard did not refuse")
            summary["unfinished"].remove("guard")
            print("guard", {k: (v["unguarded"]["status"], v["guarded"]["status"]) for k, v in summary["guard"].items()}, flush=True)

            # B. Archived staged answers (041 and 042) give the same status and plan; same message unless a second step was asked.
            for run_key, prior in (("replay_041", r41), ("replay_042", r42)):
                for case in exp["staged_cases"]:
                    key, text = case[0], case[1]
                    s, reply = replay_staged(exp, prior["live"], key, text)
                    was = prior["live"][key]["outcome"]
                    now = summary[run_key][key] = outcome(reply, s)
                    same = (now["status"], now["plan"]) == (was["status"], was["plan"])
                    if not mug_session.STEP.search(text):
                        same = same and now["message"] == was["message"]
                    now["same_as_archive"] = same
                    require(same, f"{run_key} {key} changed")
                    if run_key == "replay_042" and key in ("lift", "tray"):
                        last = s.confirm(s.plan)
                        require(last["status"] == ("holding" if key == "lift" else "completed"), f"{key} execution")
                        trace = s.trace
                        require(trace.keys() == traces[key].keys()
                                and all(np.array_equal(trace[k], traces[key][k]) for k in trace), f"{key} trace changed")
                        now["trace_identical_to_042"] = True
                summary["unfinished"].remove(run_key)
                print(run_key, [summary[run_key][c[0]]["status"] for c in exp["staged_cases"]], flush=True)

            # C. Archived held answers from 041 replay to the same statuses and the same tray trajectory.
            held_prior = r41["live"]["held"]
            answers = {k: v["model"] for k, v in held_prior.items() if k != "opener" and isinstance(v, dict) and "model" in v}
            rows = summary["held_041"]

            def held_infer(key, text, context):
                require(context == dict(holding="杯身", tray_available=True) and text == held_prior[key]["input"],
                        f"Held replay differs: {key}")
                return answers[key]

            s = held_session(dict(r41_exp(exp)), held_infer, rows)
            for key in answers:
                require((rows[key]["outcome"]["status"], rows[key]["outcome"]["message"])
                        == (held_prior[key]["outcome"]["status"], held_prior[key]["outcome"]["message"]), f"held {key} changed")
            last = s.confirm(s.plan)
            require(last["status"] == "completed" and s.trace.keys() == traces["to_tray"].keys()
                    and all(np.array_equal(s.trace[k], traces["to_tray"][k]) for k in s.trace), "Held tray trace changed")
            rows["trace_identical_to_041"] = True
            summary["unfinished"].remove("held_041")
            print("held_041", [rows[k]["outcome"]["status"] for k in answers], flush=True)
            passed = not summary["unfinished"]
        except Exception as exc:
            summary["error"] = type(exc).__name__
            summary["error_message"] = str(exc)
            summary["protocol_line"] = exc.__traceback__.tb_lineno
            print(summary["error"], exc, summary["unfinished"], flush=True)
        result = out / "summary.json"
        result.write_text(json.dumps(dict(guard=summary["guard"]), ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        rec.add_artifact(result)
        rec.add_metric("compound_refused", sum(v.get("guarded", {}).get("status") == "clarify"
                                               for v in summary["guard"].values()), "count")
        finish_run(rec, summary, passed, "Gap reproduced and refused; archived 041/042 answers unchanged; traces identical.",
                   note="Deterministic offline replay, no model calls. Pending review.")
    if not passed:
        raise SystemExit("Review partial evidence.")


def r41_exp(exp):
    """041 held-session settings, as registered in 043's config."""
    return dict(exp, opener=exp["held_opener"], held_cases=exp["held_cases"], execute_case="to_tray")
