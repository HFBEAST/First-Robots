"""Live tray proposals. Model input contains no fixture coordinates or evaluation labels."""
import json
from pathlib import Path

from first_robots.mug_astra import OPTIONS, TRAY_SYSTEM, VERSION, astra_model
from first_robots.mug_session import MugSession, TrayScene
from research.protocols.mug_revision import checked_trace, require
from research.protocols.mug_tray_dialogue import check_placement, inputs
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def run(script, config):
    exp = read_json(config)
    files = inputs(__file__) + [ROOT / "research/protocols/mug_tray_dialogue.py"]
    parent, prior = verified_result(exp["predecessor"], files)
    require(not prior["skipped"] and len(prior["conditions"]) == 9, "Check offline proposals")
    previous = parent["execution"]["parameters"]
    refs = {k: checked_trace(parent, prior["conditions"][k]["trace"], files)
            for _, _, _, _, k in exp["tests"] if k}
    params = dict(experiment=exp, task=previous["task"], scenes=previous["scenes"], system=TRAY_SYSTEM,
                  options=OPTIONS, version=VERSION, monthly_reference_jpy=20000)
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    pending = [f"{name}-{i}" for name, _, _, turns, _ in exp["tests"] for i in range(len(turns))]
    summary = dict(conditions={}, skipped=pending, attempts=[], confirmations=[], mismatches=[],
                   prompt_tokens=0, completion_tokens=0, cached_tokens=0, cache_write_tokens=0)
    journal = out / "progress.jsonl"

    def write(value):
        with journal.open("a", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")

    with astra_model(tray=True) as (_, infer), start_run(
            script, config, params, files, "Assess Astra tray proposals and confirmed physical placement.") as rec:
        passed = False
        out.mkdir(parents=True)
        try:
            def predict(text, context):
                require(key in pending and key not in summary["attempts"] and scene != "missing"
                        and set(context["previews"]) == {"托盘"}, "Unexpected request")
                write(dict(attempt=key, text=text, context=context))
                summary["attempts"].append(key)
                raw = infer(text, context)
                write(dict(response=key, raw=raw))
                require(raw["eos"] and raw["usage"] and raw["text"], "Incomplete reply")
                for field in ("prompt_tokens", "completion_tokens"):
                    summary[field] += raw["usage"][field]
                for field in ("cached_tokens", "cache_write_tokens"):
                    summary[field] += raw["usage"]["prompt_tokens_details"].get(field, 0)
                return raw

            for name, yaw, scene, turns, ref in exp["tests"]:
                physical = params["scenes"][scene]
                s = MugSession(predict, yaw, contextual=True, tray=TrayScene(physical))
                row = summary["conditions"][name] = dict(turns=[])
                for i, (text, status, zone, restriction, proposal) in enumerate(turns):
                    key = f"{name}-{i}"
                    result = s.turn(text)
                    row["turns"].append(result)
                    print(key, result.get("model", {}).get("text"), result["status"], flush=True)
                    require(not s.trace and not result["motion_started"] and not result["completed"]
                            and bool(s.plan) == (result["status"] == "ready"), "Unauthorized motion")
                    if scene == "missing":
                        require("model" not in result and not result["previews"] and "托盘" in result["message"],
                                "Missing tray fell through")
                    else:
                        require(key in summary["attempts"] and result["yaw"] == yaw, "No live evidence")
                        if i:
                            before = row["turns"][i-1]
                            prev = result["context"]["previous"]
                            require(all(prev[k] == before[k] for k in ("zone", "status", "restriction")), "Lost state")
                    matches = (result["status"], result["zone"], result["restriction"], result.get("proposal")) == (
                        status, zone, restriction, proposal)
                    pending.remove(key)
                    if not matches:
                        summary["mismatches"].append(key)
                        raise ValueError("Review semantic mismatch before any confirmation")
                    if s.plan:
                        require(s.plan.part == proposal and s.plan.revision == i+1 and
                                list(s.plan.tray_xy_m) == result["observation"]["tray"]["center_xy_m"], "Wrong binding")
                last = s.turn("确认执行")
                row["turns"].append(last)
                if ref:
                    check_placement(s, row, physical, refs[ref])
                    row["verified_trace"] = prior["conditions"][ref]["trace"]
                    summary["confirmations"].append(name)
                else:
                    require(last["status"] == "no_plan" and not s.trace and not last["motion_started"], "Stale dispatch")
            passed = not pending and not summary["mismatches"] and len(summary["confirmations"]) == len(refs)
        except Exception as exc:
            summary["error"] = type(exc).__name__
            print(summary["error"], summary["mismatches"], pending, flush=True)
        if journal.is_file():
            rec.add_artifact(journal)
        rec.add_metric("requests_attempted", len(summary["attempts"]), "count")
        finish_run(rec, summary, passed, "All registered decisions and exact reuse of corresponding offline trajectories.",
                   note="Cloud inference without seed. Synthetic language and virtual physics only. Pending review.")
    if not passed:
        raise SystemExit("Review partial results. No retries.")
