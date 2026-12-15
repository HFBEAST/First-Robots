"""Bounded live Astra proposals with paired depth. No labels in requests or model retries."""
import json
from pathlib import Path

import numpy as np

from first_robots.mug_astra import LIMIT, OPTIONS, SYSTEM, VERSION, astra_model
from first_robots.mug_session import MugSession
from first_robots.mug_vision import CAMERAS
from research.protocols.mug_revision import checked_trace, require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def run(script, config):
    exp = read_json(config)
    files = [Path(__file__), ROOT / CAMERAS, ROOT / "config/sim_mug.json",
             ROOT / "config/sim_pick_place.json", ROOT / "research/protocols/mug_revision.py"]
    parent, prior = verified_result(exp["predecessor"], files)
    require(not prior["skipped"] and sum(len(case[2]) for case in exp["tests"]) == LIMIT == 6, "Budget")
    refs = {ref: checked_trace(parent, prior["conditions"][ref]["trace"], files)
            for _, _, _, ref in exp["tests"] if ref}
    params = dict(experiment=exp, task=read_json(ROOT / "config/sim_pick_place.json"), system=SYSTEM,
                  options=OPTIONS, version=VERSION, max_requests=LIMIT)
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    remaining = [f"{name}-{i}" for name, _, turns, _ in exp["tests"] for i in range(len(turns))]
    summary = dict(conditions={}, attempts=[], skipped=remaining, confirmations=[])
    journal = out / "progress.jsonl"

    def write(entry):
        with journal.open("a", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")

    with astra_model() as (_, infer), start_run(script, config, params, files, "Live Astra and virtual mug decisions.") as rec:
        passed = False
        out.mkdir(parents=True)
        try:
            def predict(text, context):
                require(len(summary["attempts"]) < LIMIT and key not in summary["attempts"], "Duplicate")
                write(dict(attempt=key, text=text, context=context))
                summary["attempts"].append(key)
                remaining.remove(key)
                raw = infer(text, context)
                write(dict(response=key, raw=raw))
                require(raw["eos"] and raw["usage"] and raw["text"], "Incomplete response")
                return raw

            for name, yaw, turns, ref in exp["tests"]:
                s = MugSession(predict, yaw, contextual=True)
                records = summary["conditions"][name] = []
                for i, (text, status, zone, restriction, proposal) in enumerate(turns):
                    key = f"{name}-{i}"
                    row = s.turn(text)
                    records.append(row)
                    require(row["status"] == status and row["zone"] == zone and row["restriction"] == restriction
                            and row.get("proposal") == proposal and row["yaw"] == yaw and not row["motion_started"]
                            and not s.trace, "Unexpected semantic decision")
                    require((status == "ready") == bool(s.plan), "Authorization mismatch")
                    if s.plan:
                        require(s.plan.revision == i + 1 and s.plan.part == proposal and s.plan.zone == zone,
                                "Plan mismatch")
                    if i:
                        prev = row["context"]["previous"]
                        require(prev["zone"] == records[i-1]["zone"] and prev["restriction"] == restriction
                                and prev["status"] == records[i-1]["status"], "History lost")
                    print(key, row["model"]["text"], row["status"], flush=True)
                if ref:
                    result = s.turn("确认执行")
                    records.append(result)
                    require(result["completed"] and result["observation"] == row["observation"]
                            and result["report"]["released_on_support"] and result["report"]["region_b_contains_cylinder"]
                            and result["part"] == proposal and result["zone"] == zone, "Placement mismatch")
                    require(len(s.trace) == 10 and set(s.trace) == set(refs[ref])
                            and all(np.array_equal(v, refs[ref][k]) for k, v in s.trace.items()), "Trace mismatch")
                    result["verified_trace"] = prior["conditions"][ref]["trace"]
                    summary["confirmations"].append(key)
                    print(name, result["message"], flush=True)
            passed = not remaining and len(summary["attempts"]) == LIMIT and len(summary["confirmations"]) == 3
        except Exception as exc:
            summary["error"] = type(exc).__name__
            print(summary["error"], remaining, flush=True)
        if journal.is_file():
            rec.add_artifact(journal)
        rec.add_metric("requests_attempted", len(summary["attempts"]), "count")
        finish_run(rec, summary, passed, "All decisions correct and three placements reproduced.",
                   note="Cloud model, no seed or repeatability claim. Virtual task only, pending human review.")
    if not passed:
        raise SystemExit("Review partial evidence. Do not retry.")
