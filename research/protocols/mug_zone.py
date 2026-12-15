"""Matched destination dialogue controls, with the original assistant turn held fixed."""
from copy import deepcopy
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from experiment_management.run import sha256_bytes
from research.protocols import mug_clarify, mug_decision
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def cases(exp, original):
    if len(exp["cases"]) != 3 or exp["cases"][0][1] != original[-1]["content"]:
        raise ValueError("Changed G4 control or case budget")
    for prompt in ("P0", "P1"):
        for key, text, state, slots in exp["cases"]:
            messages = deepcopy(original)
            messages[-1]["content"] = text
            if prompt == "P1":
                messages[0]["content"] += exp["append"]
            yield f"{prompt}-{key}", messages, state, slots


def run(script, config, llm_python, weights):
    exp = read_json(config)
    files = [Path(__file__), Path(mug_decision.__file__), Path(mug_clarify.__file__),
             Path(__file__).with_name("mug_inference.py"), ROOT / "research/experiments/mug-azure-comparison.plan.md"]
    parent, previous = verified_result(exp["predecessor"], files)
    original, _ = verified_result("EXP-20261215-002-mug-language", files)
    policy = dict(original["execution"]["parameters"]["experiment"], max_tokens=exp["max_tokens"])
    if previous["skipped"] or not previous["golden_passed"] or previous["dispatch_calls"]:
        raise ValueError("Incomplete dialogue baseline")
    for item in parent["inputs"]:
        if item["path"].startswith("research/protocols/") and sha256_bytes((ROOT / item["path"]).read_bytes()) != item["sha256"]:
            raise ValueError("Changed baseline: " + item["path"])
    control = previous["conditions"]["G4"]
    inputs = list(cases(exp, control["messages"]))
    params = dict(experiment=exp, task=parent["execution"]["parameters"]["task"])
    result = dict(golden_passed=False, conditions={}, skipped=[c[0] for c in inputs], batch_seconds=[])
    with start_run(script, config, params, files, "Isolate destination authorization after a color-only answer.") as rec:
        passed = False
        start = monotonic()
        with patch.object(mug_decision, "dispatch", side_effect=AssertionError("Unexpected dispatch")) as guard:
            try:
                for group in (inputs[:1], inputs[1:]):
                    rows = [dict(messages=c[1], expected=None, available=[]) for c in group]
                    before = monotonic()
                    runtime = mug_decision.predict(rows, policy, llm_python, weights, 300 - (before - start))
                    result["batch_seconds"].append(monotonic() - before)
                    result["runtime"] = runtime
                    for (key, messages, state, slots), row in zip(group, rows, strict=True):
                        raw = row["raw"]
                        result["conditions"][key] = dict(messages=messages, raw=raw, **mug_clarify.score(raw, state, slots))
                        result["skipped"].remove(key)
                    if runtime != previous["runtime"] or any(not r["raw"]["eos"] for r in rows):
                        raise ValueError("Runtime drift or truncated answer")
                    if result["conditions"]["P0-color"] != control:
                        raise ValueError("Failed to reproduce G4")
                    result["golden_passed"] = True
                passed = not result["skipped"] and not guard.called
            except Exception as error:
                result["error"] = repr(error)
            result["dispatch_calls"] = guard.call_count
        rec.add_metric("responses_recorded", len(result["conditions"]), "count")
        print(result.get("error", "ok"), "skipped", result["skipped"])
        finish_run(rec, result, passed, "Reproduced G4 and recorded six offline answers. Score semantics separately.")
    if not passed:
        raise SystemExit("Inspect the recorded destination diagnostic")
