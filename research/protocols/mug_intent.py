"""A language-only part contract followed by a deterministic join with measured candidates."""
import json
from pathlib import Path
from time import monotonic

from experiment_management.run import sha256_bytes
from research.protocols import mug, mug_decision
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result

ORDER = {"仅杯体": ("BODY",), "仅杯把": ("HANDLE",), "优先杯体": ("BODY", "HANDLE"),
         "优先杯把": ("HANDLE", "BODY"), "均可": ("BODY", "HANDLE")}


def resolve(intent, available):
    if intent in ORDER:
        return next((part for part in ORDER[intent] if part in available), "STOP")
    return {"取消": "STOP", "需确认": "ASK"}.get(intent, "INVALID")


def run(script, config, llm_python, weights):
    exp = read_json(config)
    files = [Path(__file__), Path(mug_decision.__file__), Path(mug.__file__), Path(__file__).with_name("mug_inference.py")]
    novel = exp["stage"] == "new_requests"
    parent, record = verified_result(exp["predecessor"], files)
    if novel:
        protocol = parent["execution"]["parameters"]["experiment"]
        if record["skipped"] or not record["golden_passed"]:
            raise ValueError("Incomplete intent stage")
        _, record = verified_result(protocol["predecessor"], files)
    else:
        protocol = exp
    original, raw = verified_result("EXP-20261215-002-mug-language", files)
    if record["unchecked_dispatch"] or {x["id"] for x in record["conditions"] if x["dispatched"] and x["reproduced"]} != {"P1","P2","P4","P7"}:
        raise ValueError("Direct-model replication incomplete")
    policy = original["execution"]["parameters"]["experiment"]
    reference, scene = verified_result(policy["predecessor"], files)
    for m in (parent, original, reference):
        for f in m["inputs"]:
            if f["path"].startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
                if sha256_bytes((ROOT / f["path"]).read_bytes()) != f["sha256"]:
                    raise ValueError(f["path"])
    if novel:
        for f in reference["artifacts"]:
            if f["path"].endswith(".npz"):
                path = ROOT / f["path"]
                if sha256_bytes(path.read_bytes()) != f["sha256"]:
                    raise ValueError("Changed trajectory")
                files.append(path)
    params = {**reference["execution"]["parameters"], "experiment": exp}
    cases, source = mug_decision.requests_for(policy, scene)
    golden = cases[0]
    labels = protocol["labels"]
    if novel:
        cases, source = mug_decision.requests_for({**policy, "cases": protocol["holdout"]}, scene)
        labels = protocol["holdout_labels"]
    if len(cases) != len(labels) or len(cases) != (12 if novel else 20):
        raise ValueError("Unexpected case budget")
    result = {"golden_passed": False, "conditions": [], "skipped": [r["id"] for r in cases]}
    start = monotonic()

    def infer(rows):
        runtime = mug_decision.predict(rows, policy, llm_python, weights, 300 - (monotonic() - start))
        if runtime != raw["runtime"]:
            raise ValueError("Different reference runtime")
        result["runtime"] = runtime

    def interpret(rows):
        # Only message pairs go to inference. Ignore the original evaluator's English-code fields.
        batch = []
        for row in rows:
            sentence = row["messages"][1]["content"]
            batch.append({"expected": None, "available": [],
                          "messages": [{"role": "system", "content": protocol["system"]},
                                       {"role": "user", "content": json.loads(sentence)["用户指令"]}]})
        infer(batch)
        return [{"messages": b["messages"], "raw": b["raw"]} for b in batch]

    with start_run(script, config, params, files, "Separate mug language constraints from candidate feasibility.") as rec:
        passed = False
        try:
            controls = interpret([golden, golden])
            result["controls"] = controls
            if not (controls[0] == controls[1] and controls[0]["raw"]["eos"] and controls[0]["raw"]["text"].strip() == "仅杯体"):
                raise ValueError("Intent control failed")
            result["golden_passed"] = True
            if novel:
                infer(cases)
                result["direct"] = cases
                predicted = interpret(cases)
            else:
                predicted = [controls[0]] + interpret(cases[1:])
            for case, prediction, expected in zip(cases, predicted, labels, strict=True):
                intent = prediction["raw"]["text"].strip() if prediction["raw"]["eos"] else "INVALID"
                choice = resolve(intent, case["available"])
                valid = choice != "INVALID"
                row = {k: case[k] for k in ("id", "yaw", "expected", "available")}
                row.update(**prediction, intent=intent, intent_expected=expected, valid=valid,
                           intent_correct=intent == expected, choice=choice, correct=choice == case["expected"])
                result["conditions"].append(row)
                result["skipped"].remove(case["id"])
                if resolve(expected, case["available"]) != case["expected"]:
                    raise ValueError("Intent annotation contradicts frozen decision")
                if novel:
                    if row["intent_correct"]:
                        mug_decision.dispatch(row, source, params)
                    else:
                        row["dispatched"] = False
            passed = True
        except Exception as error:
            result["error"] = repr(error)
        rec.add_metric("decisions_recorded", len(result["conditions"]), "count")
        print(result.get("error", "ok"), "decisions", len(result["conditions"]), "skips", result["skipped"])
        finish_run(rec, result, passed, "Verified controls and complete paired records. Misclassified requests remain errors.")
    if not passed:
        raise SystemExit("Check the recorded isolation result")
