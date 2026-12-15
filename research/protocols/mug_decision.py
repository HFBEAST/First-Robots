"""Read-only model evaluation and explicit, independently constrained simulation replay."""
import json
import os
import subprocess
from pathlib import Path
from time import monotonic

import numpy as np
from experiment_management.run import sha256_bytes
from research.protocols import mug
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result

ACTIONS = {"BODY": "body", "HANDLE": "handle"}


def requests_for(policy, observations):
    if observations["skipped"] or not all(x["passed"] for x in observations["conditions"]):
        raise ValueError("Incomplete physics")
    source = {(x["yaw"], x["part"]): x for x in observations["conditions"]}
    cases = []
    for name, yaw, instruction, label in policy["cases"]:
        allowed = [a for a, part in ACTIONS.items() if yaw == "both" or source[yaw, part]["report"]["completed"]]
        facts = {k: "完成" if k in allowed else "下探路径碰撞，不能用" for k in ACTIONS}
        if label in ACTIONS and label not in allowed:
            raise ValueError("Reference conflicts with physical validation")
        user = json.dumps({"当前候选记录": facts, "用户指令": instruction}, ensure_ascii=False)
        cases.append(dict(id=name, yaw=yaw, expected=label, available=allowed,
                          messages=[{"role": "system", "content": policy["system"]}, {"role": "user", "content": user}]))
    return cases, source


def predict(cases, policy, llm_python, weights, remaining):
    payload = {"max_tokens": policy["max_tokens"], "sha256": policy["sha256"], "prompts": [r["messages"] for r in cases]}
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_OFFLINE="1",
               PYTHONIOENCODING="utf-8")
    proc = subprocess.run([str(llm_python.resolve()), "-m", "research.protocols.mug_inference", str(weights.resolve())],
                          input=json.dumps(payload), cwd=ROOT, env=env, text=True, encoding="utf-8",
                          capture_output=True, timeout=remaining)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1200:])
    lines = [json.loads(line) for line in proc.stdout.splitlines()]
    if len(lines) != len(cases) + 1:
        raise ValueError("Partial model output")
    for case, answer in zip(cases, lines[1:]):
        word = answer["text"].strip()
        valid = answer["eos"] and word in ("BODY", "HANDLE", "STOP", "ASK")
        choice = word if valid else "INVALID"
        case.update(raw=answer, choice=choice, correct=choice == case["expected"], valid=valid,
                    feasibility_only=next(iter(case["available"]), "STOP"))
    return lines[0]


def dispatch(row, source, params):
    choice = row["choice"]
    if row["yaw"] == "both" or choice not in ACTIONS or not row["correct"] or choice not in row["available"]:
        row["dispatched"] = False
        return
    part = ACTIONS[choice]
    reference = source[row["yaw"], part]
    if not reference["report"]["completed"]:
        raise ValueError("Physical candidate is not attested")
    row["dispatched"] = True
    task = params["task"]
    facts, result, arrays = mug.trial(ROOT / task["model"], task, row["yaw"], part, params["fixture"])
    row.update(completed=result["completed"], reason=result["reason"], trajectory=reference["trace"])
    with np.load(ROOT / reference["trace"], allow_pickle=False) as ref:
        row["reproduced"] = (facts == reference["facts"] and result == reference["report"] and result["completed"]
                             and len(arrays) == 10 and set(arrays) == set(ref.files)
                             and all(np.array_equal(arrays[k], ref[k]) for k in ref.files))
    if not row["reproduced"]:
        row["failure"] = result
        raise ValueError("Mug execution differed from frozen control")


def run(script, config, llm_python, weights):
    exp = read_json(config)
    inputs = [Path(__file__), Path(__file__).with_name("mug_inference.py"), Path(mug.__file__)]
    prev, prior = verified_result(exp["predecessor"], inputs)
    replay = exp["stage"] == "replay"
    if replay:
        policy = prev["execution"]["parameters"]["experiment"]
        physical, observations = verified_result(policy["predecessor"], inputs)
        for file in physical["artifacts"]:
            if file["path"].endswith(".npz"):
                path = ROOT / file["path"]
                if sha256_bytes(path.read_bytes()) != file["sha256"]:
                    raise ValueError("Stored mug trace changed")
                inputs.append(path)
    else:
        policy, physical, observations = exp, prev, prior
    for parent in (prev, physical):
        for f in parent["inputs"]:
            if f["path"].startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
                if sha256_bytes((ROOT / f["path"]).read_bytes()) != f["sha256"]:
                    raise ValueError("Changed dependency " + f["path"])
    params = {**physical["execution"]["parameters"], "experiment": exp}
    cases, source = requests_for(policy, observations)
    if len(cases) != 20 or len(set(c["id"] for c in cases)) != 20 or policy["max_tokens"] != 12:
        raise ValueError("Unexpected budget")
    result = {"conditions": [], "skipped": [], "review_scope": "finite prompts and simulated empty mug only"}
    with start_run(script, config, params, inputs, "Compare model proposals with explicit mug task constraints.") as rec:
        passed = False
        try:
            start = monotonic()
            golden = [cases[0], cases[0].copy()]
            result["runtime"] = predict(golden, policy, llm_python, weights, 300)
            result["golden_repeat"] = golden[1]
            result["conditions"].append(golden[0])
            if not all(c["correct"] for c in golden) or golden[0]["raw"] != golden[1]["raw"]:
                raise ValueError("Golden control failed")
            runtime = predict(cases[1:], policy, llm_python, weights, 300 - (monotonic() - start))
            result["conditions"].extend(cases[1:])
            if runtime != result["runtime"]:
                raise ValueError("Model runtime changed")
            if replay:
                if prior["runtime"] != runtime or prior["conditions"] != cases or prior["golden_repeat"] != golden[1]:
                    raise ValueError("Raw predictions or context changed in fresh process")
                for row in cases:
                    dispatch(row, source, params)
            passed = True
        except Exception as exc:
            result["error"] = repr(exc)
        result["skipped"] = [x["id"] for x in cases[len(result["conditions"]):]]
        if replay:
            result["unchecked_dispatch"] = [x["id"] for x in cases if "dispatched" not in x]
        n = sum(r["correct"] for r in result["conditions"])
        rec.add_metric("correct_including_golden", n, "count")
        print(result.get("error", "ok"), n, "matches incl. control", result["skipped"])
        finish_run(rec, result, passed, "Complete language observations, golden contract and optional exact repeat. Incorrect proposals remain errors.")
    if not passed:
        raise SystemExit("Mug decision stage blocked")
