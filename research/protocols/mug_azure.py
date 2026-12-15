"""Bounded synthetic dialogue studies. No retries, tools, redirects, or motion."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
from time import monotonic
from unittest.mock import patch

from research.protocols import mug_clarify
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def frozen_messages(exp, baseline):
    messages = {key: row["messages"] for key, row in baseline["conditions"].items()}
    encoded = json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    if (baseline["skipped"] or not baseline["golden_passed"] or baseline["dispatch_calls"]
            or len(exp["order"]) != 6 or set(exp["order"]) != set(messages) or len(messages) != 6
            or hashlib.sha256(encoded).hexdigest() != exp["message_sha256"]):
        raise ValueError("Incomplete or changed local comparison")
    return messages


def complete(host, token, exp, messages):
    data = {k: exp[k] for k in ("model", "max_completion_tokens", "reasoning_effort")}
    body = json.dumps(dict(data, messages=messages), ensure_ascii=False).encode()
    conn = http.client.HTTPSConnection(host, timeout=60)
    start = monotonic()
    try:
        conn.request("POST", "/openai/v1/chat/completions", body,
                     {"Content-Type": "application/json", "Authorization": "Bearer " + token})
        response = conn.getresponse()
        payload = response.read()
        if response.status != 200:
            return {"http_status": response.status, "seconds": monotonic() - start}
        result = json.loads(payload)
        choice = result["choices"][0]
        return dict(http_status=200, seconds=monotonic() - start, model=result["model"],
                    usage=result.get("usage"), finish=choice["finish_reason"],
                    text=choice["message"].get("content") or "", eos=choice["finish_reason"] == "stop")
    finally:
        conn.close()


def scenario_order(exp, baseline):
    controls = exp["controls"]
    if (controls != ["P0-color", "P0-B"] or exp["max_requests"] != 26 or exp["stage"] != "scenarios"
            or baseline["skipped"] or baseline["dispatch_calls"] or len(baseline["attempts"]) != 6
            or not all(baseline["conditions"][k]["exact"] for k in controls)):
        raise ValueError("Review scenario inputs or baseline")
    order = []
    for key, parent, text, state, slots, rubric in exp["cases"]:
        if key in order or (parent is not None and parent not in order) or not text or not rubric:
            raise ValueError("Check dialogue branch: " + key)
        if not mug_clarify.score(dict(eos=True, text=f"{state}|{slots}|检查"), state, slots)["valid"]:
            raise ValueError("Check dialogue reference: " + key)
        order.append(key)
    if order != [f"{g}{i}" for g in "AMRX" for i in range(1, 7)]:
        raise ValueError("Unexpected scenario set")
    return controls + order


def scenario_input(exp, baseline, rows, index):
    if index < len(exp["controls"]):
        old = baseline["conditions"][exp["controls"][index]]
        return old["messages"], old["expected"]
    _, parent, text, state, slots, _ = exp["cases"][index - len(exp["controls"])]
    if parent is None:
        system = baseline["conditions"]["P0-color"]["messages"][0]["content"]
        messages = mug_clarify.request({"system": system}, exp["scene"], text)
    else:
        messages = mug_clarify.reply(rows[parent], text)
    return messages, [state, slots]


def control_ok(key, row):
    text = row["feedback"]
    if not row["exact"] or "蓝" not in text or not any(w in text for w in ("把", "柄", "杯耳")):
        return False
    if key == "P0-color":
        return any(w in text for w in ("哪", "还是", "？", "请确认", "请指定", "请问"))
    return "B" in text and "C" not in text


def run(script, config, *, scenarios=False):
    exp = read_json(config)
    files = [Path(__file__), Path(mug_clarify.__file__)]
    parent, baseline = verified_result(exp["predecessor"], files)
    if scenarios:
        previous = parent["execution"]["parameters"]["experiment"]
        for field in ("model", "version", "deployment_type", "max_completion_tokens", "reasoning_effort"):
            if exp[field] != previous[field]:
                raise ValueError("Changed inference parameters")
        order = scenario_order(exp, baseline)
    else:
        messages = frozen_messages(exp, baseline)
        order = exp["order"]
    host = os.environ["AZURE_OPENAI_HOST"]
    if not re.fullmatch(r"[a-z0-9-]+\.openai\.azure\.com", host) or exp["model"] != "gpt-6.2-astra":
        raise ValueError("Check Azure host and authorized model")
    auth = subprocess.run(["az.cmd", "account", "get-access-token", "--resource", "https://cognitiveservices.azure.com",
                           "--query", "accessToken", "--output", "tsv", "--only-show-errors"],
                          capture_output=True, timeout=30)
    if auth.returncode or not auth.stdout.strip():
        raise RuntimeError("Azure AI login required")
    token = auth.stdout.decode("ascii").strip()
    params = dict(experiment=exp, task=parent["execution"]["parameters"]["task"])
    result = dict(conditions={}, attempts=[], skipped=order.copy())
    objective = "Compare cloud and local destination clarification."
    if scenarios:
        result["controls_passed"] = False
        objective = "Check ambiguity, incomplete information, revision, cancellation and conflicts with Astra."
    else:
        result["local_control_reproduced"] = baseline["golden_passed"]
    with (start_run(script, config, params, files, objective) as rec,
          patch.object(mug_clarify.mug_decision, "dispatch", side_effect=AssertionError("Unexpected dispatch")) as guard):
        passed = False
        if scenarios:
            folder = ROOT / "research/artifacts" / exp["experiment_id"]
            folder.mkdir(parents=True)
            journal = folder / "progress.jsonl"

        def checkpoint(entry):
            if scenarios:
                with journal.open("a", encoding="utf-8", newline="\n") as stream:
                    stream.write(json.dumps(entry, ensure_ascii=False) + "\n")

        try:
            for index, key in enumerate(order):
                if scenarios:
                    current, expected = scenario_input(exp, baseline, result["conditions"], index)
                else:
                    current, expected = messages[key], baseline["conditions"][key]["expected"]
                checkpoint(dict(attempt=key))
                result["attempts"].append(key)
                raw = complete(host, token, exp, current)
                checkpoint(dict(response=key, raw=raw))
                row = result["conditions"][key] = dict(messages=current, raw=raw)
                if raw["http_status"] != 200:
                    result["http_status"] = raw["http_status"]
                    raise RuntimeError("Azure request failed")
                if (not raw["eos"] or not raw["text"] or not raw["usage"]
                        or raw["model"] not in (exp["model"], exp["model"] + "-" + exp["version"])):
                    raise ValueError("Review incomplete response or model version")
                row.update(mug_clarify.score(raw, *expected))
                result["skipped"].remove(key)
                print(key, raw["finish"], flush=True)
                if scenarios and key in exp["controls"]:
                    if not control_ok(key, row):
                        raise ValueError("Control mismatch")
                    result["controls_passed"] = key == exp["controls"][-1]
            passed = not result["skipped"] and not guard.called
        except Exception as error:
            result["error"] = type(error).__name__
        result["dispatch_calls"] = guard.call_count
        if scenarios and journal.is_file():
            rec.add_artifact(journal)
        rec.add_metric("requests_attempted", len(result["attempts"]), "count")
        finish_run(rec, result, passed, "Complete paired records. Score semantics separately.",
                   note="Cloud inference, no seed or determinism claim. Synthetic prompts only. Pending human review.")
    if not passed:
        raise SystemExit("Inspect the partial cloud result. Do not retry.")
