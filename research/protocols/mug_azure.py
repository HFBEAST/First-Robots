"""Six synthetic destination messages. No retries, tools, redirects, or motion."""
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
from research.protocols.pick_place_evidence import finish_run, read_json, start_run, verified_result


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


def run(script, config):
    exp = read_json(config)
    files = [Path(__file__), Path(mug_clarify.__file__)]
    parent, baseline = verified_result(exp["predecessor"], files)
    messages = frozen_messages(exp, baseline)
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
    result = dict(local_control_reproduced=baseline["golden_passed"], conditions={}, attempts=[], skipped=exp["order"].copy())
    with (start_run(script, config, params, files, "Compare cloud and local destination clarification.") as rec,
          patch.object(mug_clarify.mug_decision, "dispatch", side_effect=AssertionError("Unexpected dispatch")) as guard):
        passed = False
        try:
            for key in exp["order"]:
                result["attempts"].append(key)
                raw = complete(host, token, exp, messages[key])
                row = result["conditions"][key] = dict(messages=messages[key], raw=raw)
                if raw["http_status"] != 200:
                    result["http_status"] = raw["http_status"]
                    raise RuntimeError("Azure request failed")
                if (not raw["eos"] or not raw["text"] or not raw["usage"]
                        or raw["model"] not in (exp["model"], exp["model"] + "-" + exp["version"])):
                    raise ValueError("Review incomplete response or model version")
                row.update(mug_clarify.score(raw, *baseline["conditions"][key]["expected"]))
                result["skipped"].remove(key)
                print(key, raw["finish"], flush=True)
            passed = not result["skipped"] and not guard.called
        except Exception as error:
            result["error"] = type(error).__name__
        result["dispatch_calls"] = guard.call_count
        rec.add_metric("requests_attempted", len(result["attempts"]), "count")
        finish_run(rec, result, passed, "Complete paired records. Score semantics separately.",
                   note="Cloud inference, no seed or determinism claim. Synthetic prompts only. Pending human review.")
    if not passed:
        raise SystemExit("Inspect the partial cloud result. Do not retry.")
