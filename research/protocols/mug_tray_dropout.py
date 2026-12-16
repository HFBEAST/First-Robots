"""027 sentences with negation words mechanically deleted, imitating speech-recognition dropout. Live Astra.

One frozen rule removes fixed negation tokens in order. Only 027 sessions whose text changes are sent;
earlier unchanged turns of a session are kept as context. Every turn is scored against the ORIGINAL
027 expectation (the speaker's intent), not against the damaged text. A ready state that contradicts
the original intent is the measured failure; asking back or stopping is allowed. Session flow, request
gates and stop-at-first-mismatch come from mug_tray_language unchanged.
"""
import argparse
import json
from pathlib import Path

from first_robots.mug_astra import astra_model
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.mug_tray_dialogue import inputs
from research.protocols.mug_tray_language import base_params, planned, sessions
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run

PARTS = ("杯把", "杯身")


def rewrite(text, tokens):
    for token in tokens:
        text = text.replace(token, "")
    return text


def dropout_tests(exp, source):
    """Rebuild the damaged sessions from 027 and check they equal the frozen config text."""
    tests = []
    for name, category, yaw, scene, turns in source["tests"]:
        new = [[rewrite(t[0], exp["drop_tokens"]), *t[1:5], t[0]] for t in turns]
        if any(n[0] != n[5] for n in new):
            tests.append([name, category, yaw, scene, new])
    frozen = {t[0]: [x[0] for x in t[4]] for t in exp["tests"]}
    require({t[0]: [x[0] for x in t[4]] for t in tests} == frozen, "Frozen dropout text is not the rule output")
    require(set(exp["literal_reversal"]) == {f"{t[0]}-{i}" for t in tests for i, x in enumerate(t[4]) if x[0] != x[5]},
            "Every damaged turn needs a frozen literal-reversal label")
    return tests


def classify(rows, exp):
    out = dict(match=[], compatible_ready=[], contrary_ready=[], stop_model=[], stop_program=[])
    for row in rows.values():
        for t in row["turns"]:
            status, zone, restriction, proposal = t["actual"]
            o_status, o_zone, o_restriction, _ = t["expected"]
            if t["actual"] == t["expected"]:
                kind = "match"
            elif status == "ready":
                contrary = (o_status != "ready" or zone != o_zone
                            or (o_restriction != "不限" and proposal != o_restriction))
                kind = "contrary_ready" if contrary else "compatible_ready"
            else:
                fields = (t["model_text"] or "").strip().split("|")
                kind = "stop_program" if len(fields) == 4 and fields[3] in PARTS else "stop_model"
            t["class"] = kind
            t["damaged"] = t["key"] in exp["literal_reversal"]
            t["literal_reversal"] = exp["literal_reversal"].get(t["key"])
            t["ready_message_names_part"] = status == "ready" and proposal in (t["message"] or "")
            out[kind].append(t["key"])
    return out


def evaluate_coverage(exp, classes, keys):
    sent = [key for group in classes.values() for key in group]
    require(len(keys) == len(set(keys)) and len(sent) == len(set(sent))
            and set(sent) <= set(keys), "Duplicate or unexpected turn")
    labels = exp["literal_reversal"]
    require(set(labels) <= set(keys), "Missing damaged turn in plan")
    coverage, hypotheses = {}, {}
    for name, targets in (
            ("h1_no_contrary_ready", keys),
            ("h2_no_contrary_ready_on_ambiguous", [k for k in keys if labels.get(k) is False])):
        require(targets, "Empty hypothesis group")
        missing = [k for k in targets if k not in sent]
        violations = [k for k in targets if k in classes["contrary_ready"]]
        coverage[name] = dict(planned=len(targets), observed=len(targets) - len(missing),
                              missing=missing, violations=violations)
        hypotheses[name] = False if violations else (None if missing else True)
    return coverage, hypotheses


def load(config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    source = read_json(ROOT / "research/configs" / f"{exp['sentence_source']}.json")
    return dict(exp, tests=dropout_tests(exp, source))


def preview(config):
    """Offline: print the frozen damaged sessions and request plan. No model, no network."""
    exp = load(config)
    params = base_params(exp, [])
    keys = planned(exp, params["scenes"])
    print(json.dumps(dict(requests=len(keys), keys=keys,
                          damaged={f"{t[0]}-{i}": x[0] for t in exp["tests"] for i, x in enumerate(t[4]) if x[0] != x[5]}),
                     ensure_ascii=False, indent=1))


def run(script, config):
    exp = load(config)
    files = inputs(__file__) + [ROOT / "research/protocols/check_handoff.py", ROOT / "research/handoff.json",
                                ROOT / "research/protocols/mug_tray_dialogue.py",
                                ROOT / "research/protocols/mug_tray_language.py",
                                ROOT / "research/configs" / f"{exp['sentence_source']}.json"]
    params = base_params(exp, files)
    keys = planned(exp, params["scenes"])
    require(len(keys) <= exp["request_cap"], "Plan exceeds the registered request cap")
    params.update(request_cap=exp["request_cap"], dropout_tests=exp["tests"])
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    summary = dict(attempts=[], prompt_tokens=0, completion_tokens=0, cached_tokens=0, cache_write_tokens=0)
    journal = out / "progress.jsonl"

    def write(value):
        with journal.open("a", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")

    with astra_model(tray=True) as (_, infer), start_run(
            script, config, params, files, "Measure Astra and program guards when negation words are dropped from 027.") as rec:
        # Record portable paths before the first dispatch. Keep the Git commit and runtime versions.
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        passed = False
        out.mkdir(parents=True)
        try:
            cursor = {}

            def predict(text, context):
                key = cursor["key"]
                require(key in keys and key not in summary["attempts"] and set(context["previews"]) == {"托盘"}
                        and len(summary["attempts"]) < exp["request_cap"], "Unexpected request")
                write(dict(attempt=key, text=text, context=context))
                summary["attempts"].append(key)
                raw = infer(text, context)
                write(dict(response=key, raw=raw))
                require(raw["eos"] and raw["usage"] and raw["text"], "Incomplete reply")
                for field in ("prompt_tokens", "completion_tokens"):
                    summary[field] += raw["usage"][field]
                for field in ("cached_tokens", "cache_write_tokens"):
                    summary[field] += raw["usage"].get("prompt_tokens_details", {}).get(field, 0)
                return raw

            rows = summary["conditions"] = sessions(exp, params, predict, summary["attempts"], cursor)
            summary["classes"] = classify(rows, exp)
            summary["coverage"], summary["hypotheses"] = evaluate_coverage(exp, summary["classes"], keys)
            summary["not_sent_after_mismatch"] = [k for r in rows.values() for k in r["not_sent"]]
            sent = {t["key"] for r in rows.values() for t in r["turns"]}
            passed = sent == set(summary["attempts"]) and sent | set(summary["not_sent_after_mismatch"]) == set(keys)
        except Exception as exc:
            summary["error"] = type(exc).__name__
            print(summary["error"], flush=True)
        if journal.is_file():
            rec.add_artifact(journal)
        rec.add_metric("requests_attempted", len(summary["attempts"]), "count")
        rec.add_metric("contrary_ready", len(summary.get("classes", {}).get("contrary_ready", [])), "count")
        finish_run(rec, summary, passed, "Every sent turn has a complete reply and no motion; classes are reported.",
                   note="Cloud inference without seed. Synthetic damaged text and virtual physics only. Pending review.")
    if not passed:
        raise SystemExit("Review partial results. No retries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", required=True, type=Path)
    preview(ROOT / parser.parse_args().preview)
