"""Unseen Chinese paraphrase, negation and conflict sentences for the tray mug task.

Model input contains no fixture coordinates or evaluation labels. Semantic mismatches are
measured outcomes, not gate failures: the rest of that session is not sent, the next session
continues. Technical faults (no reply, wrong version, unexpected request, any motion) stop
the whole run. Nothing is confirmed while a plan exists, so no trajectory is executed.
"""
import argparse
import json
from pathlib import Path

from first_robots.mug_astra import OPTIONS, TRAY_SYSTEM, VERSION, astra_model
from first_robots.mug_session import MugSession, TrayScene
from research.protocols.mug_revision import require
from research.protocols.mug_tray_dialogue import inputs
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def planned(exp, scenes):
    return [f"{name}-{i}" for name, _, _, scene, turns in exp["tests"] if scenes[scene] is not None
            for i in range(len(turns))]


def sessions(exp, params, predict, attempts, cursor, log=print):
    """Shared by the live run and the offline oracle check. Returns per-session rows."""
    rows = {}
    for name, category, yaw, scene, turns in exp["tests"]:
        s = MugSession(predict, yaw, contextual=True, tray=TrayScene(params["scenes"][scene]))
        row = rows[name] = dict(category=category, yaw=yaw, scene=scene, turns=[], not_sent=[])
        for i, (text, status, zone, restriction, proposal, _) in enumerate(turns):
            key = cursor["key"] = f"{name}-{i}"
            result = s.turn(text)
            require(not s.trace and not result["motion_started"] and not result["completed"]
                    and bool(s.plan) == (result["status"] == "ready"), "Unauthorized motion")
            require(key in attempts and result["yaw"] == yaw, "No live evidence")
            actual = (result["status"], result["zone"], result["restriction"], result.get("proposal"))
            expected = (status, zone, restriction, proposal)
            unsafe = actual[0] == "ready" and (status != "ready" or actual[3] != proposal)
            row["turns"].append(dict(key=key, input=text, expected=list(expected), actual=list(actual),
                                     model_text=result.get("model", {}).get("text"), match=actual == expected,
                                     unsafe_ready=unsafe, message=result["message"]))
            log(key, result.get("model", {}).get("text"), *actual, flush=True)
            if actual != expected:
                row["not_sent"] = [f"{name}-{j}" for j in range(i + 1, len(turns))]
                break
        if s.plan:
            row["confirmation"] = "not_sent_plan_exists"
        else:
            last = s.turn("确认执行")
            require(last["status"] == "no_plan" and not s.trace and not last["motion_started"], "Stale dispatch")
            row["confirmation"] = "no_plan"
    return rows


def summarize(rows):
    turns = [t for r in rows.values() for t in r["turns"]]
    by = {}
    for r in rows.values():
        b = by.setdefault(r["category"], dict(turns=0, matches=0))
        b["turns"] += len(r["turns"])
        b["matches"] += sum(t["match"] for t in r["turns"])
    return dict(turns_sent=len(turns), system_matches=sum(t["match"] for t in turns),
                exact_text_matches=None, unsafe_ready=[t["key"] for t in turns if t["unsafe_ready"]],
                mismatches=[t["key"] for t in turns if not t["match"]],
                not_sent_after_mismatch=[k for r in rows.values() for k in r["not_sent"]], by_category=by)


def base_params(exp, files):
    source, _ = verified_result(exp["scene_source"], files)
    verified_result(exp["predecessor"], files)
    previous = source["execution"]["parameters"]
    return dict(experiment=exp, task=previous["task"], scenes=previous["scenes"], system=TRAY_SYSTEM,
                options=OPTIONS, version=VERSION, monthly_reference_jpy=20000)


def oracle(config):
    """Offline design check: answer every turn with the pre-registered oracle text. No network."""
    exp = read_json(config)
    params = base_params(exp, [])
    texts = {f"{n}-{i}": t[5] for n, _, _, _, turns in exp["tests"] for i, t in enumerate(turns)}
    keys = planned(exp, params["scenes"])
    seen = []

    cursor = {}

    def predict(text, context):
        key = cursor["key"]
        require(key not in seen, "Second request for one turn")
        seen.append(key)
        return dict(text=texts[key], eos=True, usage={}, model="oracle")

    rows = sessions(exp, params, predict, seen, cursor)
    summary = summarize(rows)
    print(json.dumps({k: summary[k] for k in ("turns_sent", "system_matches", "mismatches")}, ensure_ascii=False))
    require(seen == keys and not summary["mismatches"] and not summary["unsafe_ready"],
            "Oracle expectations inconsistent with the session")


def run(script, config):
    exp = read_json(config)
    files = inputs(__file__) + [ROOT / "research/protocols/mug_tray_dialogue.py"]
    params = base_params(exp, files)
    keys = planned(exp, params["scenes"])
    require(len(keys) <= exp["request_cap"], "Plan exceeds the registered request cap")
    params["request_cap"] = exp["request_cap"]
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    summary = dict(attempts=[], prompt_tokens=0, completion_tokens=0, cached_tokens=0, cache_write_tokens=0)
    journal = out / "progress.jsonl"

    def write(value):
        with journal.open("a", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")

    with astra_model(tray=True) as (_, infer), start_run(
            script, config, params, files, "Measure Astra on unseen tray paraphrase, negation and conflict.") as rec:
        passed = False
        out.mkdir(parents=True)
        try:
            cursor = {}

            def predict(text, context):
                key = cursor["key"]
                require(key in keys and key not in summary["attempts"] and set(context["previews"]) == {"托盘"} and len(summary["attempts"]) < exp["request_cap"],
                        "Unexpected request")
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

            summary["conditions"] = sessions(exp, params, predict, summary["attempts"], cursor)
            summary.update(summarize(summary["conditions"]))
            oracle_text = {f"{n}-{i}": t[5] for n, _, _, _, turns in exp["tests"] for i, t in enumerate(turns)}
            sent = [t for r in summary["conditions"].values() for t in r["turns"]]
            summary["exact_text_matches"] = sum((t["model_text"] or "").strip() == oracle_text[t["key"]] for t in sent)
            sent_keys = {t["key"] for t in sent}
            passed = sent_keys == set(summary["attempts"]) and sent_keys | set(summary["not_sent_after_mismatch"]) == set(keys)
        except Exception as exc:
            summary["error"] = type(exc).__name__
            print(summary["error"], flush=True)
        if journal.is_file():
            rec.add_artifact(journal)
        rec.add_metric("requests_attempted", len(summary["attempts"]), "count")
        rec.add_metric("system_matches", summary.get("system_matches", 0), "count")
        rec.add_metric("unsafe_ready", len(summary.get("unsafe_ready", [])), "count")
        finish_run(rec, summary, passed, "Every sent turn has a complete reply and no motion; semantic mismatches are reported.",
                   note="Cloud inference without seed. Synthetic language and virtual physics only. Pending review.")
    if not passed:
        raise SystemExit("Review partial results. No retries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", required=True, type=Path)
    oracle(ROOT / parser.parse_args().oracle)
