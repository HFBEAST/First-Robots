"""Score new language proposals separately from the resulting session plan."""
import hashlib
from pathlib import Path

from experiment_management.run import sha256_bytes
from first_robots.mug_language import SYSTEM, local_model
from first_robots.mug_session import MugSession
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def verify_language(params, weights):
    require(SYSTEM == params["system"], "Different prompt")
    for name, digest in params["language"]["sha256"].items():
        with (weights / name).open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, "Weight mismatch")


def run(script, config, python, weights):
    exp = read_json(config)
    files = [Path(__file__), ROOT / "research/protocols/mug_revision.py",
             ROOT / "config/sim_mug.json", ROOT / "config/sim_pick_place.json"]
    previous, obs = verified_result(exp["predecessor"], files)
    for item in previous["inputs"]:
        if item["path"].startswith(("src/", "assets/", "config/")):
            require(sha256_bytes((ROOT / item["path"]).read_bytes()) == item["sha256"], item["path"])
    params = dict(previous["execution"]["parameters"], experiment=exp)
    gold = obs["conditions"]["gold"][0]
    summary = dict(conditions={}, skipped=[x[0] for x in exp["tests"]])
    with start_run(script, config, params, files, "Held-out phrasing before virtual dispatch.") as rec:
        passed = False
        try:
            verify_language(params, weights)
            with local_model(python, weights) as (runtime, infer):
                summary["runtime"] = runtime
                control = summary["control"] = MugSession(infer).turn(gold["input"])
                require(runtime == obs["runtime"] and control == gold, "Changed 015 control")
                for name, prior, text, expected, *goal in exp["tests"]:
                    require(text.strip() != "确认执行", "Execution forbidden")
                    session = MugSession(infer)
                    if prior:
                        session.infer = lambda _: control["model"]
                        require(session.turn(gold["input"]) == control, "Changed context")
                        session.infer = infer
                    row = summary["conditions"][name] = session.turn(text)
                    raw = row["model"]
                    require(not session.trace and not row["motion_started"] and len(raw["ids"]) <= 32,
                            "Unexpected execution or output budget")
                    actual = [row.get(k) for k in ("status", "zone", "restriction", "part")]
                    row.update(fields_match=raw["eos"] and raw["text"].strip() == expected,
                               decision_match=actual == goal, incorrect_ready=row["status"] == "ready" and actual != goal)
                    print(name, raw["text"], actual, row["fields_match"], row["decision_match"], flush=True)
                    summary["skipped"].remove(name)
            passed = len(summary["conditions"]) == 8 and not summary["skipped"]
        except Exception as exc:
            summary["error"] = repr(exc)
            print(summary["error"], summary["skipped"])
        for key in ("fields_match", "decision_match", "incorrect_ready"):
            rec.add_metric(key, sum(bool(r.get(key)) for r in summary["conditions"].values()), "count")
        finish_run(rec, summary, passed, "Frozen control reproduced, all probes recorded with zero dispatch. Scores separate.")
    if not passed:
        raise SystemExit("Review language evidence")
