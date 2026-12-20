"""Frozen 066 routes, without assuming every new scene reproduces the original failures."""
import hashlib
import json
from pathlib import Path

from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_entry_limits import adaptive
from research.protocols.mug_grip import reverse_exit
from research.protocols.mug_revision import require
from research.protocols.mug_transfer_check import evaluate
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def audit(row, case):
    part, center = case[-2:]
    require(row["part"] == part and row["center"] == center, "Intent changed")
    require(not center or "landing_checks" not in row, "Center relaxation")
    tests = row["attempts"] + ([row["execution"]] if "execution" in row else [])
    for test in tests:
        require(test["part"] == part, "Prohibited part")
        if center:
            require("destination" not in test.get("path", {}), "Prohibited offset")
        if part == "handle":
            require("path" not in test, "Body fallback")
    require(row["decision"] in ("refused", "clarify", "landed"), "Execution mismatch")
    if row["decision"] == "landed":
        require(row["execution"]["landed"] and (not center or row["center_error_mm"] == 0),
                "Unverified delivery")
    else:
        require("execution" not in row and "未启动" in row["feedback"], "Unclear stop")


def investigate(prev, case, out):
    base, frozen, spec = prev["task"], prev["frozen"], prev["experiment"]
    styles = {k: prev["mug"]["fixture"][k] for k in ("body", "handle")}
    rows = out["rows"] = {}

    def finished(key, row):
        audit(row, case)
        require(row["observation"] == rows["baseline"]["observation"], "Observation drift")
        out.update(last=key, decision=row["decision"], feedback=row["feedback"])
        return row["decision"] != "refused"

    first = rows["baseline"] = {}
    evaluate(base, styles, prev["grid"], frozen, case, first)
    if finished("baseline", first) or first["part"] != "body":
        return
    stops = [t["checkpoints"][-1]["held_prediction"]["blocking_contacts"][0]
             for t in first["attempts"][1:] if t["reason"].startswith("held_contact_predicted:")]
    if not stops or not all(pair[0] == "handle_link_1" for pair in stops):
        return

    start = styles["body"]["z_m"]
    eligible = []
    for key, fraction in spec["fractions"]:
        z = start + (base["cylinder"]["half_height_m"]-start)*fraction
        variant = dict(styles, body=dict(styles["body"], z_m=z))
        control = rows[key] = {}
        evaluate(base, variant, prev["grid"], frozen, case, control)
        if finished(key, control):
            return
        if not any(node["reachable"] for node in control["screen"]["entries"]):
            eligible.append((key, fraction, variant))

    exits = []
    for key, fraction, variant in eligible:
        result = rows[key + "_entry"] = {}
        adaptive(base, variant, prev, frozen, case, spec, rows[key], result, lambda tag: None)
        row = result["adaptive"]
        if not result["selection"]["selected"]:
            require(row["decision"] == "refused" and "未启动" in row["feedback"], "Missing stop")
            continue
        if finished(key + "_entry", row):
            return
        if any("release" in t.get("reached", []) for t in row["attempts"]):
            exits.append([key, fraction])

    if exits:
        reverse_exit(base, styles, prev, frozen, case, dict(spec, fractions=exits), rows, lambda tag: None)
        for key, _ in exits:
            label = key + "_exit"
            if finished(label, rows[label]):
                return


def check_control(out, old):
    rows = json.loads(json.dumps(out["rows"]))
    require(out["decision"] == "landed" and "halfway_exit" in rows, "Control did not land")
    require(all(rows[k] == v for k, v in old.items() if k not in ("diagnosis", "unfinished")),
            "066 preview or execution changed")


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, old = verified_result(exp["reference"], files)
    prev = manifest["execution"]["parameters"]
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    if exp["predecessor"] != exp["reference"]:
        prior, _ = verified_result(exp["predecessor"], files)
        for path in (script, Path(__file__)):
            record, = [i for i in prior["inputs"] if ROOT / i["path"] == path]
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], "Adapter drift")
        require(exp["cases"] == prior["execution"]["parameters"]["experiment"]["transfer"], "Cases changed")
    cases = [prev["case"], *exp["cases"]]
    summary = dict(unfinished=[c[0] for c in cases])
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    params = dict(prev, experiment=exp, frozen_strategy=prev["experiment"])
    with start_run(script, config, params, files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            for case in cases:
                tag = case[0]
                out = summary[tag] = {}
                investigate(prev, case, out)
                if case == prev["case"]:
                    check_control(out, old)
                if case[1:6] == prev["case"][1:6]:
                    require(out["rows"]["baseline"]["observation"] == old["baseline"]["observation"],
                            "Scene changed across commands")
                if case[-1] and case[-2] == "body":
                    exit_row = out["rows"]["halfway_exit"]
                    require(json.loads(json.dumps(exit_row["attempts"])) == old["halfway_exit"]["attempts"][:-1],
                            "Changed route before forbidden offset")
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=tag, row=out), ensure_ascii=False, allow_nan=False), file=stream)
                summary["unfinished"].remove(tag)
                print(tag, out["decision"], out["last"], flush=True)
            for decision in ("landed", "refused", "clarify"):
                rec.add_metric(decision, sum(summary[c[0]]["decision"] == decision for c in exp["cases"]), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Control and frozen command and motion checks complete.")
    if not passed:
        raise SystemExit("Preserve partial evidence. Do not repeat this ID.")
