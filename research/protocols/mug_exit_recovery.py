"""Use the released entry to change withdrawal only, with 071's observation probes unchanged."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from research.protocols import mug_pixel_recovery as guard
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_constraints import audit, investigate
from research.protocols.mug_grip import reverse_exit
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def needs_exit(before):
    if before["decision"] != "refused" or before["strategy"] != "choose_distance":
        return False
    row = before["adaptive"]
    return ("execution" not in row and row.get("part") == "body"
            and any("release" in t.get("reached", []) and t["reason"].endswith(":withdraw")
                    and t["blocking"] for t in row.get("attempts", [])))


def change_exit(prev, case, result):
    base = prev["task"]
    styles = {k: prev["mug"]["fixture"][k] for k in ("body", "handle")}
    summary = result["reverse"] = dict(base_entry=result["before"])
    reverse_exit(base, styles, prev, prev["frozen"], case, dict(fractions=[["base", 0]]),
                 summary, lambda tag: None)
    row = summary["base_exit"]
    audit(row, case)
    result.update(decision=row["decision"], feedback=row["feedback"])
    del summary["base_entry"]


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, old = verified_result(exp["predecessor"], files)
    params = manifest["execution"]["parameters"]
    prev = dict(params, experiment=params["frozen_strategy"])
    require(exp["cases"] == params["experiment"]["cases"], "Cases changed")
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    cases = exp["cases"]
    summary = dict(unfinished=[c[0] for c in cases])
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            for case in cases:
                tag = case[0]
                result = summary[tag] = dict(before=dict(control={}))
                before = result["before"]
                investigate(prev, case, before["control"])
                guard.guarded(prev, case, before, old["combined"]["probes"][0]["nominal"]
                              if tag == "combined" else None)
                require(json.loads(json.dumps(before)) == old[tag], "071 not reproduced")
                result.update(decision=before["decision"], feedback=before["feedback"])
                if needs_exit(before):
                    # Use the unchanged 071 guard around the 066 strategy in this isolated process.
                    with patch.object(guard, "recover", change_exit):
                        guard.guarded(prev, case, result, None)
                    require(result["reverse"]["base_exit"]["exit_settings"] != params["frozen"]["exit"],
                            "No change to exit")
                require(("reverse" in result) == (tag in exp["expected_exit"]), "Routing changed")
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=tag, row=result), ensure_ascii=False, allow_nan=False), file=stream)
                summary["unfinished"].remove(tag)
                print(tag, before["cause"], result["decision"], flush=True)
            rec.add_metric("combined_landed", int(summary["combined"]["decision"] == "landed"), "count")
            rec.add_metric("changed_exits", sum("reverse" in summary[c[0]] for c in cases), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Frozen controls, recovery dispatch and constraint audits completed.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
