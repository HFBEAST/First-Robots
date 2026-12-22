"""103. Re-audit the 102 workers with the one comparison that was wrong.

All fifteen 102 workers finished; the parent then compared attempt lists per entry literally. The recorded
order opens its first tier as a group and logs the same cached preview twice, a single-entry visit logs it
once. Here exact repeats are dropped, and a repeat that differs in any field is an error. Every other 102
criterion is applied unchanged to the hash-bound 102 rows. Nothing is simulated.

One extra policy is costed from the same records and labelled exploratory: the original 36 entries by push,
then only the shifted ones not already tried.
"""
from collections import Counter
import json
from pathlib import Path

from research.protocols import mug_guided_order as guided
from research.protocols import mug_order_replay as replay
from research.protocols import mug_push_first as first
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_retreat_replay_cost import first_block
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, sha256_bytes, start_run, verified_result


def without_repeats(row):
    """Drop attempts identical to an earlier one on the same path. Same path, other result: refuse."""
    seen, kept = {}, []
    for a in row["attempts"]:
        k = replay.key(a["path"])
        if k in seen:
            require(seen[k] == a, "One path, two outcomes")
            continue
        seen[k] = a
        kept.append(a)
    return dict(row, attempts=kept)


def workers(run_id, inputs):
    """Rows of the stopped run. It must have failed in the comparison only, with every worker complete."""
    path = ROOT / "research/runs" / f"{run_id}.json"
    manifest = read_json(path)
    result = read_json(ROOT / "research/reports" / f"{run_id}.result.json")["observations"]
    log = ROOT / "research/artifacts" / run_id / "progress.jsonl"
    expected = {i["path"]: i["sha256"] for i in manifest["artifacts"]}
    require(manifest["results"]["passed"] is False and result["unfinished"] == ["comparison"]
            and expected[log.relative_to(ROOT).as_posix()] == sha256_bytes(log.read_bytes()), "Unverified 102 rows")
    rows = {r["tag"]: r["row"] for r in map(json.loads, log.read_text(encoding="utf8").splitlines()) if r["tag"] != "comparison"}
    require(rows == result["rows"] and not any("error" in r for r in rows.values()), "Incomplete workers")
    inputs += [path, log]
    return manifest, rows


def entry_costs(row):
    """Computed previews per entry, from the paths and copies it logged."""
    out = {}
    for k, e in guided.by_entry(row).items():
        seen = {("nominal", replay.key(a["path"])) for a in e["attempts"]}
        for c in e["checks"]:
            poses = [None] + [p["center"] for p in c["delivery"]]
            seen.update(("delivery", replay.key([c["path"], p])) for p in poses[1:])
            seen.update(("return", replay.key([c["path"]["entry"], c["path"]["via"], p])) for p, _ in zip(poses, c["return"]))
        out[k] = len(seen)
    require(1 + sum(out.values()) == guided.computed(row), "Preview count not reproduced")
    return out


def fallback(push, shifted):
    """Exploratory: finish the push order, then the shifted entries it did not contain."""
    a, b = entry_costs(push), entry_costs(shifted)
    if push["decision"] == "landed":
        return dict(decision="landed", computed=guided.computed(push), extra_entries=0)
    extra = [k for k in b if k not in a]
    return dict(decision=shifted["decision"], computed=guided.computed(push) + sum(b[k] for k in extra), extra_entries=len(extra))


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    require(exp["audited"] in state["failed_runs"], "102 must stay a failed run")
    files = [Path(__file__), Path(first.__file__), Path(guided.__file__), Path(replay.__file__), ROOT / "research/handoff.json"]
    _, offline = verified_result(exp["predecessor"], files)
    _, r100 = verified_result(exp["refusals"], files)
    _, r98 = verified_result(exp["live_control"], files)
    manifest, rows = workers(exp["audited"], files)
    source = manifest["execution"]["parameters"]["experiment"]
    clean = {k: without_repeats(v) for k, v in rows.items()}
    summary = dict(unfinished=["control", "refused", "scenes", "blocks", "fallback"], repeats={}, pairs={}, facts={})
    log = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    settings = {k: v for k, v in manifest["execution"]["parameters"].items() if k != "experiment"}
    with start_run(script, config, dict(settings, experiment=exp, audited=source), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        log.parent.mkdir(parents=True)
        try:
            summary["repeats"] = {k: len(rows[k]["attempts"]) - len(clean[k]["attempts"]) for k in rows}
            summary["facts"] = {k: first.facts(r) for k, r in rows.items()}
            for r in rows.values():
                first.search.validate_execution(r)
            old, control = r98["rows"]["early"], rows["control:push"]
            want = offline["rows"]["cup_plus"]["orders"]["push"]
            summary["pairs"]["control"] = first.compare(without_repeats(old), clean["control:push"], True)
            require(guided.computed(control) == want["early"] and len(guided.by_entry(control)) == want["entries"]
                    and all(control[k] == old[k] for k in ("path", "feedback", "actual", "cancel")), "Control differs")
            summary["unfinished"].remove("control")
            for n in source["refused"]:
                before = without_repeats(r100["rows"][n + ":recorded"])
                summary["pairs"][n + ":shifted"] = first.compare(before, clean[n + ":shifted"], False)
            summary["unfinished"].remove("refused")
            for n in source["scenes"]:
                for arm in ("push", "shifted"):
                    summary["pairs"][f"{n}:{arm}"] = first.compare(clean[n + ":recorded"], clean[f"{n}:{arm}"], arm == "push")
            summary["totals"] = {arm: dict(
                computed=sum(summary["facts"][f"{n}:{arm}"]["computed"] for n in source["scenes"]),
                wall_s=sum(summary["facts"][f"{n}:{arm}"]["wall_s"] for n in source["scenes"]),
                landed=sum(summary["facts"][f"{n}:{arm}"]["decision"] == "landed" for n in source["scenes"])) for arm in first.ARMS}
            summary["unfinished"].remove("scenes")
            # Where checked routes stop, by handle-axis offset, in the arms that searched the shifted range.
            summary["blocks"] = {}
            for tag, r in rows.items():
                if tag.endswith(":shifted"):
                    axis = {replay.key(e): o[1] for e, o in zip([json.loads(k) for k in guided.by_entry(r)], r["probe"]["order"])}
                    count = Counter()
                    for c in r["checks"]:
                        if not replay.qualified(c):
                            count[(axis[replay.key(c["path"]["entry"])], *first_block(c))] += 1
                    summary["blocks"][tag] = [[*k, v] for k, v in sorted(count.items(), key=str)]
            summary["unfinished"].remove("blocks")
            summary["fallback"] = {n: fallback(rows[n + ":push"], rows[n + ":shifted"]) for n in source["scenes"]}
            summary["unfinished"].remove("fallback")
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
        with log.open("a", encoding="utf8", newline="\n") as stream:
            print(json.dumps(summary, ensure_ascii=False, allow_nan=False), file=stream)
        rec.add_artifact(log)
        passed = not summary["unfinished"] and "error" not in summary
        if passed:
            for arm, t in summary["totals"].items():
                rec.add_metric("computed_" + arm, t["computed"], "count")
                rec.add_metric("landed_" + arm, t["landed"], "count")
        print(summary.get("error"), json.dumps({k: summary.get(k) for k in ("repeats", "pairs", "totals", "fallback")}), flush=True)
        finish_run(rec, summary, passed, "102 criteria applied to its hash-bound rows, exact repeats removed.",
                   note="Offline audit of a run that stays failed. No simulation. Pending review.")
    if not passed:
        raise SystemExit("Preserve evidence. Do not repeat this ID.")
