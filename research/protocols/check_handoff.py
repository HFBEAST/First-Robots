"""Read-only handoff check. Uses only the standard library, no simulator or model. Also stops when a stage left its four questions open."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return path.read_text(encoding="utf-8")


def check_pending(state, config):
    previous = (state["active_runs"] or [state["known_baseline"]])[-1]
    if config["experiment_id"] != state["pending_id"] or config["predecessor"] != previous:
        raise ValueError(f"Expected pending run {state['pending_id']} after {previous}")


def briefing(state):
    brief = state["continuity"]
    labels = {"goal": "目标", "route": "路线", "delivery": "呈现", "limits": "边界", "usage": "中断预防"}
    if not all(brief.get(k) for k in (*labels, "version", "source", "time", "confidence", "decisions")):
        raise ValueError("Incomplete continuity brief")
    lines = [f"{label}　{brief[k]}" for k, label in labels.items()]
    decisions = state["autonomy"]["pending_decisions"]
    for key in brief["decisions"]:
        matches = [d for d in decisions if d["id"] == key]
        if len(matches) != 1 or not all(matches[0].get(k) for k in ("decision", "decided_at", "evidence")):
            raise ValueError(f"Missing or ambiguous decision: {key}")
        lines.append(key + "　" + matches[0]["decision"])
    return "\n".join(lines)


def check(state, root=ROOT):
    research = root / "research"
    listed = state["active_runs"]
    pending = state.get("pending_id")
    failed = state.get("failed_runs", [])
    recorded = {p.stem for p in (research / "runs").glob("EXP-*-mug-*.json")}
    unlisted = recorded.difference(listed, failed)
    if unlisted:
        raise ValueError(f"Check newer or interrupted runs first: {sorted(unlisted)}")
    if len(set(listed)) != len(listed) or not state["next"] or not state["updated_at"]:
        raise ValueError("Incomplete or duplicate checkpoint")
    for name in (state["guide"], state["source"], state["report"], *state["knowledge"]):
        if not (root / name).is_file():
            raise ValueError(f"Missing handoff document: {name}")
    if pending:
        if not (research / f"configs/{pending}.json").is_file():
            raise ValueError("Missing pending configuration")
        check_pending(state, json.loads(read(research / f"configs/{pending}.json")))
        for key in ("runs/{}.json", "reports/{}.result.json", "artifacts/{}", "experiments/{}.execution.record.json"):
            if (research / key.format(pending)).exists():
                raise ValueError(f"Do not repeat {pending}, inspect existing evidence")
    previous = state["known_baseline"]
    count = 0
    for rid in [previous, *listed]:
        manifest = json.loads(read(research / f"runs/{rid}.json"))
        report = json.loads(read(research / f"reports/{rid}.result.json"))
        record = json.loads(read(research / f"experiments/{rid}.execution.record.json"))
        if not (manifest["run_id"] == report["run_id"] == record["run_id"] == rid
                and manifest["results"]["passed"] and not manifest["code"]["dirty_at_start"]
                and report["status"] == "passed_pending_human_review"):
            raise ValueError(f"Review run state manually: {rid}")
        if rid in listed and manifest["baseline"]["reference"] != previous:
            raise ValueError(f"Unexpected predecessor: {rid}")
        for item in [*manifest["artifacts"], record["result"]]:
            path = (root / item["path"]).resolve()
            if not path.is_relative_to(research.resolve()) or not path.is_file():
                raise ValueError(f"Missing or out-of-scope artifact: {item['path']}")
            if "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Artifact mismatch: {item['path']}")
            count += 1
        previous = rid
    for rid in failed:
        # Preserved failures: consistent IDs, recorded as not passed, artifacts intact. Not in the predecessor chain.
        manifest = json.loads(read(research / f"runs/{rid}.json"))
        report = json.loads(read(research / f"reports/{rid}.result.json"))
        record = json.loads(read(research / f"experiments/{rid}.execution.record.json"))
        if rid in listed or not (manifest["run_id"] == report["run_id"] == record["run_id"] == rid
                                 and manifest["results"]["passed"] is False and not manifest["code"]["dirty_at_start"]):
            raise ValueError(f"Review failed run state manually: {rid}")
        for item in [*manifest["artifacts"], record["result"]]:
            path = (root / item["path"]).resolve()
            if not path.is_relative_to(research.resolve()) or not path.is_file():
                raise ValueError(f"Missing or out-of-scope artifact: {item['path']}")
            if "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Artifact mismatch: {item['path']}")
            count += 1
    if [fact["source"] for fact in state["verified"]] != [f"research/reports/{rid}.result.json" for rid in listed]:
        raise ValueError("Verified facts do not match the ordered mug runs")
    for fact in state["verified"]:
        if not (root / fact["source"]).is_file() or not all(fact[k] for k in ("time", "confidence", "version", "fact")):
            raise ValueError("Incomplete evidence fact")
    return count


def validate_checkout(state, root=ROOT):
    """Validate against this checkout while preserving the original recording paths."""
    from experiment_management import validate_manifest, validate_pair

    runs = [state["known_baseline"], *state["active_runs"], *state.get("failed_runs", [])]
    warnings = set()
    with TemporaryDirectory(dir=root / "research") as temp:
        for rid in runs:
            manifest = json.loads(read(root / f"research/runs/{rid}.json"))
            if not manifest["code"].get("repository"):
                raise ValueError(f"Missing original repository: {rid}")
            manifest["code"]["repository"] = str(root.resolve())
            local = Path(temp) / f"{rid}.json"
            local.write_text(json.dumps(manifest, allow_nan=False), encoding="utf-8")
            errors, notes = validate_manifest(local)
            pair_errors, pair_notes = validate_pair(
                repo_root=root, record_path=root / f"research/experiments/{rid}.execution.record.json")
            if errors or pair_errors:
                raise ValueError(f"{rid}: {errors + pair_errors}")
            warnings.update(notes + pair_notes)
    for warning in sorted(warnings):
        print("WARNING:", warning)
    print(f"Validated {len(runs)} manifests and pairs in current checkout")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-checkout", action="store_true")
    args = parser.parse_args()
    state = json.loads(read(ROOT / "research/handoff.json"))
    checks = check(state)
    from research.protocols.stage_questions import check_stages, reminder
    check_stages(state, ROOT)
    if args.validate_checkout:
        validate_checkout(state)
    print(f"Checkpoint {state['phase']} | {len(state['active_runs'])} mug runs | {checks} artifact and result references OK")
    print(briefing(state))
    print(reminder())
    print("正式前序", state["active_runs"][-1], "待跑", state["pending_id"], "报告", state["report"])
    print("下一步", state["next"])
    from research.protocols.work_session import describe, inspect, location
    print("写入锁", describe(inspect(location())))
