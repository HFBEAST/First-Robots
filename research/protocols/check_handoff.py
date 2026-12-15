"""Read-only handoff check. Uses only the standard library, no simulator or model."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return path.read_text(encoding="utf-8")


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


if __name__ == "__main__":
    state = json.loads(read(ROOT / "research/handoff.json"))
    checks = check(state)
    print(f"Checkpoint {state['phase']} | {len(state['active_runs'])} mug runs | {checks} artifact and result references OK")
    print(state["next"])
