"""Common provenance checks for the geometry and instruction studies."""
from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path

from experiment_management.run import RunRecorder, sha256_bytes, strict_json_bytes, write_json_pair

ROOT = Path(__file__).resolve().parents[2]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verified_result(run_id: str, inputs: list[Path]) -> tuple[dict, dict]:
    manifest_path = ROOT / "research/runs" / f"{run_id}.json"
    path = ROOT / "research/reports" / f"{run_id}.result.json"
    manifest, result = read_json(manifest_path), read_json(path)
    expected = {item["path"]: item["sha256"] for item in manifest["artifacts"]}
    if not (manifest["run_id"] == result["run_id"] == run_id and manifest["level"] == "formal"
            and manifest["results"]["passed"] and manifest["code"]["dirty_at_start"] is False
            and result["status"] == "passed_pending_human_review"
            and expected[path.relative_to(ROOT).as_posix()] == sha256_bytes(path.read_bytes())):
        raise ValueError(f"Unverified predecessor: {run_id}")
    inputs.extend([manifest_path, path])
    return manifest, result["observations"]


def start_run(script: Path, config: Path, parameters: dict, inputs: list[Path], objective: str) -> RunRecorder:
    experiment = parameters["experiment"]
    rid = experiment["experiment_id"]
    files = [script, Path(__file__), config, ROOT / experiment["plan"], ROOT / "requirements-simulation.txt",
             ROOT / "research/experiments" / f"{rid}.record.json", *inputs]
    for folder in (ROOT / "src/first_robots", ROOT / "tests", (ROOT / parameters["task"]["model"]).parent):
        files.extend(p for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix != ".pyc")
    if any((ROOT / "research" / folder / (rid + suffix)).exists() for folder, suffix in (
            ("reports", ".result.json"), ("experiments", ".execution.record.json"), ("artifacts", ""), ("runs", ".json"))):
        raise FileExistsError("Refusing to overwrite existing evidence")
    recorder = RunRecorder(
        run_id=rid, objective=objective, script=script, repo_root=ROOT, output_root=ROOT / "research/runs",
        parameters=parameters, random_seed=None, level="formal",
        inputs=[{"kind": "frozen_input", "path": p.relative_to(ROOT).as_posix(), "sha256": sha256_bytes(p.read_bytes())} for p in files],
        baseline={"kind": "comparison", "reference": experiment["predecessor"]})
    code = recorder.manifest["code"]
    if not code["traceable"] or code["dirty_at_start"] is not False:
        raise RuntimeError("Formal evidence needs a clean, traceable checkout")
    recorder.manifest["runtime"]["packages"] = {name: importlib.metadata.version(name) for name in ("mujoco", "numpy", "experiment-management")}
    return recorder


def finish_run(recorder: RunRecorder, summary: dict, passed: bool, criteria: str, *,
               note: str = "Deterministic null seed exception in plan. Virtual inputs only, pending human review.") -> None:
    rid = recorder.manifest["run_id"]
    result_path = ROOT / "research/reports" / f"{rid}.result.json"
    record_path = ROOT / "research/experiments" / f"{rid}.execution.record.json"
    review = {"status": "pending_human_review", "adopted": False}
    result = {"schema_version": "first-robots/research-result/v1", "run_id": rid,
              "status": "passed_pending_human_review" if passed else "blocked_pending_human_review",
              "observations": summary, "review": review}
    record = {"schema_version": "first-robots/experiment-record/v1", "run_id": rid,
              "kind": read_json(ROOT / "research/experiments" / f"{rid}.record.json")["kind"],
              "result": {"path": result_path.relative_to(ROOT).as_posix(), "sha256": sha256_bytes(strict_json_bytes(result))},
              "review": review}
    write_json_pair(first_path=record_path, first_content=record, second_path=result_path, second_content=result)
    recorder.add_artifact(record_path)
    recorder.add_artifact(result_path)
    recorder.complete(passed=passed, criteria=criteria, note=note)
