"""Inject recorded task revisions at deterministic boundaries of an offline control stream."""
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
from experiment_management.run import sha256_bytes

from research.protocols import mug, mug_revision
from research.protocols.mug_revision import Replay, checked_trace, feedback, require, snapshot, validate_preview
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def injection_points(old, new):
    require(np.array_equal(old["time_s"], new["time_s"]), "Time grids differ")
    diff = np.flatnonzero(np.any(old["ctrl"] != new["ctrl"], axis=1))
    require(len(diff) > 0, "Destination commands identical")
    d = int(diff[0])
    require(old["phase"][d] == "transfer" and old["time_s"][d] > old["time_s"][d-1]
            and all(np.array_equal(old[k][:d], new[k][:d]) for k in ("qpos", "qvel")), "Unexpected prefix")

    def middle(name):
        indices = np.flatnonzero(old["phase"] == name)
        return int(indices[len(indices)//2])

    return dict(approach=middle("pregrasp"), boundary=d, next=d+1, carrying=middle("transfer"),
                end=len(old["time_s"]))


def replay(sim, row, initial, preview, point):
    row["events"] = sim.events
    v1 = sim.receive()
    require(sim.resolve(v1, initial, preview) == "ready", "Unready original")
    old = sim.active
    if row["source"] == "A2":
        return sim.finish()
    for _ in range(point):
        require(sim.tick(old), "Early rejection")
    live = sim.data
    state = snapshot(sim)
    row["received"] = state
    saved = {k: getattr(live, k).copy() for k in ("ctrl", "qpos", "qvel")}
    state["last_ctrl"] = saved["ctrl"].tolist()
    ct = state["contacts"]
    loaded = ct["floor_support_force_n"] == 0 and all(ct[j] > 0 for j in mug.JAW.values())
    require(loaded if state["phase"] == "transfer" else ct["floor_support_force_n"] > 0,
            "Unexpected object support")
    version = sim.receive()
    require(not sim.tick(old), "Old command escaped before interpretation")
    outcome = sim.resolve(version, row["text"], preview)
    require(sim.resolve(v1, initial, preview) == "ignored" and not sim.tick(old), "Old command escaped")
    require(sim.data is live and live.time == state["time_s"] and sim.index == point
            and all(np.array_equal(getattr(live, k), a) for k, a in saved.items()), "State changed at switch")
    row["loaded"] = loaded
    if outcome == "ready":
        require(sim.active.revision == version and sim.active.zone == "乙", "Incorrect replacement")
        outcome = sim.finish()
        require(sim.data is live, "Reinitialized simulation")
    else:
        require(sim.active is None, "Unexpected fallback")
    row["last"] = snapshot(sim)
    return outcome


def explain(outcome, row):
    if outcome.startswith("placed_"):
        return feedback(outcome, row["text"])
    status = "杯子仍在夹爪中，尚未放下。" if row["loaded"] else "杯子仍由台面支撑。"
    if outcome == "cancelled":
        return "旧任务已取消，回放已暂停。" + status
    if outcome == "clarify":
        return "原目的地已撤销，回放已暂停。" + status + "请确认要放到甲区还是乙区。"
    return feedback(outcome, row["text"]) + status


def run(script, config):
    exp = read_json(config)
    files = [Path(__file__), Path(mug_revision.__file__), Path(mug.__file__)]
    parent, prior = verified_result(exp["predecessor"], files)
    frozen = parent["execution"]["parameters"]
    _, dialogue = verified_result(frozen["experiment"]["dialogue"], files)
    require(not prior["skipped"] and len(prior["conditions"]) == 9 and exp["stage"] == "motion_revision",
            "Incomplete queue study")
    for item in parent["inputs"]:
        if item["path"].startswith(("src/", "assets/", "research/protocols/")):
            require(sha256_bytes((ROOT / item["path"]).read_bytes()) == item["sha256"], item["path"])
    traces = {}
    for key in ("甲-handle", "乙-handle"):
        item = prior["previews"][key]
        traces[key] = checked_trace(parent, item["trace"], files)
        require(validate_preview(item["report"], traces[key], "handle"), "Invalid preview")
    params = dict(frozen, experiment=exp)
    points = injection_points(traces["甲-handle"], traces["乙-handle"])
    cases = dialogue["conditions"]
    summary = dict(points=points, conditions={}, skipped=[t[0] for t in exp["tests"]])
    step = mujoco.mj_step

    def preview(zone, part):
        return traces.get(zone + "-" + part)

    with start_run(script, config, params, files, "Measure stale controls and continuous mug replay after updates.") as rec:
        passed = False
        try:
            require(len(exp["tests"]) == 8, "Unexpected motion budget")
            for name, source, when, expected in exp["tests"]:
                row = summary["conditions"][name] = dict(source=source, when=when, text=cases[source]["raw"]["text"])
                counts = {}
                sim = Replay(params)

                def counted(model, data):
                    version = sim.running.revision
                    require(sim.running is sim.active and version == sim.revision, "Stale command at physics boundary")
                    counts[version] = counts.get(version, 0) + 1
                    step(model, data)

                with patch.object(mujoco, "mj_step", new=counted):
                    outcome = replay(sim, row, cases["A2"]["raw"]["text"], preview, points[when])
                row.update(outcome=outcome, feedback=explain(outcome, row),
                           physics_steps={str(k): v for k, v in counts.items()})
                require(outcome == expected, "Unexpected decision")
                if when == "end":
                    require(counts == {1: 5800}, "Changed control")
                else:
                    before = row["received"]["steps"]
                    row["old_steps_after_update"] = counts.get(1, 0) - before
                    require(counts.get(1) == before and sum(counts.values()) == row["last"]["steps"],
                            "Unexpected physical steps")
                    if outcome == "placed_乙":
                        require(counts.get(2) == 5800 - before, "Unexpected replacement duration")
                    else:
                        require(sum(counts.values()) == before, "Motion after interruption")
                print(name, outcome, counts, flush=True)
                summary["skipped"].remove(name)
            passed = not summary["skipped"]
        except Exception as error:
            summary["error"] = repr(error)
            print(summary["error"], summary["skipped"])
        rec.add_metric("checked_cases", len(exp["tests"]) - len(summary["skipped"]), "count")
        finish_run(rec, summary, passed, "No superseded step and no discontinuous switch in offline simulation.")
    if not passed:
        raise SystemExit("Review interruption evidence")
