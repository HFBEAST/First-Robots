"""099. Which visiting order would have reached the accepted entry with fewer physical previews?

Offline only. The four recorded searches of 090/091 tried every entry before the accepted one, and each
entry's previews depend on nothing but that entry, so any other order can be costed exactly from the
records. Three orders over the same candidate set are compared:

- recorded: tier by tier, fixed axis order.
- clearance: all entries, widest static gap first, from geometry alone.
- progress: the first tier as recorded, then always continue the axis whose latest entry got furthest.

An order never accepts anything; every gate stays where it was. The accepted entry must be the recorded one.
"""
import json
from pathlib import Path

import mujoco
import numpy as np

from research.protocols import mug_approach as plan
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_dual_route import qualified
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result

BEFORE_RELEASE = ("via", "pregrasp", "descend", "close", "lift", "transfer", "lower", "release")
RELEASED = len(BEFORE_RELEASE)


def key(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def progress(attempts, checks):
    """How far an entry got: nominal stage, then position copies passed, then put-back copies passed."""
    best = (0, 0, 0)
    for a in attempts:
        stage = a["reason"].split(":")[-1]
        best = max(best, (BEFORE_RELEASE.index(stage) if stage in BEFORE_RELEASE else RELEASED, 0, 0))
    for c in checks:
        best = max(best, (RELEASED + 1, sum(p["landed"] for p in c["delivery"]), sum(p["placed"] for p in c["return"])))
    return best


def by_progress(tiers, axes, visit):
    """Best-first over (tier, axis). visit returns (score, accepted). Yields every entry unless accepted."""
    score, depth = {}, {}

    def step(tier, axis):
        score[axis], done = visit(tier, axis)
        depth[axis] = tier + 1
        return done

    for axis in range(axes):
        if step(0, axis):
            return
    while True:
        open_axes = [a for a in range(axes) if depth[a] < tiers]
        if not open_axes:
            return
        axis = max(open_axes, key=lambda a: (score[a], -depth[a], -a))
        if step(depth[axis], axis):
            return


def in_order(sequence, visit):
    for tier, axis in sequence:
        if visit(tier, axis)[1]:
            return


def clearance(base, styles, est, sites, samples):
    """Smallest static gap on the way in, jaws open: robot to mug handle, tray and table. Metres."""
    task, model, data = plan.scene(base, est, "body", plan.fixture_for(styles, est, "body"), est["tray"]["center_xy_m"])
    goal = plan.witness(model, task, task["grasp_site_world_m"])
    active = [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
    mug = model.body("task_cylinder").id
    fixed = [g for g in active if model.body_weldid[model.geom_bodyid[g]] == 0]
    handle = [g for g in active if model.geom_bodyid[g] == mug and model.geom(g).name.startswith("handle_")]
    robot = [g for g in active if g not in fixed and model.geom_bodyid[g] != mug]
    require(len(handle) == 3 and robot and fixed, "Unexpected geometry")
    gaps = []
    for site in sites:
        start = plan.witness(model, task, site)
        if start is None:
            gaps.append(None)
            continue
        gap = np.inf
        for f in np.linspace(0, 1, samples):
            data.qpos[:6] = start + f * (goal - start)
            mujoco.mj_kinematics(model, data)
            for r in robot:
                for o in handle + fixed:
                    gap = min(gap, mujoco.mj_geomDistance(model, data, r, o, min(gap, .2), None))
        gaps.append(float(gap))
    return gaps


def catalogue(params, row, skipped):
    """Per-entry records and preview counts, with and without the 094 early exits."""
    est, base, styles = row["observation"], params["task"], params["mug"]["fixture"]
    planner = params["frozen"]["planner"]
    task, _, _ = plan.scene(base, est, "body", plan.fixture_for(styles, est, "body"), est["tray"]["center_xy_m"])
    radii = [g["radii"] for g in row["groups"]]
    grid = [list(plan.entries(task, est["heading_deg"], dict(planner, tangent_radii=[r]))) for r in radii]
    require(grid[0] == row["selection"]["selected"]["sites"], "Tier sites differ")
    where = {key(site): (t, a) for t, tier in enumerate(grid) for a, site in enumerate(tier)}
    items = {}
    for a in row["attempts"]:
        items.setdefault(where[key(a["path"]["entry"])], dict(attempts=[], checks=[]))["attempts"].append(a)
    limit = {s["index"]: s["checked"] for s in skipped}
    for i, c in enumerate(row["checks"], 1):
        items[where[key(c["path"]["entry"])]]["checks"].append((i, c))
    for item in items.values():
        cost = {}
        for name, cut in (("full", {}), ("early", limit)):
            seen = {("nominal", key(a["path"])) for a in item["attempts"]}
            for i, c in item["checks"]:
                poses = [None] + [p["center"] for p in c["delivery"]]
                seen.update(("delivery", key([c["path"], pose])) for pose in poses[1:][:cut.get(i)])
                if i not in cut:
                    back = [c["path"]["entry"], c["path"]["via"]]
                    seen.update(("return", key([back, pose])) for pose, _ in zip(poses, c["return"]))
            cost[name] = len(seen)
        item["checks"] = [c for _, c in item["checks"]]
        item.update(cost=cost, score=progress(item["attempts"], item["checks"]),
                    accepted=any(map(qualified, item["checks"])))
    return grid, items


def replay(grid, items, order):
    """Walk one order through the records. Entries the recorded search never reached have no known outcome."""
    visited, unknown = [], []

    def visit(tier, axis):
        item = items.get((tier, axis))
        if item is None:
            unknown.append([tier, axis])
            return (0, 0, 0), False
        visited.append([tier, axis])
        return item["score"], item["accepted"]

    order(visit)
    known = [items[tuple(v)] for v in visited]
    return dict(entries=len(visited), unknown=unknown, last=visited[-1], accepted=known[-1]["accepted"],
                visited=visited, **{name: 1 + sum(i["cost"][name] for i in known) for name in ("full", "early")})


def compare(params, row, prediction):
    grid, items = catalogue(params, row, prediction["skipped"])
    tiers, axes = len(grid), len(grid[0])
    every = [(t, a) for t in range(tiers) for a in range(axes)]
    samples = params["task"]["motion"]["path_check_samples"]
    gaps = clearance(params["task"], params["mug"]["fixture"], row["observation"], [grid[t][a] for t, a in every], samples)
    require(None not in gaps, "Unreachable entry")
    widest = [every[i] for i in sorted(range(len(every)), key=lambda i: -gaps[i])]
    out = dict(recorded=replay(grid, items, lambda v: in_order(every, v)),
               clearance=replay(grid, items, lambda v: in_order(widest, v)),
               progress=replay(grid, items, lambda v: by_progress(tiers, axes, v)))
    ref = out["recorded"]
    require([ref["full"], ref["early"]] == [sum(prediction[k]["computed"].values()) for k in ("before", "after")]
            and ref["entries"] == len(items) and not ref["unknown"], "Recorded order not reproduced")
    accepted = [list(k) for k, i in items.items() if i["accepted"]]
    require(len(accepted) == 1 and all(r["accepted"] and r["last"] == accepted[0] for r in out.values()),
            "Different accepted entry")
    require(grid[accepted[0][0]][accepted[0][1]] == row["path"]["entry"], "Accepted entry is not the executed one")
    rank = widest.index(tuple(accepted[0])) + 1
    return dict(orders=out, accepted=accepted[0], clearance_rank=rank,
                gaps_mm=[[t, a, 1000 * g] for (t, a), g in zip(every, gaps)],
                scores=[[*k, *i["score"], i["cost"]["full"], i["cost"]["early"]] for k, i in sorted(items.items())])


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    verified_result(exp["predecessor"], files)
    m90, r90 = verified_result(exp["cup_minus"], files)
    m91, r91 = verified_result(exp["others"], files)
    m94, r94 = verified_result(exp["prediction"], files)
    strip = lambda m: {k: v for k, v in m["execution"]["parameters"].items() if k not in ("experiment", "policy")}
    params = strip(m91)
    require(params == strip(m90) == strip(m94), "Settings differ")
    files += [ROOT / f"research/protocols/{name}.py" for name in
              ("mug_approach", "mug_dual_route", "mug_revision", "check_handoff", "mug_held_prediction", "mug_gated_regrid")]
    rows = {"cup_minus": r90["rows"]["cup_minus"], **{k: v["plan"] for k, v in r91["rows"].items()}}
    require(set(rows) == set(exp["cases"]) and not r94["unfinished"], "Scene set changed")
    summary = dict(unfinished=list(exp["cases"]), rows={})
    progress_log = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress_log.parent.mkdir(parents=True)
        try:
            for name in exp["cases"]:
                row = summary["rows"][name] = compare(params, rows[name], r94["rows"][name]["extended"])
                with progress_log.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=name, row=row), allow_nan=False), file=stream)
                summary["unfinished"].remove(name)
                print(name, {k: (v["entries"], v["full"], v["early"], len(v["unknown"])) for k, v in row["orders"].items()},
                      "clearance rank", row["clearance_rank"], flush=True)
            totals = summary["totals"] = {
                order: {k: sum(r["orders"][order][k] for r in summary["rows"].values()) for k in ("entries", "full", "early")}
                for order in ("recorded", "clearance", "progress")}
            for order, t in totals.items():
                rec.add_metric(order + "_early", t["early"], "count")
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
            print(summary["error"], flush=True)
        if progress_log.exists():
            rec.add_artifact(progress_log)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Recorded order reproduced, same accepted entry under every order.",
                   note="Offline replay of verified records plus static geometry, null seed. Pending review.")
    if not passed:
        raise SystemExit("Preserve evidence. Do not repeat this ID.")
