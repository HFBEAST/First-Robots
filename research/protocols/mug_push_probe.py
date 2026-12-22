"""101. Can a third of a second of contact physics tell which entry is worth a full check?

063 saw, at 105 degrees, that entries which shove the mug before the jaws close end with a weak grip or none.
The probe simulates only settling and insertion with open jaws, from the observed pose, and measures how
far the mug centre was pushed. No closing, no held-object copies, no destination. It ranks; it never accepts
and never rejects. Here the rank is compared with outcomes already recorded for eight other scenes.
"""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from research.protocols import mug_approach as plan
from research.protocols import mug_order_replay as replay
from research.protocols import mug_staged_commit as staged
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result

INSERTION = ("via", "pregrasp", "descend")


class Insertion(staged.Split):
    """Phase table whose first segment ends when the open jaws reach the grasp point."""

    def __new__(cls, phases):
        obj = tuple.__new__(cls, phases)
        obj.cut = [p for p, _, _ in phases].index("descend") + 1
        return obj


def push(params, est, path):
    """Millimetres the mug centre moved during insertion, or why the insertion stopped."""
    base, styles = params["task"], params["mug"]["fixture"]
    start = perf_counter()
    task, model, data, phases = staged.setup(base, styles, est, dict(entry=path["entry"], via=path["via"]))
    report, _ = staged.segment(model, data, task, Insertion(tuple(phases)), "lift")
    centers = {p["phase"]: p["cylinder_center_world_m"][:2] for p in report["phase_checkpoints"]
               if "cylinder_center_world_m" in p}
    inserted = report["reason"] == "held"
    moved = 1000 * float(np.linalg.norm(np.subtract(centers["descend"], centers["fixture_settle"]))) if inserted else None
    return dict(push_mm=moved, reason="inserted" if inserted else report["reason"], s=perf_counter() - start)


def candidates(params, est, radii, axes):
    """The planner's own static screen over a chosen grid. Blocked entries keep their reason."""
    base, styles, planner = params["task"], params["mug"]["fixture"], params["frozen"]["planner"]
    out = []
    for tier, r in enumerate(radii):
        task, model, data = plan.scene(base, est, "body", plan.fixture_for(styles, est, "body"), est["tray"]["center_xy_m"])
        log = {}
        paths = {replay.key(p["entry"]): p for p in plan.paths(task, model, data, est["heading_deg"],
                                                              dict(planner, tangent_radii=[r], axis_radii=axes), log)}
        for axis, node in enumerate(log["entries"]):
            why = ("clear" if replay.key(node["site"]) in paths else
                   "unreachable" if not node["reachable"] else "blocked")
            out.append(dict(tier=tier, axis=axis, path=paths.get(replay.key(node["site"])), static=why))
    return out


def ranks(values):
    values = np.asarray(values, float)
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values))
    out[order] = np.arange(len(values))
    for v in np.unique(values):
        out[values == v] = out[values == v].mean()
    return out


def spearman(a, b):
    a, b = ranks(a), ranks(b)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None


def assess(params, row, skipped, exp):
    est = row["observation"]
    grid, items = replay.catalogue(params, row, skipped)
    base_axes = params["frozen"]["planner"]["axis_radii"]
    n = len(base_axes)
    nodes = candidates(params, est, exp["radii"], [*base_axes, *exp["extended_axes"]])
    require([g["radii"] for g in row["groups"]] == exp["radii"][:len(grid)], "Tier radii differ")
    for node in nodes:
        node.update(push(params, est, node["path"]) if node["path"] else dict(push_mm=None, reason=node["static"], s=0.0))
        item = items.get((node["tier"], node["axis"])) if node["axis"] < n else None
        if item:
            require(node["path"] is not None and node["path"]["entry"] == grid[node["tier"]][node["axis"]]
                    == item["attempts"][0]["path"]["entry"], "Entry differs from the recorded search")
            # The probe is the first part of the recorded nominal preview, so they must agree on insertion.
            stopped = all(a["reason"].split(":")[-1] in INSERTION for a in item["attempts"])
            require(stopped == (node["push_mm"] is None), "Probe and recorded insertion disagree")
            node.update(score=list(item["score"]), accepted=item["accepted"], cost=item["cost"]["early"])
    known = [v for v in nodes if "score" in v and v["push_mm"] is not None]
    levels = sorted({tuple(v["score"]) for v in known})
    first = [v for v in nodes if v["axis"] < n and v["push_mm"] is not None]
    order = [(v["tier"], v["axis"]) for v in sorted(first, key=lambda v: (v["push_mm"], v["tier"], v["axis"]))]
    every = [(t, a) for t in range(len(grid)) for a in range(n)]
    runs = dict(recorded=replay.replay(grid, items, lambda v: replay.in_order(every, v)),
                progress=replay.replay(grid, items, lambda v: replay.by_progress(len(grid), n, v)))
    accepted = [(v["tier"], v["axis"]) for v in known if v["accepted"]]
    if accepted:
        require(len(accepted) == 1, "Several accepted entries")
        ahead = order[:order.index(accepted[0]) + 1]
        runs["push"] = dict(entries=len(ahead), unknown=[list(k) for k in ahead if k not in items],
                            early=1 + sum(items[k]["cost"]["early"] for k in ahead if k in items))
    return dict(nodes=[{k: v for k, v in node.items() if k != "path"} for node in nodes],
                spearman=spearman([-v["push_mm"] for v in known], [levels.index(tuple(v["score"])) for v in known]),
                known=len(known), accepted=accepted[0] if accepted else None,
                orders={k: {f: v[f] for f in ("entries", "unknown", "early")} for k, v in runs.items()},
                probe_s=sum(v["s"] for v in nodes if v["axis"] < n))


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), Path(replay.__file__), Path(plan.__file__), Path(staged.__file__), ROOT / "research/handoff.json"]
    m100, r100 = verified_result(exp["predecessor"], files)
    _, r90 = verified_result(exp["cup_minus"], files)
    _, r91 = verified_result(exp["others"], files)
    _, r94 = verified_result(exp["prediction"], files)
    _, r63 = verified_result(exp["origin"], files)
    params = {k: v for k, v in m100["execution"]["parameters"].items() if k not in ("experiment", "trial")}
    old = {"cup_minus": r90["rows"]["cup_minus"], **{k: v["plan"] for k, v in r91["rows"].items()}}
    rows = {k: (v, r94["rows"][k]["extended"]["skipped"]) for k, v in old.items()}
    rows.update({k: (r100["rows"][k + ":recorded"], []) for k in r100["scenes"]})
    require(len(rows) == 8 and exp["origin_yaw"] == 105, "Scene set changed")
    summary = dict(unfinished=["origin", *rows], rows={})
    log = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        log.parent.mkdir(parents=True)

        def save(tag, row):
            with log.open("a", encoding="utf8", newline="\n") as stream:
                print(json.dumps(dict(tag=tag, row=row), allow_nan=False), file=stream)
            summary["unfinished"].remove(tag)

        try:
            base = r63["baseline"]
            est, start = base["observation"], None
            checks = []
            for attempt, seen in zip([a for a in base["attempts"] if a.get("path")], r63["diagnosis"], strict=True):
                require(attempt["path"]["entry"] == seen["entry"], "063 order")
                got = push(params, est, attempt["path"])
                checks.append(dict(probe_mm=got["push_mm"], published_mm=seen["grip"]["before_close_mm"]))
            require(all(abs(c["probe_mm"] - c["published_mm"]) < exp["origin_tolerance_mm"] for c in checks), "063 not reproduced")
            summary["origin"] = checks
            save("origin", checks)
            for name, (row, skipped) in rows.items():
                out = summary["rows"][name] = assess(params, row, skipped, exp)
                save(name, out)
                print(name, "rho", out["spearman"], "accepted", out["accepted"], out["orders"], f"{out['probe_s']:.1f}s", flush=True)
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
            print(summary["error"], flush=True)
        if log.exists():
            rec.add_artifact(log)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "063 values reproduced, probe agrees with recorded insertions, eight scenes ranked.",
                   note="Deterministic simulation, null seed. Ranking only, nothing accepted or executed. Pending review.")
    if not passed:
        raise SystemExit("Preserve evidence. Do not repeat this ID.")
