"""Resume the same observation's distance search after 084 exhausted its preferred group."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from research.protocols import mug_dual_route as dual
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_resume_entries import single
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def remaining(scans, chosen):
    return [s for s in scans if s["count"] and s["radii"] != chosen["radii"]]


def groups(prev, selection, est):
    plan = dual.guard.plan
    planner = prev["frozen"]["planner"]
    base = prev["task"]
    styles = prev["mug"]["fixture"]
    task, model, _ = plan.scene(base, est, "body", plan.fixture_for(styles, est, "body"),
                                est["tray"]["center_xy_m"])
    scans = selection["scans"]
    yield from remaining(scans, selection["selected"])
    step = planner["tangent_radii"][0] / prev["experiment"]["tiers"]
    distance = scans[-1]["radii"] - step
    require(distance > 0 and len(planner["axis_radii"]) <= planner["budget"], "Distance budget")
    settings = dict(planner, tangent_radii=[distance])
    sites = list(plan.entries(task, est["heading_deg"], settings))
    mask = [plan.witness(model, task, site) is not None for site in sites]
    yield dict(radii=distance, sites=sites, reachable=mask, count=sum(mask))


def assess(prev, case, reference, prior, row):
    guard = dual.guard

    def continue_search(params, command, result):
        before = result["control"]["before"]
        estimate = before["adaptive"]["observation"]
        selection = before["selection"]
        require(dual.controls.plain(selection) == prior["selection"] and estimate == prior["observation"], "084 scene or scan drift")
        require(prior["decision"] == "refused" and "actual" not in prior, "Expected no prior lift")
        tried = {tuple(a["path"]["entry"]) for a in prior["attempts"]}
        require(tried == set(map(tuple, selection["selected"]["sites"])), "Unfinished preferred group")
        require(dual.controls.plain(row["attempts"]) == prior["attempts"][:len(row["attempts"])] and
                dual.controls.plain(row["checks"]) == prior["checks"][:len(row["checks"])], "084 initial checks changed")
        row.update(preferred=selection, groups=[], prefix=len(row["checks"]))
        planner = params["frozen"]["planner"]
        for scan in groups(params, selection, estimate):
            row["selection"] = dict(selected=scan)
            log = dict(scan=scan, visited=[])
            row["groups"].append(log)
            print(command[0], "distance", scan["radii"], scan["count"], flush=True)
            for j, site in enumerate(scan["sites"]):
                if not scan["reachable"][j]:
                    continue
                require(tuple(site) not in tried, "Repeated entry")
                tried.add(tuple(site))
                log["visited"].append(j+1)
                one = dict(planner, tangent_radii=[scan["radii"]], axis_radii=[planner["axis_radii"][j]])
                variant = dict(params, frozen=dict(params["frozen"], planner=one))
                slot = dict(strategy="choose_distance", selection=dict(selected=dict(sites=[site], radii=scan["radii"])))
                with patch.object(guard, "recover", single):
                    guard.guarded(variant, command, slot, None)
                current = slot["adaptive"]
                require(current["observation"] == estimate and
                        [n["site"] for n in current["screen"]["entries"]] == [site], "Entry drift")
                if dual.needs_exit(slot):
                    with patch.object(guard, "recover", dual.change_exit):
                        guard.guarded(variant, command, dict(before=slot), None)
                print(command[0], "entry", j+1, "refused", flush=True)
        result["decision"] = "refused"

    with patch.object(dual, "resume", continue_search):
        dual.assess(prev, case, reference, row)
    require(row.get("groups"), "No continuation")
    if row["decision"] == "refused":
        if any(c["return"] for c in prior["checks"] + row["checks"]):
            row["feedback"] = ("能把杯子放进托盘的方案仍有放回桌面时受阻的风险。"
                               "换过入口距离后仍没有找到两项都通过的方案，未启动搬运。请调整杯把朝向后重新观察。")
        elif case[-1]:
            row["feedback"] = "只考虑盘心，未改落点。更换入口距离后仍未找到符合要求的完整路线，未启动搬运。请调整杯把朝向后重新观察。"


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, prior = verified_result(exp["predecessor"], files)
    search, _ = verified_result(exp["search"], files)
    _, old = verified_result(exp["reference"], files)
    params = search["execution"]["parameters"]
    prev = dict(params, experiment=params["frozen_strategy"])
    require(exp["extra_tiers"] == 1, "Budget changed")
    cases = exp["cases"]
    require(cases == params["experiment"]["cases"][:2], "Command or scene drift")
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    summary = dict(unfinished=[c[0] for c in cases], rows={})
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            for case in cases:
                tag = case[0]
                row = summary["rows"][tag] = {}
                assess(prev, case, old["combined"], prior["rows"][tag], row)
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=tag, row=row), ensure_ascii=False, allow_nan=False), file=stream)
                summary["unfinished"].remove(tag)
                print(tag, row["decision"], flush=True)
            rec.add_metric("landed_with_return", int(summary["rows"]["combined"]["decision"] == "landed"), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Check the 084 continuation, delivery and matching retreat or refusal.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
