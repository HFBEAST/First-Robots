"""One observation, one bounded search. No run IDs, past results or physical pose in the selector."""
from collections import Counter
from copy import deepcopy
import json
import math
from time import perf_counter, process_time
from unittest.mock import patch

from research.protocols import mug_approach as plan
from research.protocols import mug_dual_route as dual
from research.protocols import mug_staged_controls as controls
from research.protocols import mug_transfer_check as transfer
from research.protocols.mug_entry_limits import choose_distance
from research.protocols.mug_more_distances import groups
from research.protocols.mug_pixel_recovery import check_path
from research.protocols.mug_revision import require


class Previews:
    """Private to a single call with a fixed command, camera snapshot, model and grasp."""
    def __init__(self, enabled):
        self.enabled = enabled
        self.cache = {}
        self.calls = Counter()
        self.hits = Counter()

    def get(self, kind, inputs, simulate):
        self.calls[kind] += 1
        if not self.enabled:
            return simulate()
        key = (kind, json.dumps(inputs, sort_keys=True, allow_nan=False))
        if key in self.cache:
            self.hits[kind] += 1
            return deepcopy(self.cache[key])
        value = simulate()
        self.cache[key] = deepcopy(value)
        return value


def search(params, pairs, text, row, reuse=True):
    """Build the plan only. Ground truth is unavailable here."""
    base, styles = params["task"], params["mug"]["fixture"]
    frozen = params["frozen"]
    rule = transfer.intent(text)
    row.update(text=text, attempts=[], checks=[], groups=[])
    if rule is None:
        row.update(decision="clarify", feedback="请明确抓取部位和是否必须放在盘心，未启动搬运。")
        return
    part, strict = rule
    cameras = [c for _, _, c in pairs]
    require(len(cameras) == 2 and cameras[0].frame_id != cameras[1].frame_id, "Missing view")
    est = transfer.estimate_handle_heading(pairs, with_tray=True)
    require(est["tray"]["landing_x_m"] == [est["tray"]["center_xy_m"][0]], "Tray binding")
    row.update(observation=deepcopy(est), part=part, center=strict)
    est["bed_views"] = plan.observed_bed(pairs, est)
    memo = Previews(reuse)
    row.update(calls=memo.calls, hits=memo.hits)
    trial, rollout = transfer.trial, plan.rollout

    def direct(b, s, e, grasp):
        require(b is base and s is styles and e is est and part == grasp, "Binding changed")
        return memo.get("default", part, lambda: trial(b, s, e, grasp))

    def candidate(b, s, e, path):
        require(b is base and s is styles and e is est and part == "body", "Binding changed")
        require(not strict or "destination" not in path, "Center relaxed")
        test = memo.get("nominal", path, lambda: rollout(base, styles, est, path))
        require(test["part"] == part and test["site_m"][2] == styles[part]["z_m"], "Grasp drift")
        row["attempts"].append(dict(path=path, reason=test["reason"], blocking=test["blocking"][:1]))
        if not test["landed"]:
            return test
        record = {"path": path, "delivery": [], "return": []}
        row["checks"].append(record)
        samples = []

        def probe(b, s, e, p, pose):
            return memo.get("delivery", [p, pose], lambda: rollout(b, s, e, p, pose))

        passed = check_path(probe, base, styles, est, path, cameras, samples)
        record["delivery"] = [{k: v for k, v in p.items() if k != "checkpoints"} for p in samples]
        if passed:
            poses = [None] + [(p["center"], est["heading_deg"], est["tray"]["center_xy_m"]) for p in samples]
            for pose in poses:
                # The retreat replaces the destination, withdrawal and clear sites. Only entry/via remain.
                back = memo.get("return", [path["entry"], path["via"], pose],
                                lambda: dual.retreat(base, styles, est, path, pose)[0])
                record["return"].append(back)
                if not back["placed"]:
                    break
        if dual.qualified(record):
            return test
        return dict(test, accepted=False, landed=False, reason="position_probe_rejected")

    def try_group(scan, indices):
        planner = frozen["planner"]
        axis = planner["axis_radii"]
        local = dict(planner, tangent_radii=[scan["radii"]], axis_radii=[axis[j] for j in indices])
        config = dict(frozen, planner=local)
        for reverse in (False, True):
            trial_row = {}
            with patch.object(transfer, "trial", direct), patch.object(plan, "rollout", candidate):
                transfer.decide(base, styles, est, config, text, trial_row)
            tests = trial_row["attempts"]
            require(not tests[0]["landed"], "Direct lift outside side-entry contract")
            entries = trial_row["screen"]["entries"]
            require([e["site"] for e in entries] == [scan["sites"][j] for j in indices[:len(entries)]],
                    "Entry order changed")
            if trial_row["decision"] == "execute":
                path = tests[-1]["path"]
                require(dual.qualified(row["checks"][-1]) and path == row["checks"][-1]["path"], "Gate drift")
                row.update(decision="ready", path=path, entry_number=scan["sites"].index(path["entry"])+1,
                           distance_radii=scan["radii"], reverse=reverse)
                return len(entries)
            if trial_row["decision"] == "clarify":
                row.update(decision="clarify", feedback=trial_row["feedback"])
                return len(entries)
            released = next((a for a in tests if "release" in a.get("reached", [])), None)
            if reverse or released is None or not any(a["reason"].endswith(":withdraw") and a["blocking"]
                                                       for a in tests):
                return len(entries)
            j = scan["sites"].index(released["path"]["entry"])
            config["exit"] = dict(frozen["exit"], tangent_radii=[scan["radii"]], axis_radii=[axis[j]])

    initial = direct(base, styles, est, part)
    row["direct"] = dict(part=part, reason=initial["reason"], landed=initial["landed"])
    if part != "body" or initial["landed"]:
        reason = "已禁止抓杯身。" if part == "handle" else ""
        why = ("直接抓取尚未验证放回路线" if initial["landed"] else
               "夹杯把时" + transfer.preview_explanation(initial["reason"]))
        row.update(decision="refused", feedback=reason + why + "，未启动搬运。请调整杯把朝向后重新观察。")
        return
    task, model, _ = plan.scene(base, est, part, plan.fixture_for(styles, est, part), est["tray"]["center_xy_m"])
    selection = choose_distance(model, task, est["heading_deg"], frozen["planner"], params["frozen_strategy"]["tiers"])
    row["selection"] = selection
    if selection["selected"]:
        def scans():
            yield selection["selected"]
            yield from groups(dict(params, experiment=params["frozen_strategy"]), selection, est)

        for number, scan in enumerate(scans()):
            n = len(scan["sites"])
            start = try_group(scan, list(range(n))) if number == 0 else 0
            print(text, "tier", scan["radii"], "reuse", reuse, "previews", len(row["attempts"]), flush=True)
            row["groups"].append(dict(radii=scan["radii"], count=scan["count"], prefix=start))
            for j in range(start, n):
                if "decision" in row:
                    return
                if number == 0 or scan["reachable"][j]:
                    try_group(scan, [j])
            if "decision" in row:
                return
    if any(c["return"] for c in row["checks"]):
        note = "有路线通过搬运检查，但放回桌面仍有受阻风险。"
    elif row["checks"]:
        note = "杯心位置稍有偏差时，已试路线均未通过完整搬运检查。"
    else:
        note = "已试的入口没有找到可完成搬运的路线。"
    row.update(decision="refused", feedback=("只考虑盘心，未改落点。" if strict else "") + note +
               "未启动搬运。请调整杯把朝向后重新观察。")


def plan_once(params, physical, text, row, reuse=True):
    """The virtual rig alone receives the fixture pose. Timing ends before independent execution."""
    xy, yaw, tray = physical
    wall, cpu = perf_counter(), process_time()
    pairs = transfer.capture_mug_depth(dict(deepcopy(params["task"]), tray_xy_m=tray), xy, yaw)
    search(params, pairs, text, row, reuse)
    row["timing"] = dict(wall_s=perf_counter()-wall, cpu_s=process_time()-cpu)
    return [c for _, _, c in pairs]


def execute(params, physical, cameras, row):
    if row["decision"] != "ready":
        require("未启动" in row["feedback"], "Unclear stop")
        return
    base, styles = params["task"], params["mug"]["fixture"]
    est, path = row["observation"], row["path"]
    require(row["part"] == "body" and path == row["checks"][-1]["path"] and dual.qualified(row["checks"][-1])
            and not any(dual.qualified(c) for c in row["checks"][:-1]), "Not the first qualified path")
    actual = row["actual"] = {}
    controls.split(base, styles, est, path, cameras, physical, actual)
    row.update(decision=actual["decision"], feedback=actual["feedback"])
    require(actual["decision"] in ("landed", "put_back"), "Unexpected execution outcome")
    if actual["decision"] == "landed":
        final = actual["execution"]["final_xy_m"]
        row["center_error_mm"] = 1000 * math.dist(final, physical[2])
        require(not row["center"] or row["center_error_mm"] == 0, "Strict center missed")
        # Independent counterfactual run from a fresh initial scene. Require an identical lift.
        cancel, trace = dual.retreat(base, styles, est, path, physical, actual["lift_frames"])
        row["cancel"] = cancel
        require(cancel["placed"] and cancel["final_xy_m"] == actual["actual_back"]["final_xy_m"], "Return drift")
        cancel.update(frames=controls.frames(trace), error_mm=1000 * math.dist(cancel["final_xy_m"], physical[0]))
