"""Bounded, observation-only entry search for the simulated body grasp."""
import math
from unittest.mock import patch

import mujoco
import numpy as np

from first_robots import grasping, mug, tray
from first_robots.reachability import analyze_horizontal_side_pose
from research.protocols.mug_gated_regrid import STOP, outcome, scene
from research.protocols.mug_held_prediction import fixture_for
from research.protocols.mug_revision import require


def entries(task, heading, settings):
    """Use the observed handle axis and its tangent toward the base."""
    goal = np.asarray(task["grasp_site_world_m"])
    theta = math.radians(heading)
    axis = np.array([math.cos(theta), math.sin(theta)])
    tangent = np.array([-axis[1], axis[0]])
    if tangent @ goal[:2] > 0:
        tangent *= -1
    radius = task["cylinder"]["radius_m"]
    for dz in settings["dz_mm"]:
        for offset in settings["axis_radii"]:
            for distance in settings["tangent_radii"]:
                xy = goal[:2] + radius * (distance * tangent + offset * axis)
                yield [*xy.tolist(), float(goal[2] + dz / 1000)]


def witness(model, task, site):
    result = analyze_horizontal_side_pose(model, site, task["side_pose_ik"], task["initial_qpos_rad"][5])
    require(result["status"] != "unresolved", result["reason"])
    return np.asarray(result["candidates"][0]["qpos_rad"]) if result["candidates"] else None


def screen(model, data, start, end, samples, *, entering=False):
    for i, fraction in enumerate(np.linspace(0, 1, samples)):
        data.qpos[:6] = start + fraction * (end - start)
        mujoco.mj_forward(model, data)
        require(np.isfinite(data.qacc).all() and not any(w.number for w in data.warning), "Invalid edge")
        contact = mug.contacts(model, data, "body")
        if contact["forbidden_penetrations"]:
            return dict(index=i, pair=contact["forbidden_penetrations"][0])
        if not entering and contact["mug_contact"]:
            return dict(index=i, early=contact["mug_contact"])
    return None


def paths(task, model, data, heading, settings, log):
    """Static rejection only. A clear path always needs a fresh full physics preview."""
    motion = task["motion"]
    samples = motion["path_check_samples"]
    duration = task["fixture_settle_s"] + motion["hold_s"]
    mujoco.mj_step(model, data, nstep=math.ceil(duration / model.opt.timestep))
    require(not any(w.number for w in data.warning) and np.isfinite(data.qpos).all(), "Invalid settle")
    start = data.qpos[:6].copy()
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    target = witness(model, task, task["grasp_site_world_m"])
    require(target is not None, "Missing original grasp solution")
    high = task["pregrasp_site_world_m"]
    radius = task["cylinder"]["radius_m"]
    log.update(start=data.qpos.tolist(), goal=target.tolist(), entries=[], bridges=[])
    bridges = []
    for dx, dy in settings["bridge_radii"]:
        site = [high[0] + radius * dx, high[1] + radius * dy, high[2]]
        q = witness(model, task, site)
        hit = "unreachable" if q is None else screen(model, scratch, start, q, samples)
        log["bridges"].append(dict(site=site, blocked=hit))
        if hit is None:
            bridges.append((site, q))
    for site in entries(task, heading, settings):
        q = witness(model, task, site)
        row = dict(site=site, reachable=q is not None)
        log["entries"].append(row)
        if q is None:
            continue
        row["to_grasp"] = screen(model, scratch, q, target, samples, entering=True)
        if row["to_grasp"]:
            continue
        row["to_entry"] = []
        sources = bridges if settings.get("via_only") else [(None, start), *bridges]
        for via, origin in sources:
            hit = screen(model, scratch, origin, q, samples)
            row["to_entry"].append(dict(via=via, blocked=hit))
            if hit is None:
                yield dict(entry=site, via=via)
                break


def rollout(base, styles, est, path, physical=None):
    fixture = fixture_for(styles, est, "body")
    if "destination" in path:
        fixture["destination_xy_m"] = path["destination"]
    tray = est["tray"]["center_xy_m"] if physical is None else physical[2]
    pose = None if physical is None else physical[:2]
    task, model, data = scene(base, est, "body", fixture, tray, pose)
    task["pregrasp_site_world_m"] = path["entry"]
    sequence = grasping.PICK_PLACE_PHASES
    if path["via"] is not None:
        task["via_site_world_m"] = path["via"]
        sequence = (("via", "via_site_world_m", False),) + sequence
    if "withdraw" in path:
        require(sequence[-1][0] == "retreat", "Missing original retreat")
        extra = (("withdraw", "withdraw_site_world_m", False), ("clear", "clear_site_world_m", False))
        for phase, name, _ in extra:
            task[name] = path[phase]
        sequence = sequence[:-1] + extra + sequence[-1:]
    # Isolated single-process experiment. Add open-jaw phases, never replace checks.
    with patch.object(grasping, "PICK_PLACE_PHASES", sequence):
        report, trace = grasping._simulate_scene(model, data, task, lambda m, d: mug.contacts(m, d, "body"))
    require(task["held_check"] and report["reason"].split(":")[0] not in STOP, report["reason"])
    result = outcome(task, report, trace, "body")
    phases = report["phase_checkpoints"]
    for phase in phases:
        prediction = phase.get("held_prediction")
        if prediction:
            require(prediction["event"] not in STOP, prediction["event"])
    require(all(v["qpos_rad"][4] == task["side_pose_ik"]["wrist_roll_rad"]
                for v in report["side_pose_solutions"].values()), "Wrist changed")
    result.update(part="body", path=path, checkpoints=phases,
                  sites={k: v for k, v in task.items() if k.endswith("_site_world_m")},
                  solved=report["side_pose_solutions"], reached=[p["phase"] for p in phases if "contacts" in p])
    if physical is not None and "withdraw" in path and trace:
        indices = np.unique(np.r_[np.arange(0, len(trace["phase"]), 10), len(trace["phase"]) - 1])
        result["frames"] = {key: trace[key][indices].tolist() for key in ("time_s", "phase", "qpos")}
    if not result["landed"]:
        result["error_mm"] = None
    return result


def feedback(row):
    if "execution" in row:
        if row["execution"]["landed"]:
            return "已避开杯把，夹住杯身放进托盘。夹爪已撤回，确认托盘承重。"
        return "预演通过，但仿真执行未通过验收。已停止，请先核对杯子和夹爪的位置。"
    attempts = row["attempts"]
    if not attempts:
        nodes = row["screen"]["entries"]
        if not any(n["reachable"] for n in nodes):
            why = "候选入口都超出当前水平姿态可达范围"
        elif not any(n.get("reachable") and n["to_grasp"] is None for n in nodes):
            why = "从可达入口进入抓点的路线均受阻"
        else:
            why = "找到了通向抓点的入口，但从初始位置到入口的路线受阻"
    else:
        # Explain the furthest demonstrated phase, including predicted (not observed) contact.
        failed = max(attempts, key=lambda t: len(t.get("reached", [])))
        stage = failed["reason"].split(":")[-1]
        label = {"via": "靠近杯子", "pregrasp": "到达入口", "descend": "进入抓点",
                 "close": "夹稳杯身", "lift": "抬起杯子", "transfer": "转运", "lower": "放下",
                 "withdraw": "侧向退出", "clear": "抬高夹爪", "release": "松爪", "retreat": "撤回夹爪"}.get(stage, "完成落盘验收")
        why = f"进展最远的路线在预演中未能安全{label}"
        prediction = (failed.get("checkpoints") or [{}])[-1].get("held_prediction")
        if prediction:
            pairs = prediction["blocking_contacts"]
            if any(str(a).startswith("handle_") and str(b).startswith("tray_") for a, b, _ in pairs):
                reached = "预演已夹住杯身并抬起。" if "lift" in failed["reached"] else ""
                why = (f"{reached}在摩擦系数为原来 {prediction['friction']:g} 倍、杯重为原来 "
                       f"{prediction['mass']:g} 倍的仿真中，预测{label}时杯把会碰到托盘边缘")
        ties = [a for a in attempts if len(a.get("reached", [])) == len(failed.get("reached", []))]
        pairs = [(a["reason"], str(b)) for a in ties for f, b, _ in a["blocking"]
                 if str(f).startswith("handle_")]
        direct = any(reason.endswith(":retreat") and not b.startswith("tray_") for reason, b in pairs)
        lateral = any(reason.endswith(":withdraw") and b.startswith("tray_") for reason, b in pairs)
        if direct and lateral:
            why = "预演中杯子已放到盘上，但直接抬爪会碰杯把，侧向退出时杯把会碰盘壁"
        elif lateral:
            why += "，杯把会碰盘壁"
        elif pairs and not any(b.startswith("tray_") for _, b in pairs):
            why += "，夹爪路径与杯把干涉"
    return f"{why}。本次搜索未找到通过全程检查的夹身路线，未启动搬运。请调整杯把朝向后重新观察。"


def search(base, exp, styles, est, physical, row, *, replay=None, control_only=False):
    settings = exp["planner"]
    task, model, data = scene(base, est, "body", fixture_for(styles, est, "body"), est["tray"]["center_xy_m"])
    row.update(attempts=[], screen={}, stop="exhausted")
    original = row["default"]["body"]["sites"]
    for path in paths(task, model, data, est["heading_deg"], settings, row["screen"]):
        test = rollout(base, styles, est, path)
        row["attempts"].append(test)
        expected = dict(original, pregrasp_site_world_m=path["entry"])
        if path["via"] is not None:
            expected["via_site_world_m"] = path["via"]
        require(test["sites"] == expected, "Changed target")
        if replay is not None:
            require(test == replay, "First route differs from 055")
            row["replayed"] = True
            replay = None
        if test["accepted"] and test["landed"]:
            require(not control_only, "Unexpected successful control")
            row["stop"] = "selected"
            result = row["execution"] = rollout(base, styles, est, path, physical)
            require(result["sites"] == expected, "Changed plan")
            break
        if "release" in test["reached"]:
            row["stop"] = "inspect_exit"
            break
        if len(row["attempts"]) == settings["budget"]:
            row["stop"] = "preview_limit"
            break
    require(replay is None, "055 control missing")
    row["feedback"] = feedback(row)
    if "execution" not in row:
        return "no_plan"
    return "recovered" if row["execution"]["landed"] else "execution_failed"


def exits(task, heading, settings):
    """Rotate the local entry offsets with the predicted gripper turn at placement."""
    turn = task["heading_compensation"]
    require(turn["applied"], "No placement heading")
    angle = math.radians(turn["place_heading_deg"] - turn["grasp_heading_deg"])
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    for entry in entries(task, heading, settings):
        delta = np.subtract(entry[:2], task["grasp_site_world_m"][:2])
        xy = task["place_site_world_m"][:2] + rotation @ delta
        yield dict(withdraw=[*xy.tolist(), task["place_site_world_m"][2]],
                   clear=[*xy.tolist(), task["transfer_site_world_m"][2]])


def search_exit(base, exp, styles, est, physical, row, *, replay, control_only=False):
    """Reconstruct the entry from observation. Prior evidence is only a consistency check."""
    status = search(base, exp, styles, est, None, row, replay=replay[0], control_only=True)
    require(status == "no_plan" and row["attempts"] == replay and row["stop"] == "inspect_exit",
            "056 control changed")
    row["control_feedback"] = row["feedback"]
    control = row["attempts"][-1]
    task, model, _ = scene(base, est, "body", fixture_for(styles, est, "body"), est["tray"]["center_xy_m"])
    row.update(exit_checks=[], stop="exit_exhausted")
    for sites in exits(task, est["heading_deg"], exp["exit"]):
        unavailable = [k for k, site in sites.items() if witness(model, task, site) is None]
        row["exit_checks"].append(dict(sites=sites, unavailable=unavailable))
        if unavailable:
            continue
        path = dict(control["path"], **sites)
        test = rollout(base, styles, est, path)
        row["attempts"].append(test)
        expected = dict(control["sites"], **{k + "_site_world_m": v for k, v in sites.items()})
        require(test["sites"] == expected and test["checkpoints"][:len(control["reached"])] ==
                control["checkpoints"][:-1], "Motion changed through release")
        if test["landed"]:
            require(not control_only, "Unexpected successful withdrawal control")
            row["stop"] = "selected"
            result = row["execution"] = rollout(base, styles, est, path, physical)
            require(result["sites"] == expected, "Changed execution goals")
            break
    row["feedback"] = feedback(row)
    if "execution" not in row:
        return "no_plan"
    return "recovered" if row["execution"]["landed"] else "execution_failed"


def observed_bed(pairs, est):
    """Same tray-interior and object exclusion as tray.locate, without shifting the rim."""
    from first_robots.mug_vision import _mug_clouds

    _, clouds, _, _ = _mug_clouds(pairs, True)
    radius = np.hypot(mug.HANDLE_OFFSET + mug.HANDLE_HALF_SIZE[0], mug.HANDLE_HALF_SIZE[1])
    center = np.array(est["tray"]["center_xy_m"])
    return [p[(p[:, 2] < 2 * tray.TOP) & (np.linalg.norm(p[:, :2] - est["center_xy_m"], axis=1) > radius)
              & np.all(np.abs(p[:, :2] - center) < tray.HALF - 2 * tray.WALL, axis=1)] for p in clouds]


def destinations(est, settings, checks):
    """Only a free landing in an empty tray. Validate the full disk at each new Y."""
    if settings["intent"] != "anywhere_in_empty_tray" or est["tray"]["tile"] is not None:
        return
    center = np.asarray(est["tray"]["center_xy_m"])
    space = tray.HALF - tray.WALL - mug.BASE_RADIUS
    for fraction in settings["away_from_y1"]:
        goal = center - [0, float(space[1] * fraction)]
        require(np.all(np.abs(goal - center) <= space), "Outside tray")
        row = dict(goal=goal.tolist(), visible=False)
        checks.append(row)
        try:
            x = tray._landings(est["bed_views"], goal, None, mug.BASE_RADIUS)
        except ValueError as exc:
            if "无法看清杯底" not in str(exc):
                raise
            row["reason"] = str(exc)
            continue
        require(x == [goal[0]], "Landing X changed")
        row["visible"] = True
        yield row["goal"]


def search_landing(base, exp, styles, est, physical, row, *, replay):
    status = search_exit(base, exp, styles, est, None, row, replay=replay[:2], control_only=True)
    require(status == "no_plan" and row["attempts"] == replay, "057 lateral withdrawal changed")
    original = row["attempts"][-1]
    require(original["blocking"][0][:2] == ["handle_grip", "tray_y1"], "Different obstruction")
    row.update(landing_checks=[], center_feedback=row["feedback"], stop="landings_exhausted")
    for goal in destinations(est, exp["landing"], row["landing_checks"]):
        fixture = fixture_for(styles, est, "body")
        fixture["destination_xy_m"] = goal
        task, model, _ = scene(base, est, "body", fixture, est["tray"]["center_xy_m"])
        sites = next(exits(task, est["heading_deg"], exp["exit"]))
        unavailable = [k for k, site in sites.items() if witness(model, task, site) is None]
        row["landing_checks"][-1]["unavailable"] = unavailable
        if unavailable:
            continue
        path = dict(original["path"], destination=goal, **sites)
        test = rollout(base, styles, est, path)
        row["attempts"].append(test)
        require(test["checkpoints"][:6] == original["checkpoints"][:6]
                and test["sites"]["place_site_world_m"] == task["place_site_world_m"],
                "Approach changed or destination not applied")
        if test["landed"]:
            row["stop"] = "selected"
            result = row["execution"] = rollout(base, styles, est, path, physical)
            require(result["sites"] == test["sites"], "Changed execution goals")
            break
    row["feedback"] = feedback(row)
    if "execution" not in row:
        return "no_plan"
    return "recovered" if row["execution"]["landed"] else "execution_failed"
