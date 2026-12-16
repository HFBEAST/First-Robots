"""Continuation of a verified simulated lift, using the saved MuJoCo state."""
from copy import copy, deepcopy
import re

import numpy as np

from . import grasping, mug

DIRECTIONS = {"前": (1, 0, 0), "后": (-1, 0, 0), "左": (0, 1, 0),
              "右": (0, -1, 0), "上": (0, 0, 1), "下": (0, 0, -1)}
UNITS = {"毫米": .001, "mm": .001, "厘米": .01, "公分": .01, "cm": .01, "米": 1., "m": 1.}
NUMERALS = dict(zip("一二三四五六七八九十两", [*range(1, 11), 2]))


def gripped(report, part):
    if not report["completed"] or report["reason"] != "held":
        return False
    checkpoints = {p["phase"]: p for p in report["phase_checkpoints"]}
    names = ("transfer",) if "transfer" in checkpoints else ("close", "lift")
    for name in names:
        phase = checkpoints[name]
        contacts = phase["contacts"]
        if (not contacts["mug_contact"] or not all(g.startswith(part + "_") for g in contacts["mug_contact"])
                or not all(contacts[k] > 0 for k in mug.JAW.values())):
            return False
        if name != "close" and (phase["cylinder_bottom_z_m"] <= 0 or contacts["floor_support_force_n"]
                                or contacts.get("tray_support_force_n")):
            return False
    return True


def instruction(text, infer, row, part, has_tray):
    """No generated coordinate or unit conversion is accepted from a language model."""
    directions = re.findall("[前后左右上下]", text)
    amounts = re.findall(r"([0-9]+(?:\.[0-9]+)?|[一二三四五六七八九十两])\s*(毫米|厘米|公分|米|mm|cm|m)", text.lower())
    if infer:
        raw = row["model"] = infer(text, dict(holding=part, tray_available=has_tray))
        action = raw["text"].strip() if raw["eos"] else "追问"
    elif text in ("放回原位", "放回去", "放回原处"):
        action = "放回"
    elif text in ("放进托盘", "放到托盘里", "放入托盘"):
        action = "托盘"
    elif re.fullmatch(r"(?:再)?[往向]?[前后左右上下](?:移|移动|抬|挪)?\s*(?:[0-9]+(?:\.[0-9]+)?|[一二三四五六七八九十两])\s*(?:毫米|厘米|公分|米|mm|cm|m)", text.lower()):
        action = "移动"
    else:
        action = "追问"
    if action == "取消":
        return action, None
    if re.search(r"别|不|禁止|暂停|停止|换抓|改抓|松手|松开|然后|同时", text):
        return "追问", None
    if action == "托盘" and "托盘" in text and not amounts:
        return action, None
    if action == "放回" and re.search("原位|原处|原来|放回|放回去", text) and "托盘" not in text and not amounts:
        return action, None
    if action == "移动" and len(directions) == len(amounts) == 1 and "托盘" not in text:
        amount, unit = amounts[0]
        # Reject truncated compound numerals, negative amounts and multiple distances.
        if re.findall(r"[0-9]+(?:\.[0-9]+)?|[一二三四五六七八九十两]+", text) != [amount] or re.search("[-−负]", text):
            return "追问", None
        meters = float(NUMERALS.get(amount, amount)) * UNITS[unit]
        if meters > 0 and np.isfinite(meters):
            return action, tuple(meters * axis for axis in DIRECTIONS[directions[0]])
    return "追问", None


def resume(data, task, fixture, plan, part, on_step=None):
    """Preview and execution both branch from the same frozen state, never from a respawn."""
    model, state = data.model, copy(data)
    base = deepcopy(task)
    segment = {"移动": "carry", "托盘": "place", "放回": "return"}[plan.zone]
    dest = plan.tray_xy_m if segment == "place" else plan.center_xy_m
    if segment == "place":
        base["tray_xy_m"] = plan.tray_xy_m
    fixture = dict(fixture, source_xy_m=plan.center_xy_m, destination_xy_m=dest,
                   heading_compensation=segment == "place")
    config = mug.configure(base, plan.yaw, part, fixture, model=model)
    if segment == "return" and part == "handle":
        # A handle grasp can sag as the arm moves. Aim the held base at the table.
        offset = state.site("gripperframe").xpos[2] - state.body("task_cylinder").xpos[2]
        config["place_site_world_m"][2] = float(offset + config["cylinder"]["half_height_m"])
    if plan.tray_xy_m is not None:
        config["tray_xy_m"] = plan.tray_xy_m
    if segment == "carry":
        config["transfer_site_world_m"] = (state.site("gripperframe").xpos + plan.displacement).tolist()
    start = state.body("task_cylinder").xpos.copy()
    report, trace = grasping._simulate_scene(model, state, config, lambda m, d: mug.contacts(m, d, part),
                                             segment=segment, on_step=on_step)
    if segment == "carry" and report["completed"]:
        delta = state.body("task_cylinder").xpos - start
        report["measured_delta_mm"] = (delta * 1000).tolist()
        if np.dot(delta, plan.displacement) <= 0:
            report.update(completed=False, reason="direction_not_achieved")
    return state, report, trace
