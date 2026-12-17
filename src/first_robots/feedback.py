"""Describe a bounded simulation report without dispatching or retrying actions."""
from __future__ import annotations


_PHASES = {
    "pregrasp": "接近圆柱", "descend": "下探抓取", "close": "闭合夹爪", "lift": "抬升",
    "transfer": "搬运", "lower": "下放", "release": "释放", "retreat": "撤离",
}
_CLARIFICATIONS = {
    "empty_instruction": "请说明要移动的物体和目的地。",
    "missing_object": "要移动哪个物体？",
    "unknown_object": "没有识别出要搬的物体。当前场景只支持圆柱，请确认物体名称。",
    "ambiguous_object": "这个名称对应多个物体，请指定唯一的目标。",
    "missing_destination": "要把圆柱放到哪里？当前支持 B 区。",
    "unknown_destination": "没有识别出目的地。你指的是 B 区吗？",
    "ambiguous_destination": "这个名称对应多个区域，请指定唯一的目的地。",
}
_FAILURES = {
    "phase_ik_failed": "在求解次数内没有找到符合要求的姿态",
    "no_opposed_jaw_contact": "未确认两侧夹爪同时接触圆柱",
    "object_not_lifted": "未确认圆柱离开支撑面",
    "forbidden_sampled_penetration": "预检路径存在不允许的碰撞",
    "forbidden_actual_penetration": "仿真检测到不允许的碰撞",
    "held_contact_predicted": "持物预测发现可能碰撞，已在动作前停止",
    "actual_joint_limit_violation": "仿真检测到关节越界",
    "nonfinite_simulation_state": "仿真状态数值异常",
    "simulator_warning": "仿真器发出警告",
}


def instruction_feedback(report: dict) -> dict:
    """Summarize the current cylinder-to-B skill, preserving the original reason."""
    reason = report["reason"]
    code, _, phase = reason.partition(":")
    stage = _PHASES.get(phase, phase)
    started = report.get("motion_started", False)
    invoked = report["controller_invoked"]
    if (report["completed"] and reason == "pick_place_completed" and started and invoked
            and report.get("region_b_contains_cylinder") and report.get("released_on_support")):
        status, message = "completed", "仿真搬运完成。圆柱已完整放入 B 区，夹爪已松开，圆柱由台面支撑。"
    elif not invoked:
        if code == "observation_failed":
            status, message = "observation_failed", "无法确认场景和双路深度观测。请检查场景版本和相机数据。"
        elif code in _CLARIFICATIONS:
            status, message = "needs_clarification", _CLARIFICATIONS[code]
        elif code == "instruction_budget_exceeded":
            status, message = "rejected", "指令过长，请缩短为一条明确的搬运指令。"
        else:
            status, message = "rejected", "当前只支持单条明确的圆柱搬运指令，无法按这句话执行。"
    elif code == "endpoint_preflight_blocked":
        status, message = "blocked", f"按当前水平侧抓方式，“{stage}”阶段的目标姿态超出模型可达范围。"
        query = report["preflight"]["queries"][-1]["query"]
        for branch in query["branches"]:
            exclusions = branch.get("excluded_joints", [])
            if len(exclusions) == 1 and exclusions[0]["joint"] == "wrist_flex":
                message += "其中一组姿态要求腕关节俯仰角超出限位。"
                break
        message += "其他抓法需要另行验证。"
    elif code == "endpoint_preflight_unresolved":
        status, message = "unresolved", f"预检无法确定“{stage}”阶段的姿态是否可达，请复核模型和目标。"
    elif code == "placement_postcondition_failed":
        missing = []
        if not report["region_b_contains_cylinder"]:
            missing.append("圆柱完整落在 B 区内")
        if not report["released_on_support"]:
            missing.append("夹爪松开且台面支撑圆柱")
        status, message = "execution_failed", "放置未通过复核。未确认" + "、".join(missing) + "。"
    else:
        label = f"“{stage}”阶段" if phase else "任务"
        status, message = "execution_failed", label + _FAILURES.get(code, "未通过执行检查") + "。"
    if not started:
        message += "未启动搬运动作。"
    elif status != "completed":
        message += "仿真已停止，请先核对物体和夹爪状态。"
    feedback = {"mode": "simulation", "status": status, "message": message, "reason": reason,
                "controller_invoked": invoked, "motion_started": started, "completed": status == "completed"}
    if "detail" in report:
        feedback["detail"] = report["detail"]
    return feedback
