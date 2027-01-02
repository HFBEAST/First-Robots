"""What the arm intends to do with the mug it saw, in one answer: take it like this, pull it closer first, or ask a person and for what.

The choosing is in gentle.py: from outside, level, softly (PD-20261231-41), and in suit.py: how hard to squeeze and how quickly to go, by what was
said of the mug and by its weight (PD-20270101-44). This puts it in order and into words. A person is asked only when
the arm found nothing itself, and then only for what is needed: the handle stays as it is unless turning it is what helps.
"""
import math

import numpy as np

from first_robots import mug
from research.protocols import cup_types as ct
from research.protocols import gentle
from research.protocols import mug_moves as mm
from research.protocols import outcome_check as oc
from research.protocols import pull_closer as pc
from research.protocols import real_mug_chain as chain
from research.protocols import rim_grasp as rg
from research.protocols import steel
from research.protocols import suit

NEAREST, FREE = 270., 30.                    # mm from the arm's axis, mm to the left of its middle: places a person is asked to use
WHY = dict(tray="杯子站在托盘的位置上", far="离得太远，手臂够不着", near="离手臂太近", handle="试过的抓法都没有把握", behind="把手在杯子背后，够不到，也没有把握把它转过来")
WHY["no way"] = "把手现在的方向提不了，推的话，杯子会跑到手臂够不到的地方"
WHY.update(tray="放托盘的地方要空出来", things="桌上有东西挡着", mug="杯子在这儿，自己拿不了")
WHY["long"] = "自己试了几次，还没有到好提的位置"


def plan(pose, each=map, told="", cup="small", left=None, heavy=False):
    """dict(go, kind, way, suit, tried, why, target). told: "", "empty", "full" or "hot", as in suit.py. `each` may be a process pool's map: same answer, sooner. left: goes
    that the big mug has left. heavy: it was put back once, because it was too heavy for so far away."""
    if cup == "steel":
        return plan_steel(pose, each, told, left or steel.GOES, heavy)
    tray = ct.gap_mm(oc.SMALL, *pose) <= 2
    way, how = (None if tray else suit.choose(pose, told, each)) or (None, None)
    if way:
        return dict(go=True, kind="take", way=way, suit=how, tried=len(gentle.WAYS), why="", target=None)
    first = None if tray else gentle.choose_drag(pose, each)
    if first:
        return dict(go=True, kind="pull", way=first, tried=len(gentle.WAYS) + len(gentle.DRAGS), why="", target=None)
    why = "tray" if tray else "far" if pc.away(pose) > pc.REACHED else "near" if pc.away(pose) < NEAREST else "handle"
    target = next((t for t in targets(pose) if gentle.choose(t, each)), None)
    return dict(go=False, kind="ask", way=None, tried=len(gentle.WAYS) + len(gentle.DRAGS), why=why, target=target)


def plan_steel(pose, each, told, left, heavy):
    """The same for the big steel mug (steel.py): kind "take", "haul" or "push", or ask."""
    tray = steel.beside_tray(pose) <= 2
    move, way, how = (None, "tray", None) if tray else steel.choose(pose, told, each, left, heavy)
    tried = len(steel.HOOKS) + len(steel.FROM_RIGHT) + len(mm.pushes())
    if move:
        return dict(go=True, kind="take" if move == "lift" else move, way=way, suit=how, tried=tried, why="", target=None)
    return dict(go=False, kind="ask", way=None, tried=tried, why=way, target=steel.ask(pose, way, told, each))


def targets(pose):
    """Places to ask for, the smallest change first."""
    a, r = math.atan2(pose[1], pose[0] - pc.BASE), min(max(pc.away(pose), NEAREST + 20), pc.TO + 20)
    x, y = pc.BASE + r * math.cos(a), max(r * math.sin(a), FREE)
    if math.hypot(x - pose[0], y - pose[1]) >= 10:
        yield x, y, pose[2]
    for turn in (60, -60, 120, -120):
        yield x, y, pose[2] + turn
    yield chain.MIDDLE


def pinch(pose, way):
    """The places that are held, on both sides of the mug or on the handle, in the arm's frame, mm."""
    if way["kind"] == "roll":                                  # a push
        x, y = steel.touches_at(pose, way)
        return [(x, y, way["z"])]
    if way["kind"] in ("bar", "hook"):
        a = math.radians(pose[2])
        return [(pose[0] + 1000 * mug.HANDLE_OFFSET * math.cos(a), pose[1] + 1000 * mug.HANDLE_OFFSET * math.sin(a), way["z"])]
    a, r = rg.pan((pose[0] / 1000, pose[1] / 1000)) + np.pi / 2, 1000 * gentle.CUP.radius
    return [(pose[0] + s * r * math.cos(a), pose[1] + s * r * math.sin(a), way["z"]) for s in (1, -1)]


def words(pose, p):
    if p["kind"] == "take" and p["way"]["kind"] == "hook":
        return "自己选的提法：像人一样提把手。一根手指平着从把手里穿过去，托住上面那一横，手指不碰杯口。" + suit.before(p["suit"]) + "太重就放回桌上，告诉你为什么。预演时故意偏开 5 毫米、10°，换了轻重和滑涩，都没有倒，也没有洒。"
    if p["kind"] == "haul":
        nearer = (steel.polar(pose)[0] - steel.FAR) / 10
        return f"杯子离得远，里面有水的话手臂端不过去。先把一根手指穿过把手，杯底贴着桌面，直着拖近约 {nearer:.0f} 厘米，再看一眼，再提。"
    if p["kind"] == "push":
        away, left, by = mm.does(p["way"], pose)
        does = "，".join([f"往外约 {away / 10:.0f} 厘米"] * (away >= 15) + [f"往{'左' if left > 0 else '右'}约 {abs(left) / 10:.0f} 厘米"] * (abs(left) >= 15) + [f"把手跟着转约 {abs(by):.0f}°"] * (abs(by) >= 10))
        return f"把手现在的方向提不了。先用合拢的指尖抵住杯身下面推：{does}。不碰杯口。再看一眼，再决定下一步。"
    if p["kind"] == "take":
        how = "平着伸过去" if p["way"]["pitch"] < 5 else "从斜上方越过把手"
        return f"自己选的抓法：{how}，两指从外面夹住杯身，离桌面 {p['way']['z'] / 10:.1f} 厘米，手指不进杯口。" + suit.before(p["suit"]) + "预演时故意偏开 5 毫米、10°，换了轻重和滑涩，杯子都没有倒，也没有洒。"
    if p["kind"] == "pull":
        x, y, _ = pc.target(pose)
        how = "夹住把手" if p["way"]["kind"] == "bar" else "从外面夹住杯身"
        return f"太远，手臂伸直了端不动一杯水。先{how}，贴着桌面慢慢拖近约 {math.hypot(x - pose[0], y - pose[1]) / 10:.0f} 厘米，重新看一眼，再正式搬。"
    if not p["target"]:
        return "没有找到能做的抓法，也没有找到能做的位置。请换个地方，再拍一张。"
    turned = abs(chain.signed(p["target"][2] - pose[2])) >= 5
    return "请" + chain.advice(pose, p["target"]) + ("。" if turned else "。把手保持现在的方向，不用转。")
