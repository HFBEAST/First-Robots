"""What the arm intends to do with the mug it saw, in one answer: take it like this, pull it closer first, or ask a person and for what.

The choosing is in pick_a_way.py and pull_closer.py; this puts them in order and into words. A person is asked only when the arm found
nothing itself, and then only for what is needed: the handle stays as it is unless turning it is what helps.
"""
import math

from first_robots import mug
from research.protocols import cup_types as ct
from research.protocols import outcome_check as oc
from research.protocols import pick_a_way as pw
from research.protocols import pull_closer as pc
from research.protocols import real_mug_chain as chain
from research.protocols import rim_grasp as rg

NEAREST, FREE = 270., 30.                    # mm from the arm's axis, mm to the left of its middle: places a person is asked to use
WHY = dict(tray="杯子站在托盘的位置上", far="离得太远，手臂够不着", near="离手臂太近", handle="试过的抓法都会碰到把手")


def plan(pose, each=map):
    """dict(go, kind, way, turn, tried, why, target). `each` may be a process pool's map: same answer, sooner."""
    way, tried, _ = pw.choose(pose, each=each)
    if way:
        return dict(go=True, kind="take", way=way, turn=0, tried=tried, why="", target=None)
    if pc.away(pose) > pc.REACHED:
        first = pc.choose(pose, each=each)
        if first:
            return dict(go=True, kind="pull", way=first[0], turn=first[1], tried=tried, why="", target=None)
    why = "tray" if ct.gap_mm(oc.SMALL, *pose) <= 2 else "far" if pc.away(pose) > pc.REACHED else "near" if pc.away(pose) < NEAREST else "handle"
    target = next((t for t in targets(pose) if pw.choose(t, each=each)[0]), None)
    return dict(go=False, kind="ask", way=None, turn=0, tried=tried, why=why, target=target)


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
    """The place that is held, on the rim or on the handle, in the arm's frame, mm."""
    if way["kind"] == "bar":
        a = math.radians(pose[2])
        return pose[0] + 1000 * mug.HANDLE_OFFSET * math.cos(a), pose[1] + 1000 * mug.HANDLE_OFFSET * math.sin(a)
    a = rg.pan((pose[0] / 1000, pose[1] / 1000)) + math.pi - math.radians(way["around"])
    return pose[0] + 39 * math.cos(a), pose[1] + 39 * math.sin(a)


def side(pose, way):
    """That place in the words of someone looking at the photo."""
    x, y = pinch(pose, way)
    deg = math.degrees(math.atan2(x - pose[0], pose[1] - y)) % 360           # 0 right, 90 up in the photo
    return ("右边", "右上边", "上边", "左上边", "左边", "左下边", "下边", "右下边")[int((deg + 22.5) // 45) % 8]


def words(pose, p):
    if p["kind"] == "take":
        return f"自己选的抓法：从斜上方伸下去，夹住杯口的{side(pose, p['way'])}，避开把手，放进右边的托盘。预演时故意偏开 5 毫米、10° 也都做成了。"
    if p["kind"] == "pull":
        x, y, _ = pc.target(pose, p["turn"])
        how = "夹住把手，贴着桌面把杯子拖近" if p["way"]["kind"] == "bar" else f"夹住杯口的{side(pose, p['way'])}，把杯子拉近"
        return f"太远，直接搬会晃。先{how}约 {math.hypot(x - pose[0], y - pose[1]) / 10:.0f} 厘米放下，重新看一眼，再正式抓。"
    if not p["target"]:
        return "没有找到能做的抓法，也没有找到能做的位置。请换个地方，再拍一张。"
    turned = abs(chain.signed(p["target"][2] - pose[2])) >= 5
    return "请" + chain.advice(pose, p["target"]) + ("。" if turned else "。把手保持现在的方向，不用转。")
