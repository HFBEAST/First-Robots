"""From a real photo to simulated motion: where the mug stands for the arm, whether it can be done, and what to change if not.

There is no real arm. The simulated one is given one fixed place on the photographed table: on the bare wood at the lower edge of the
picture, reaching away from the camera, because the sheet's other sides are the table's edge. The tray is imagined on the right sheet.
Chosen once, on 31 December, before any photo was judged with it.

Which places work was measured first with the exact place (600 + 168 previews): x 310-430, y 0-160 mm and handle 0-70 degrees.
Advice is a fixed rule, since searching for the best change was no better than a rule before (EXP-109): move and turn no more than needed
into the middle of that range, and only say so if the preview passes there.

Test written before its run, pass mark PD-20261231-36: at most 5 % of the go-aheads end badly, at most 10 % press harder than 10 N;
finished is only reported. The mug starts anywhere on the paper, handle in any direction. The program sees it 3.3 mm per axis and
7 degrees wrong, as before any correction. A person follows the advice to within 10 mm and 10 degrees, at most twice.
First run (seed 2026123113, 200 layouts, any place whose preview passed): not met. 14 of 197 ended badly (7.1 %), 9 of them among the 44
that were allowed at once. All 9 stood at the edge of the range (39 allowed there, 9 bad; 5 inside, none bad). The same 9 errors in the
middle of the range: none bad. So it was the edge, not jaws too narrow for the error.
Second and last run, written before it: allowed only inside SAFE, the measured range less what the program may be wrong, and the advice
aims further in. New layouts, seed 2026123114, same limits.
`python -m research.protocols.real_mug_chain [COUNT]`
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys
import time

from first_robots.mug_session import Plan, placed
from research.protocols import cup_types as ct
from research.protocols import outcome_check as oc
from research.protocols.real_mug import spare_core
from research.protocols.turn_advice_check import TRAY

BASE = (90., -66.)                         # the arm's base in the table frame of research/camera/see_mug.py, mm
WORK = (-80., 290., 184., 394.)            # part of the table that mug, tray and arm use, same frame: x from, to, y from, to
PAPER = (250, 480, -20, 200)               # where the test puts the mug, arm frame, mm
SAFE = ((315, 425), (5, 150), (-5, 65))    # x, y, handle: go only when seen in here, however well the preview went
EASY = ((335, 410), (25, 130), (15, 45))   # the advice aims in here, because a person is not exact either
MIDDLE = (370, 80, 30)
ERROR = (3.3, 7.)                          # mm per axis, degrees
HAND = (10., 10.)                          # how far off a person puts it, mm and degrees
SEED = 2026123114
OUT = Path("research/reports/20261231-real-photo-chain.json")
STATUS = {"far": "杯子离机械臂太远", "near": "杯子离机械臂太近", "tray": "杯子站在托盘的位置上", "handle": "把手的朝向会挡住夹爪", "side": "杯子太偏左或偏右", "blocked": "预演没有通过"}


def to_arm(x, y, deg):
    """Table frame (x right, y away from the camera) to the arm's (x ahead, y to its left)."""
    return y - BASE[1], BASE[0] - x, (deg - 90) % 360


def to_table(x, y, deg):
    return BASE[0] - y, x + BASE[1], (deg + 90) % 360


def signed(deg):
    return (deg + 180) % 360 - 180


def preview(pose):
    """The strict go-ahead of the product for the 78 mm mug at this place, held round its body. Returns (plan or None, reason)."""
    x, y, yaw = pose
    if ct.gap_mm(oc.SMALL, x, y, yaw) <= 2:
        return None, "tray"
    plan = Plan(0, yaw % 360, "托盘", "杯身", (x / 1000, y / 1000), TRAY, None, TRAY[0])
    report = ct.session_for(oc.SMALL, yaw, {"body": oc.HIGH_GRASP}).simulate(plan)[1]
    return (plan, "") if placed(report, plan.part) else (None, report["reason"])


def edge(pose):
    """Which way a place is too close to the edge of what works, or None."""
    (x0, x1), (y0, y1), (a0, a1) = SAFE
    x, y, yaw = pose[0], pose[1], signed(pose[2])
    return "near" if x < x0 else "far" if x > x1 else "side" if not y0 <= y <= y1 else "handle" if not a0 <= yaw <= a1 else None


def nearest(pose):
    clamp = lambda v, lo_hi: min(max(v, lo_hi[0]), lo_hi[1])
    yaw = signed(pose[2])
    lo, hi = EASY[2]
    if not lo <= yaw <= hi:
        yaw = min((lo, hi), key=lambda t: abs(signed(t - yaw)))
    return clamp(pose[0], EASY[0]), clamp(pose[1], EASY[1]), yaw


def judge(pose, look=preview):
    """dict(go, why, plan, target): what to do with a mug seen at `pose` in the arm's frame."""
    plan, reason = look(pose)
    close = edge(pose)
    if plan and not close:
        return dict(go=True, why="", plan=plan, target=None)
    why = "tray" if reason == "tray" else close or "blocked"
    target = next((t for t in (nearest(pose), MIDDLE) if look(t)[0]), None)
    return dict(go=False, why=why, plan=None, target=target)


def advice(pose, target):
    """In the words of someone looking at the photo: right is right, up is away from the camera."""
    right, up = pose[1] - target[1], target[0] - pose[0]
    turn, steps = signed(target[2] - pose[2]), []
    if max(abs(right), abs(up)) >= 10:
        ways = [f"往{a if v > 0 else b}挪约 {abs(v) / 10:.0f} 厘米" for v, a, b in ((right, "右", "左"), (up, "上", "下")) if abs(v) >= 10]
        steps.append("把杯子" + "、".join(ways))
    if abs(turn) >= 5:
        steps.append(f"把手{'逆' if turn > 0 else '顺'}时针转约 {abs(turn):.0f}°")
    return "，".join(steps) or "把杯子稍微挪动一点"


def seen(true, rng, error=ERROR):
    return true[0] + rng.gauss(0, error[0]), true[1] + rng.gauss(0, error[0]), (true[2] + rng.gauss(0, error[1])) % 360


def followed(true, pose, target, rng):
    """The mug after a person moved it by what was said, not exactly."""
    off = lambda size: rng.uniform(-size, size)
    return (true[0] + target[0] - pose[0] + off(HAND[0]), true[1] + target[1] - pose[1] + off(HAND[0]),
            (true[2] + signed(target[2] - pose[2]) + off(HAND[1])) % 360)


def one(job):
    seed, true = job
    rng = random.Random(seed)
    for told in range(3):
        pose = seen(true, rng)
        got = judge(pose)
        if got["go"]:
            row = oc.one((oc.SMALL, oc.HIGH_GRASP, (*true, (pose[0] - true[0], pose[1] - true[1], signed(pose[2] - true[2])))))
            return dict(row, told=told)
        if not got["target"] or told == 2:
            return dict(ahead=False, told=told, why=got["why"])
        true = followed(true, pose, got["target"], rng)


def starts(seed, count):
    rng, rows = random.Random(seed), []
    while len(rows) < count:
        pose = rng.uniform(*PAPER[:2]), rng.uniform(*PAPER[2:]), rng.uniform(0, 360)
        if ct.gap_mm(oc.SMALL, *pose) > 2:
            rows.append((rng.random(), pose))
    return rows


if __name__ == "__main__":
    spare_core()
    begin, count = time.time(), int(sys.argv[1]) if len(sys.argv) > 1 else 200
    with ProcessPoolExecutor(18) as pool:
        rows = list(pool.map(one, starts(SEED, count), chunksize=1))
    go = [r for r in rows if r["ahead"]]
    table = {str(k): oc.summary([r for r in go if r["told"] == k]) for k in range(3) if any(r["told"] == k for r in go)}
    out = dict(seed=SEED, layouts=count, error=ERROR, hand=HAND, at_once=sum(r["told"] == 0 for r in go), after_advice=sum(r["told"] > 0 for r in go),
               never=dict(Counter(r["why"] for r in rows if not r["ahead"])), all=oc.summary(go), by_times_told=table)
    out["bad_share"] = round(out["all"]["ended_badly"] / len(go), 3)
    out["hard_share"] = round(sum(r["peak_n"] > oc.HARD_N for r in go) / len(go), 3)
    out["passed"] = out["bad_share"] <= .05 and out["hard_share"] <= .10
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    OUT.write_text(json.dumps({**old, str(SEED): out}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False), "%.0f s" % (time.time() - begin))
