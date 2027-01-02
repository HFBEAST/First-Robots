"""What would a person mind about a motion that succeeded? A large model reads what was measured and says so; each remark becomes a limit that
every later preview is held to, and the arm picks its way by them.

Why: hundreds of motions with a finger inside the mug passed every check here until the owner saw one (PD-20261231-41). The checks asked only
whether the mug stood in the tray. People cannot be asked to find each such thing themselves.

How. Record notes, for each part of the way, what touched the mug where and how hard, how far it slanted, how fast it landed and so on, without
judging. Astra gets this table, what the thing is and what the job was, no picture and no hint of what might be wrong, and answers with limits
on the measured quantities. The program, not the model, decides what becomes of them:
- a remark that the record does not bear out is dropped;
- what at least half of the answers name is kept, with the middle of their numbers, and holds for the whole way;
- "cannot be accepted" rules a way out. If no way known here avoids it, it is not dropped in silence but handed to a person, and held as low as possible;
- the owner's own rules (ends well, no knock above 10 N, PD-20261231-36) stand beside the list. The model names only what it has seen go wrong.
The list is learned once, from four layouts (seed 74), and then used without the model.

Practice, seeds 73 and 75 to 77. The list asks for a softer squeeze, and the arm went for the softest that just held: 4 of 36 were not done. So
a softer jaw must now hold with 30 % less torque than it will have. And because no motion it was shown had hit anything, the model never said
"do not hit": knocks above 10 N came back until the owner's rule was put beside the list.

What is known and what is new, as far as a search on 1 January 2027 showed. Vision-language models find fault with videos of robots that reached
their goal (Guan et al. 2024, arXiv 2402.04210: 69 % of undesirable behaviours found) but nothing follows from it. Critics over motion traces
repair programs, with rules written by experts (RoboCritics, arXiv 2603.06842). A model judges social manners and refines the motion code (CRISP,
arXiv 2603.20164). Language models know that a cup of water must not be tilted (Brunke et al., arXiv 2410.15185, only its abstract read). Not
found: remarks checked against measured contact and turned into limits for choosing among grasps.

To keep in mind: the quantities were chosen here, after the owner had spoken; "gripper below the top edge within the opening" is among them. Two
that nobody should mind (speed of the gripper, height of the arm) and the seconds are in the table to see whether everything is complained of.
Simulation only. The ways that pinch the rim run in the older program, which has no slippery or full mug.

Test, written before its run, once: 60 new layouts (seed 2027010101), mug near enough to be taken where it stands, seen 3.3 mm per axis and 7
degrees wrong, friction and water unknown to the arm. Three choices on each layout among the same 32 ways (11 that pinch the rim, 7 from outside
with three strengths of the jaw): "success", the first way built that ends well, which is what the page did until 31 December; "owner", the
limits written by hand after the owner's remarks (gentle.choose); "model", the learned list, untouched by hand. Measured by gentle.Meter, which
the model never saw. Of the layouts in which "model" moves: at most 5 % do not end well and at most 10 % knock harder than 10 N (PD-20261231-36);
no finger inside the mug (PD-20261231-41); water rises more than 8.5 mm in at most 5 %; at most 10 % touch down faster than 50 mm/s; done at most
3 layouts fewer than "owner"; and the jaws squeeze at most two thirds as hard as in "owner", which nobody here had asked for. The last four
limits are ours, for now.
`python -m research.protocols.way_critic learn`, `... final`, `... pilot COUNT SEED`
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import repeat
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
import time

import mujoco
import numpy as np

from first_robots import mug
from research.protocols import gentle as g
from research.protocols import outcome_check as oc
from research.protocols import pick_a_way as pw
from research.protocols import real_mug_chain as chain

CUP = oc.SMALL
PARTS = dict(approach="down meet pregrasp descend", grip="close yield", along="draw,haul", lift="lift,weigh,back down", carry="carry transfer", lower="lower,slowly down,rest", release="loosen open release", leave="aside away look retreat final_settle")
PARTS = {n: part for part, names in PARTS.items() for n in (names.split(",") if "," in names else names.split())}      # both programs' names for the same part of the way
ORDER = "approach", "grip", "along", "lift", "carry", "lower", "release", "leave"


class Record:
    """What a motion did to the mug, measured and not judged."""

    def __init__(self):
        self.model, self.rows, self.names = None, {}, []

    def start(self, model, data):
        self.model, self.body, self.points = model, model.body("task_cylinder").id, g.points_of(model)
        self.jaws = {model.body(b).id for b in mug.JAW}
        self.ring = np.c_[CUP.radius * np.cos(np.arange(0, 2 * np.pi, .2)), CUP.radius * np.sin(np.arange(0, 2 * np.pi, .2)), np.full(32, -CUP.height / 2)]
        self.low = self.speed = None
        self.up, self.at, self.then, self.looked, self.tip = False, None, data.time, -1., None

    def most(self, row, name, value):
        row[name] = max(row.get(name, 0.), float(value))

    def __call__(self, model, data, name):
        if self.model is not model:
            self.start(model, data)
        if name not in self.names:
            self.names.append(name)
        if name not in PARTS:                                       # the scene comes to rest before the arm moves
            self.then, self.tip = data.time, None
            return
        row, dt = self.rows.setdefault(PARTS[name], dict(seconds=0.)), max(data.time - self.then, model.opt.timestep)
        row["seconds"] += dt
        self.then = data.time
        turn, place = data.xmat[self.body].reshape(3, 3), data.xpos[self.body]
        low = float((place + self.ring @ turn.T)[:, 2].min())
        self.most(row, "tilt_deg", math.degrees(math.acos(min(1., float(turn[2, 2])))))
        v = np.array(data.qvel[6:9])
        tip = data.site_xpos[model.site("gripperframe").id].copy()
        if self.tip is not None:
            self.most(row, "gripper_speed_mm_s", 1000 * np.linalg.norm(tip - self.tip) / dt)
        self.tip = tip
        self.most(row, "arm_highest_point_mm", 1000 * data.xpos[1:self.body, 2].max())
        self.most(row, "speed_mm_s", 1000 * np.linalg.norm(v))
        support, grip, other, each = 0., {}, 0., np.zeros(6)
        for i, c in enumerate(data.contact):
            a, b = (int(model.geom_bodyid[x]) for x in (c.geom1, c.geom2))
            if self.body not in (a, b):
                continue
            mine, its = (c.geom1, b) if a == self.body else (c.geom2, a)
            mujoco.mj_contactForce(model, data, i, each)
            force = abs(float(each[0]))
            if force <= 0:
                continue
            if its in self.jaws:
                q = (np.array(c.pos) - place) @ turn
                r, z = math.hypot(q[0], q[1]), q[2] + CUP.height / 2
                where = "handle" if model.geom(int(mine)).name.startswith("handle") else "outer_wall" if r > CUP.radius - .0015 else "top_edge" if z > CUP.height - .003 else "inner_wall" if r < CUP.radius - CUP.wall / 2 else "outer_wall"
                grip[where] = grip.get(where, 0.) + force
                if where == "outer_wall":
                    self.most(row, "outer_wall_touched_up_to_mm", 1000 * z)
            elif its == 0 or model.body_weldid[its] == 0:
                flat = abs(float(c.frame[2])) > .9
                support += force * flat
                other += force * (not flat)
            else:
                other += force
        for where, force in grip.items():
            self.most(row, "press_" + where + "_n", force)
        self.most(row, "side_knock_n", other)
        self.most(row, "down_on_table_n", support)
        if self.up and support > 0 and self.low is not None:
            self.most(row, "landing_speed_mm_s", 1000 * (self.low - low) / dt)
            self.up = False
        if support == 0 and low > .002:
            self.up = True
        if PARTS[name] == "release" and "height_at_release_mm" not in row:
            row["height_at_release_mm"] = 0. if support > 0 else 1000 * low
        self.low = low
        if support > 0 and self.at is not None:
            row["slid_mm"] = row.get("slid_mm", 0.) + 1000 * float(np.linalg.norm(place[:2] - self.at))
        self.at = place[:2].copy()
        if data.time - self.looked > .038:
            self.looked = data.time
            inner = CUP.radius - CUP.wall
            for b, p in self.points.items():
                q = (p @ data.xmat[b].reshape(3, 3).T + data.xpos[b] - place) @ turn
                deep = CUP.height / 2 - q[np.hypot(q[:, 0], q[:, 1]) < inner][:, 2]
                if len(deep):
                    self.most(row, "gripper_below_top_edge_within_opening_mm", 1000 * min(CUP.height, max(0., deep.max())))

    def table(self):
        rows = {p: dict(r) for p, r in self.rows.items()}
        if rows.get("release", {}).get("height_at_release_mm"):
            rows["release"]["height_at_release_mm"] -= 1000 * self.low      # above where it comes to rest
        return [dict(phase=p, **{k: round(float(v), 1) for k, v in rows[p].items() if v >= .05}) for p in ORDER if p in rows]


def do(way, seen, true, physics=None):
    """Run one way, old or new, and record it. Returns how it ended, by the same rules, and the record; also the gauge used for the owner's wishes."""
    record, gauge = Record(), []

    def watch(model, data, name):
        record(model, data, name)
        if way["kind"] == "rim":
            if not gauge or gauge[0].model is not model:
                gauge[:] = [g.Meter(model, data, "body")]
            gauge[0].held |= name == "close"
            gauge[0](name)
    if way["kind"] == "rim":
        row = pw.run(way, seen, true, watch)
        m = gauge[0]
        return dict(good=row["good"], peak_n=row["peak_n"], inside=m.inside, rise_mm=round(m.water.rise, 1), touch_mm_s=round(m.touch, 1), why=row["reason"], fell=row["tilt"] >= oc.TILT_DEG), record
    row = g.take(way, seen, true, physics, watch)
    return dict(good=row["good"], why=row["why"], fell=row.get("end_tilt", 0.) >= oc.TILT_DEG, **{k: row.get(k) for k in ("peak_n", "inside", "rise_mm", "touch_mm_s")}), record


SIGNALS = dict(seconds="这一段用了几秒", gripper_speed_mm_s="夹爪移动最快的速度", arm_highest_point_mm="手臂最高处离桌面多高", tilt_deg="物体歪了多少度，0 是端正", speed_mm_s="物体移动最快的速度", press_outer_wall_n="夹爪压在物体外壁上的力，牛", press_inner_wall_n="夹爪压在物体内壁上的力，牛",
               press_top_edge_n="夹爪压在物体口沿上的力，牛", press_handle_n="夹爪压在把手上的力，牛", outer_wall_touched_up_to_mm="夹爪碰到外壁的最高处，从物体底算起",
               gripper_below_top_edge_within_opening_mm="夹爪在物体开口以内、口沿以下多深，没碰到内壁也算", side_knock_n="物体撞到桌面和夹爪以外的东西，或者侧面被顶，牛",
               down_on_table_n="物体往下压在桌面或托盘上的力，牛", slid_mm="物体贴着桌面或托盘滑了多远", height_at_release_mm="夹爪开始松开时，物体离托住它的面还有多高", landing_speed_mm_s="物体碰到桌面或托盘那一刻往下的速度")
PHASES = dict(approach="靠近", grip="夹住", along="贴着桌面移动或者转动物体", lift="抬起", carry="搬运", lower="下放", release="松开", leave="离开")
SYSTEM = f"""一只机械臂替人搬东西。任务已经成功，但成功不等于让人满意。你看不到画面，只有仿真里量出来的记录，每一段写的都是这一段里的最大值，没写出来的就是 0。
请站在这件东西的主人的角度，把整个过程想一遍：有没有哪一步会让人介意？没有就给空列表，不要凑数。
量了这些：{json.dumps(SIGNALS, ensure_ascii=False)}
分这几段：{json.dumps(PHASES, ensure_ascii=False)}
只回答一个 JSON，不要别的字：
{{"minds": [{{"signal": "上面的名字", "phases": ["在哪几段要管"], "at_most": 数, "mind": 1 到 3, "why": "一句大白话"}}], "not_measured": ["想知道但没有量的"]}}
at_most：不超过这个数，人就不会介意。所以记录里的数要比它大，才算有问题。mind：1 有点意见，2 会介意，3 不能接受。"""
OBJECT = f"陶瓷马克杯，有把手，高 {1000 * CUP.height:.0f} 毫米，直径 {2000 * CUP.radius:.0f} 毫米。里面有没有东西，机械臂不知道。"


def messages(table, thing=OBJECT, job="把杯子从桌上搬进托盘", end="成功，立在托盘里"):
    return [dict(role="system", content=SYSTEM), dict(role="user", content=json.dumps({"东西": thing, "任务": job, "结果": end, "记录": table}, ensure_ascii=False))]


def worst(table, signal, phases=ORDER):
    return max((row.get(signal, 0.) for row in table if row["phase"] in phases), default=0.)


def checks(text, table):
    """What the model minds, as limits a preview can be held to. One that the record does not bear out is dropped: (kept, dropped, not measured)."""
    found = re.search(r"\{.*\}", text, re.S)
    try:
        said = json.loads(found.group(0))
        minds = said["minds"]
    except (AttributeError, ValueError, KeyError, TypeError):
        return None
    kept, dropped = [], []
    for m in minds:
        ok = isinstance(m, dict) and m.get("signal") in SIGNALS and isinstance(m.get("at_most"), (int, float)) and m.get("mind") in (1, 2, 3) and isinstance(m.get("phases"), list) and m["phases"] and set(m["phases"]) <= set(PHASES)
        (kept if ok and worst(table, m["signal"], m["phases"]) > m["at_most"] else dropped).append(m)
    return kept, dropped, said.get("not_measured", [])


SOFTER = None, 1.5, .9                          # Nm, greatest torque of the jaw's motor: as it was, and two softer squeezes
SQUEEZES = .9, 1.5, 2.2                         # Nm, for `soften`, the softest first; the motor gives 2.94
SPARE = .7                                     # a softer squeeze must still hold with a jaw this much weaker: not the softest that just holds
LIST = Path("research/reports/20270101-way-critic-list.json")
OUT = Path("research/reports/20270101-way-critic.json")
PRACTICE, LEARN, ASKS, ROUNDS = 74, 4, 3, 4          # seed and number of layouts to learn from, questions per motion, rounds at most
FINAL, NEAR_MM = (60, 2027010101), 415


def ways(pose):
    """All ways known, in the order in which they were built: first those that pinch the rim."""
    return [*pw.ordered(pose), *(dict(w, jaw_nm=nm) for nm in SOFTER for w in g.WAYS)]


def preview(job):
    """(how it ended, record) of one way, previewed where the mug was seen; None when it does not end well or knocks harder than 10 N.
    These two are the owner's (PD-20261231-36) and stand whatever the model says: it names only what it has seen go wrong."""
    way, seen, true = job
    if way["kind"] == "rim" and not pw.previews(way, seen):              # the old program's own check, which also tells where the arm cannot get
        return None
    row, record = do(way, seen, true)
    return dict(row, way=way, table=record.table()) if row["good"] and row["peak_n"] <= oc.HARD_N else None


def broken(table, listed):
    """A limit holds for the whole way, not only for the part in which another motion went over it."""
    return [(m, worst(table, m["signal"])) for m in listed if worst(table, m["signal"]) > m["at_most"]]


def dislike(table, listed):
    """Smaller is better: first how many things cannot be accepted, then how much else a person would mind and by how far it is over."""
    bad = broken(table, listed)
    return sum(m["mind"] == 3 for m, _ in bad), sum(m["mind"] * min(3., v / max(m["at_most"], 1e-9)) for m, v in bad)


def pick(rows, listed):
    """The way a person would mind least; with an empty list simply the first that works. None if each does something not to be accepted."""
    rows = [r for r in rows if r]
    if not rows:
        return None
    if not listed:
        return rows[0]
    first = min(rows, key=lambda r: dislike(r["table"], listed))
    return None if dislike(first["table"], listed)[0] else first


def merge(answers, listed):
    """What at least half of the answers name, with the middle of their numbers. What is listed already stays as it is."""
    new = []
    for signal in SIGNALS:
        said = [next((m for m in kept if m["signal"] == signal), None) for kept in answers]
        said = [m for m in said if m]
        if 2 * len(said) >= len(answers) and signal not in [m["signal"] for m in listed]:
            new.append(dict(signal=signal, at_most=statistics.median(m["at_most"] for m in said),
                            mind=math.ceil(statistics.median(m["mind"] for m in said)), why=said[0]["why"], named_by=f"{len(said)}/{len(answers)}"))
    return new


def learn(pool, infer):
    """Move, show the record, hear what a person would mind, hold all ways to it, move again, until nothing new is said."""
    poses = [p for _, p in starts(PRACTICE, LEARN)]
    jobs = [(w, p, p) for p in poses for w in ways(p)]
    got = list(pool.map(preview, jobs, chunksize=1))
    each = len(jobs) // len(poses)
    rows = [got[i * each:(i + 1) * each] for i in range(len(poses))]
    listed, log, told = [], [], []
    for number in range(1, ROUNDS + 1):
        chosen = [pick(r, listed) for r in rows]
        shown = [c["table"] for c in chosen if c]
        with ThreadPoolExecutor(6) as threads:
            raw = list(threads.map(lambda t: infer(messages(t)), [t for t in shown for _ in range(ASKS)]))
        read = [checks(a["text"], t) for a, t in zip(raw, [t for t in shown for _ in range(ASKS)])]
        new = merge([a[0] for a in read if a], listed)
        listed = listed + new
        for m in listed:                                                # said to be unacceptable, yet no way known here avoids it: not for the arm to decide
            if m["mind"] == 3 and not any(r and worst(r["table"], m["signal"]) <= m["at_most"] for row in rows for r in row):
                m["mind"] = 2
                told.append(dict(m, least=min(worst(r["table"], m["signal"]) for row in rows for r in row if r)))
        log.append(dict(round=number, ways=[c and {k: c["way"].get(k) for k in ("kind", "pitch", "roll", "jaw_nm")} for c in chosen], tables=shown, new=new, unread=sum(a is None for a in read),
                        dropped=[m for a in read if a for m in a[1]], named=Counter(m["signal"] for a in read if a for m in a[0]), answers=[dict(text=a["text"], usage=a["usage"], model=a["model"]) for a in raw]))
        print(number, log[-1]["ways"], "\n  new:", [(m["signal"], m["at_most"], m["mind"], m["named_by"]) for m in new], "dropped", len(log[-1]["dropped"]), dict(log[-1]["named"]), flush=True)
        if not new:
            break
    return dict(listed=listed, for_a_person=told, rounds=log)


def misses(way, pose, listed):
    """Six previews with the mug a little beside where it was seen, slippery or sticky, empty or full, and a softer jaw weaker still. In how many
    the jaws closed on nothing or knocked harder than 10 N; 9 when it once ended badly otherwise, or did what cannot be accepted."""
    count = 0
    for k, d in enumerate(pw.COPIES[:6]):
        if way["kind"] == "rim":                                        # the old program has no slippery or full mug; its own standard
            if not pw.copy_ends_well(way, pose, d):
                return 9
            continue
        weaker = dict(way, jaw_nm=SPARE * way["jaw_nm"]) if way["jaw_nm"] else way
        row, record = do(weaker, pose, tuple(a + b for a, b in zip(pose, d)), g.PHYSICS[k % 4])
        if not row["good"] and row["why"] != "missed" or row["fell"] or dislike(record.table(), listed)[0]:
            return 9
        count += not row["good"] or row["peak_n"] > oc.HARD_N
    return count


def choose(pose, listed, rows):
    """The way a person would mind least of those that keep to the rules in all six previews, or else miss once; with an empty list the first one built."""
    rows, second = [r for r in rows if r and not dislike(r["table"], listed)[0]], None
    for r in sorted(rows, key=lambda r: dislike(r["table"], listed)) if listed else rows:
        count = misses(r["way"], pose, listed)
        if not count:
            return r["way"]
        second = second or (r["way"] if count == 1 else None)
    return second


def soften(way, pose, each=map):
    """The same way with the softest squeeze that does no worse in any preview, tried with a jaw weaker still: where the mug was seen and in six
    places beside it. Otherwise it stays as it is. So a remark of the model joins what was there, and may not cost safety."""
    marks = lambda w: list(each(g.beside, repeat(g.take), repeat(w), repeat(pose), range(6)))
    before = None
    for nm in SQUEEZES:
        weaker = dict(way, jaw_nm=SPARE * nm)
        if g.take(weaker, pose, pose, (1., g.FULL), trial="strict")["ok"]:
            before = before or marks(way)
            if all(m >= b for m, b in zip(marks(weaker), before)):
                return dict(way, jaw_nm=nm)
    return way


def one(job):
    """One layout, seen once and a little wrong; then the three choices, each carried out on the same mug."""
    (seed, true), listed = job
    rng, begin = random.Random(seed), time.time()
    physics = rng.uniform(.5, 1.5), rng.uniform(1, g.FULL)
    pose, out = chain.seen(true, rng), {}
    rows = [preview((w, pose, pose)) for w in ways(pose)]
    for name, way in (("success", choose(pose, [], rows)), ("owner", g.choose(pose)), ("model", choose(pose, listed, rows))):
        if way:
            row, record = do(way, pose, true, physics)
            table = record.table()
            out[name] = dict(row, way=way, squeeze_n=worst(table, "press_outer_wall_n"), touched_up_to_mm=worst(table, "outer_wall_touched_up_to_mm"), minded=[m["signal"] for m, _ in broken(table, listed)])
    return dict(start=true, seen=pose, physics=physics, seconds=round(time.time() - begin, 1), **out)


def summary(rows):
    out = {}
    for name in ("success", "owner", "model"):
        go = [r[name] for r in rows if name in r]
        mid = lambda k: round(statistics.median(r[k] for r in go), 1) if go else None
        out[name] = dict(layouts=len(rows), went_ahead=len(go), done=sum(r["good"] for r in go), fell=sum(r["fell"] for r in go), hard=sum(r["peak_n"] > oc.HARD_N for r in go), finger_inside=sum(r["inside"] for r in go),
                         waves=sum(r["rise_mm"] > g.RISE_MM for r in go), quick_touch=sum(r["touch_mm_s"] > g.TOUCH_MM_S for r in go), squeeze_n=mid("squeeze_n"), touched_up_to_mm=mid("touched_up_to_mm"),
                         minded_each=round(sum(len(r["minded"]) for r in go) / max(1, len(go)), 2), ways=Counter("%s %d %s" % (r["way"]["kind"], r["way"]["pitch"], r["way"].get("jaw_nm")) for r in go).most_common(5))
    return out


def met(s):
    m, o = s["model"], s["owner"]
    n = m["went_ahead"]
    return dict(ended_badly=n - m["done"] <= .05 * n, hard=m["hard"] <= .10 * n, finger_inside=m["finger_inside"] == 0, waves=m["waves"] <= .05 * n, quick_touch=m["quick_touch"] <= .10 * n,
                as_many_done=m["done"] >= o["done"] - .05 * m["layouts"], softer=m["squeeze_n"] <= o["squeeze_n"] * 2 / 3)


def yen(answers):
    from research.protocols.mug_staged_astra import INPUT_JPY, OUTPUT_JPY
    use = [a["usage"] for a in answers]
    return dict(requests=len(use), prompt_tokens=sum(u["prompt_tokens"] for u in use), completion_tokens=sum(u["completion_tokens"] for u in use),
                jpy=round(sum(u["prompt_tokens"] * INPUT_JPY + u["completion_tokens"] * OUTPUT_JPY for u in use) / 1e6, 2))


def starts(seed, count):
    """Mugs near enough to be taken where they stand; farther ones must first be drawn closer, which is not the question here."""
    return [j for j in chain.starts(seed, 3 * count) if math.hypot(j[1][0] - 1000 * g.BASE, j[1][1]) < NEAR_MM][:count]


def save(path, out):
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    from research.protocols.real_mug import spare_core

    spare_core()
    begin, what = time.time(), sys.argv[1]
    if (what == "learn" and LIST.exists()) or (what == "final" and OUT.exists()):
        sys.exit("done already, once is enough")
    with ProcessPoolExecutor(18) as pool:
        if what == "learn":
            from research.protocols.ask_astra import Astra

            out = learn(pool, Astra())
            save(LIST, dict(seed=PRACTICE, cost=yen([a for r in out["rounds"] for a in r["answers"]]), **out))
        else:
            count, seed = FINAL if what == "final" else map(int, sys.argv[2:4])
            listed = json.loads(LIST.read_text(encoding="utf-8"))["listed"]
            jobs = sorted(starts(seed, count), key=lambda j: -j[1][0])
            rows = list(pool.map(one, [(j, listed) for j in jobs], chunksize=1))
            out = dict(seed=seed, summary=summary(rows), met=met(summary(rows)), rows=rows)
            print(json.dumps(out["summary"], ensure_ascii=False, indent=1), out["met"])
            if what == "final":
                save(OUT, out)
    print("%.0f s" % (time.time() - begin))
