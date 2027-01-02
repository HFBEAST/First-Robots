"""Other things on the table, between the photo, among.py and the person: what the photo shows, what the arm means to do about it, in words.

The depth camera gives the floor plan of every thing and, mostly, its height; the large model its name. A thing without a height (dark, shiny, clear or
flat) counts as as tall as anything, unless its name says that it lies flat: the arm goes round it, never over it, and does not push it."""
import math

from research.protocols import among
from research.protocols import gentle as g
from research.protocols import others as o
from research.protocols import real_mug_chain as chain

NEAR, WIDEST = .03, .15                                            # m: so near to its floor plan a name belongs to a thing; half as wide as this is no thing but a table that has changed
FLAT = {"手机": 15, "纸": 5, "卡": 5, "尺": 10, "笔": 20, "钥匙": 20, "硬币": 5, "便签": 15}        # mm, names in which one of these words stands: no higher than that
TRAY = "box", *g.TRAY, 0., .105, .076, 0., 0.
NAMELESS = "一样东西"


def believed(seen, told, sent):
    """The things without those places that only look different from the empty table: the depth camera measures no height there and the large model,
    which saw that place in its picture, names nothing. Paper that was shifted a little looks so. `sent(x, y)`: whether the picture showed it."""
    named = [chain.to_arm(t["x"], t["y"], 0)[:2] for t in told["others"]] if told and told["ok"] else None
    return [t for t in seen.get("things", ()) if named is None or t["high"] or not sent(t["x"], t["y"]) or any(o.gap(row(t), (x / 1000, y / 1000)) <= NEAR for x, y in named)]


def row(t):
    """A thing as the camera program gives it, as a row in the arm's frame and m."""
    x, y, turn = chain.to_arm(t["x"], t["y"], t["turn"])
    return [t["kind"], x / 1000, y / 1000, None, t["a"] / 1000, t["b"] / 1000, t["high"], math.radians(turn)]


def from_photo(seen, told=None):
    """(rows in the arm's frame and m, their names, the numbers of those that must not be pushed, the names of what was named but not measured)."""
    rows, names, kept, lost = [], [], set(), []
    for t in seen.get("things", ()):
        rows.append(row(t))
        names.append("")
    for other in told["others"] if told and told["ok"] else ():
        x, y, _ = chain.to_arm(other["x"], other["y"], 0)
        near = min(((float(o.gap(r, (x / 1000, y / 1000))), k) for k, r in enumerate(rows)), default=(1., None))
        if near[0] > NEAR:
            lost.append(other["name"])
        elif not names[near[1]]:
            names[near[1]] = other["name"]
    for k, r in enumerate(rows):
        flat = next((h for word, h in FLAT.items() if word in names[k]), None)
        high = r[6] / 1000 if r[6] else flat / 1000 if flat else among.TALL
        if not r[6] and not flat:
            kept.add(k)
        r[3] = r[6] = high / 2
        names[k] = names[k] or (NAMELESS if k in kept else f"一样 {100 * high:.0f} 厘米高的东西")
    return [tuple(r) for r in rows], names, kept, lost


def changed(seen, rows):
    """Something so wide, or under the mug, is no thing: the empty table looks different from its picture."""
    x, y, _ = chain.to_arm(seen["x"], seen["y"], 0)
    return any(max(r[4:6]) > WIDEST or o.gap(r, (x / 1000, y / 1000)) < 0 for r in rows)


def for_real(rows, names, rng):
    """What stands in the simulator: not quite where and how wide it was seen, free to slide and to fall."""
    off = lambda mm: rng.gauss(0, mm) / 1000
    out = []
    for (kind, x, y, _, a, b, c, turn), name in zip(rows, names):
        a, b, c = (max(v, .008) for v in (a - among.SEEN["wider"] / 1000 + off(among.SEEN["size"]), b - among.SEEN["wider"] / 1000 + off(among.SEEN["size"]), c))
        kg = min(max(250 * 4 * a * b * 2 * c, .05), 1.)                       # kg, a quarter of water's weight: a guess, and the arm is not told
        out.append((kind, x + off(among.SEEN["at"]), y + off(among.SEEN["at"]), c, a, b, c, turn, kg, o.SLIDE * rng.uniform(.5, 1.5), name))
    return out


def plan(pose, rows, each, told, cup, heavy=False, kept=(), tired=()):
    """As mug_plan.plan, with other things on the table. `take`: numbers of the things that a person should take away."""
    under = [k for k, t in enumerate(rows) if o.apart(t, TRAY) < 0]
    if under:                                                      # the tray is only in the simulator: on the real table something may stand there
        return dict(go=False, kind="ask", way=None, suit=None, tried=0, why="tray", target=None, take=tuple(under))
    move, way, how = among.decide(cup, pose, rows, told, each, heavy, kept, tired=tired)
    row = dict(go=False, kind="ask", way=None, suit=how, tried=0, why="", target=None, take=())
    if move == "ask":
        return dict(row, why="things", take=tuple(way))
    if move:
        return dict(row, go=True, kind={"lift": "take", "drag": "pull"}.get(move, move), way=way)
    target, take = among.free_place(cup, pose, rows, each) or (None, ())
    return dict(row, why="mug", target=target, take=tuple(take))


def listed(names):
    return "、".join(dict.fromkeys(names))


def words(v, rows, names, before):
    """What the arm means to do about the things, before or instead of the words for the mug alone."""
    if v["kind"] == "shove":
        p = v["way"]
        out = p["turn"] - math.degrees(math.atan2(rows[p["thing"]][2], rows[p["thing"]][1]))
        way = "往外" if abs(chain.signed(out)) < 23 else ("往左" if 0 < chain.signed(out) < 158 else "往右" if -158 < chain.signed(out) < 0 else "往里")
        return f"{names[p['thing']]}挡在路上。先合拢手指，用平的那一面贴着桌面把它{way}推开约 {p['far'] / 10:.0f} 厘米，它一直站着。再看一眼，再去拿杯子。"
    if v["go"]:
        w, how = v["way"], ""
        if v["kind"] == "take":
            how = f"杯子抬到 {w['up'] / 10:.0f} 厘米高" + (f"，往{'外' if w['round'] > 0 else '里'}绕开 {abs(w['round']) / 10:.0f} 厘米" if w.get("round") else "") + "，"
        return f"桌上还有{listed(names)}。{how}从头到尾离它们至少 1 厘米，不碰它们。" + before
    if v["why"] == "tray":
        return f"{listed(names[k] for k in v['take'])}站在要放托盘的地方。请只拿走" + ("它" if len(v["take"]) == 1 else "它们") + "，别的不用动。"
    if v["why"] == "things" or v["take"] and not v["target"]:
        return f"{listed(names[k] for k in v['take'])}挡着，绕不过去，也没有把握推开。请只拿走" + ("它" if len(v["take"]) == 1 else "它们") + "，别的不用动。"
    if v["target"]:
        return before + (f"{listed(names[k] for k in v['take'])}也请拿走。" if v["take"] else "")
    return "没有找到能做的办法。请把杯子和旁边的东西分开一些，再拍一张。"
