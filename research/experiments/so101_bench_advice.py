"""Round two: a program refuses and advises from imperfect outlines, compared with Astra's own advice.

The program never sees the true layout. It gets one simplified outline per object with a random
shift, turn and growth, says whether the target fits, and if not, names the smallest slide that
still leaves room when the person is 1 cm or 10 degrees off. After the person has moved the object
(imprecisely) everything is measured again and the program picks the resting place.

    python research/experiments/so101_bench_advice.py judge   --out <judge.json>
    python research/experiments/so101_bench_advice.py advise  --out <jobs.json>
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(Path(__file__).resolve().parent)]
import so101_bench_no_room as rules  # noqa: E402
from so101_bench_changes import slide  # noqa: E402

QUESTIONS = ROOT / "research/configs/EXP-20261224-108-bench-no-room-questions.json"
ANSWERS = ROOT / "research/reports/EXP-20261224-108-bench-no-room.result.json"
SEED = 20261224
# Measurement error per object: shift in mm (random direction), turn in degrees, outline growth in mm (either sign).
NOISE = {"none": (0, 0, 0), "small": (2, 1, 1), "medium": (5, 3, 2), "large": (10, 5, 3)}
GO_M = 0.005  # clearance the program wants in its own, imperfect picture before it says yes
ADVICE_M = 0.010  # clearance it wants after the advised change
HAND_M, HAND_DEG = 0.01, 10  # how far off a person may put the moved object
MAX_CM = 25
HANDS = 3  # simulated people per advice
DRAWS = 8  # measurements per layout in the judging test
LEVELS_M = (0.03, 0.025, 0.02, 0.015, 0.010)


def scenes():
    from research.protocols.bench_no_room import outline

    found = {}
    for s in rules.SOURCES:
        layouts = {r["trial_id"]: r for r in rules.read_jsonl(rules.BENCH / f"tasks/layouts/{s}_layouts.jsonl")}
        found.update({f"{s}-{e['trial_id']}": (e, layouts[e["trial_id"]]) for e in rules.read_jsonl(rules.BENCH / f"tasks/{s}.jsonl")})
    out = {}
    for q in json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]:
        entry = out.setdefault(q["group"], dict(episode=found[q["group"]][0], layout=found[q["group"]][1], question={}))
        entry["question"][q["kind"]] = q
    for entry in out.values():
        scene = rules.Scene(entry["episode"], entry["layout"])
        entry["hulls"] = {n: outline(v.reshape(-1, 2)) for n, v in scene.shapes.items()}
    return out


def poses(question):
    return {n: tuple(p) for n, p in question["poses"].items()}


class Seen(rules.Scene):
    """What the program believes: simplified outlines, each with its own measurement error."""

    def __init__(self, entry, level, rng):
        super().__init__(entry["episode"], entry["layout"])
        shift, turn, grow = NOISE[level]
        self.error = {}
        for n, hull in entry["hulls"].items():
            a, d = rng.uniform(0, 2 * math.pi), shift / 1000 * rng.uniform(0.5, 1.5)
            self.error[n] = (d * math.cos(a), d * math.sin(a), math.radians(turn) * rng.uniform(-1.5, 1.5))
            points = np.array(hull)
            middle = points.mean(0)
            arm = np.linalg.norm(points - middle, axis=1, keepdims=True)
            self.shapes[n] = (points + (points - middle) / arm * grow / 1000 * rng.uniform(-1.5, 1.5))[None]

    def believed(self, at):
        return {n: tuple(v + e for v, e in zip(p, self.error[n])) for n, p in at.items()}

    def decide(self, at):
        """The roomiest place it can see, or None. The gripper sets the target down where it says."""
        seen = self.believed(at)
        best = self.fit(seen, GO_M)
        if best is None:
            return None
        for level in LEVELS_M[::-1]:
            better = self.fit(seen, level)
            if better is None:
                break
            best = better
        return best

    def advise(self, at):
        """(object, cm) with the smallest slide that survives an imprecise hand, or None."""
        seen = self.believed(at)
        for cm in range(1, MAX_CM + 1):
            for move, other in (self.refs, self.refs[::-1]):
                if all(self.room_after(seen, move, other, cm, hand) for hand in rules.SLIPS):
                    return move, float(cm)
        return None

    def room_after(self, seen, move, other, cm, hand):
        after = moved(seen, move, other, cm, hand)
        others = [n for n in self.shapes if n != move]
        return self.clear(move, after, 0.005, others) and self.allowed(move, after[move]) and self.fit(after, ADVICE_M) is not None

    def rule_of_thumb(self, at):
        """No search: open the gap between the two objects to the target's longest side plus 2 cm."""
        seen = self.believed(at)
        points = self.shapes[self.target][0]
        need = max(math.dist(a, b) for a in points for b in points) + 0.02
        for move, other in (self.refs, self.refs[::-1]):
            for cm in range(0, 41):
                after = moved(seen, move, other, cm, (0, 0, 0))
                if self.clear(move, after, need, [other]):
                    break
            if self.clear(move, after, 0.005, [n for n in self.shapes if n != move]) and self.allowed(move, after[move]):
                return move, float(cm)
        return self.refs[0], float(cm)


def moved(at, move, other, cm, hand):
    """The layout after a person slid one object, `hand` = (along, sideways, turn) off the advice."""
    new = slide(at, move, other, cm)
    (x, y, yaw), (ox, oy, _) = new[move], at[other]
    length = math.dist((x, y), (ox, oy))
    ux, uy = (x - ox) / length, (y - oy) / length
    along, side, turn = hand
    return {**new, move: (x + ux * along - uy * side, y + uy * along + ux * side, yaw + turn)}


def touches(entry, at, put):
    """True outcome of setting the target down there, on the exact outlines."""
    scene = rules.Scene(entry["episode"], entry["layout"])
    shape = scene.outline(scene.target, put)
    return not all(scene.L._footprints_clear(shape, scene.outline(n, at[n]), 0.0005) for n in scene.shapes if n != scene.target)


def judge(job):
    """One layout between blocked and fixed: what the program says for every error level."""
    group, entry, step = job
    truth = rules.Scene(entry["episode"], entry["layout"])
    blocked, fix = poses(entry["question"]["blocked"]), entry["question"]["blocked"]["fix"]
    other = next(r for r in truth.refs if r != fix["move"])
    at = slide(blocked, fix["move"], other, step)
    tight = truth.fit(at, rules.NO_TOUCH_M) or truth.fit(at, rules.NO_TOUCH_M, rules.FINE)
    room = "comfortable" if tight and truth.fit(at, rules.COMFORT_M) else "tight" if tight else "none"
    row = dict(group=group, opened_cm=step, room=room, said={})
    for i, level in enumerate(NOISE):
        rng = np.random.default_rng([SEED, i, int(step), *group.encode()])
        said = []
        for _ in range(1 if level == "none" else DRAWS):
            put = Seen(entry, level, rng).decide(at)
            said.append("refuse" if put is None else "touches" if touches(entry, at, put) else "clean")
        row["said"][level] = said
    return row


def advise(job):
    group, entry, level, answer = job
    q = entry["question"]["blocked"]
    at = poses(q)
    rng = np.random.default_rng([SEED, 99, *group.encode()])
    first = Seen(entry, level, rng)
    truth = rules.Scene(entry["episode"], entry["layout"])
    advice = {"program": first.advise(at) if first.decide(at) is None else "go", "rule_of_thumb": first.rule_of_thumb(at),
              "astra": tuple(answer["change"]) if answer["change"] else "go"}
    hands = []
    for _ in range(HANDS):
        a, d = rng.uniform(0, 2 * math.pi), HAND_M * math.sqrt(rng.uniform())
        hands.append((d * math.cos(a), d * math.sin(a), math.radians(HAND_DEG) * rng.uniform(-1, 1)))
    seeds = [int(s) for s in rng.integers(0, 2**31, HANDS)]
    rows = []
    for name, change in advice.items():
        for i, hand in enumerate(hands):
            row = dict(key=f"{group}/{name}/{i}", group=group, by=name, hand=[round(v, 4) for v in hand],
                       move=None, away_by_cm=0.0, at=at, put=None, note=None)
            if change is None or change == "go":
                row["note"] = "no advice found" if change is None else "did not refuse"
            else:
                move, cm = change
                other = next(r for r in first.refs if r != move)
                row.update(move=move, away_by_cm=cm, at=moved(at, move, other, cm, hand))
                # Measured again after the move, with the same luck for every adviser.
                row["put"] = Seen(entry, level, np.random.default_rng(seeds[i])).decide(row["at"])
                row["note"] = None if row["put"] else "refuses again"
                # Fair to every adviser: was there room at all, whatever the program's own caution says?
                row["room_exists"] = any(truth.fit(row["at"], rules.NO_TOUCH_M, g) for g in (rules.COARSE, rules.FINE))
                if row["put"]:
                    row["touches_by_geometry"] = touches(entry, row["at"], row["put"])
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("judge", "advise"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--level", choices=NOISE, default="medium")
    parser.add_argument("--groups", type=int, default=None, help="only this many groups, for a trial")
    args = parser.parse_args()
    entries = dict(list(scenes().items())[: args.groups])
    with ProcessPoolExecutor(13) as pool:
        if args.what == "judge":
            jobs = [(g, e, s) for g, e in entries.items() for s in range(0, int(e["question"]["blocked"]["fix"]["away_by_cm"]) + 1)]
            rows = list(pool.map(judge, jobs))
            for level in NOISE:
                for room in ("none", "tight", "comfortable"):
                    said = [s for r in rows if r["room"] == room for s in r["said"][level]]
                    print(level, room, len(said), *(f"{k} {said.count(k)}" for k in ("refuse", "clean", "touches")))
        else:
            answers = json.loads(ANSWERS.read_text(encoding="utf-8"))["observations"]["answers"]
            jobs = [(g, e, args.level, answers[f"{g}-blocked/pictures_and_outlines"]) for g, e in entries.items()]
            rows = [r for part in pool.map(advise, jobs) for r in part]
            for by in ("program", "rule_of_thumb", "astra"):
                mine = [r for r in rows if r["by"] == by]
                print(by, len(mine), "tries;", sum(bool(r["put"]) for r in mine), "placed;", sum(bool(r.get("room_exists")) for r in mine), "have room;", {n: sum(r["note"] == n for r in mine) for n in {r["note"] for r in mine if r["note"]}},
                      "cm", [r["away_by_cm"] for r in mine if r["key"].endswith("/0")])
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
