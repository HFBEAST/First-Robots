"""Apply the change a model proposed for a blocked scene and test it with the benchmark's rule.

    python research/experiments/so101_bench_changes.py --questions <file> --result <EXP result.json> --out <file.json>

Without --result it tests the change found by the geometry search, and half of it, as a control.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import so101_bench_no_room as rules  # noqa: E402


def slide(at, move, other, cm):
    """Move one object straight away from the other by so many centimetres."""
    (x, y, yaw), (ox, oy, _) = at[move], at[other]
    length = math.dist((x, y), (ox, oy))
    return {**at, move: (x + (x - ox) / length * cm / 100, y + (y - oy) / length * cm / 100, yaw)}


def test(job):
    episode, layout, question, change = job
    scene = rules.Scene(episode, layout)
    move, cm = change
    other = next(r for r in question["referents"] if r != move)
    at = slide({n: tuple(p) for n, p in question["poses"].items()}, move, other, cm)
    shape = scene.outline(move, at[move])
    free = (scene.clear(move, at, rules.NO_TOUCH_M, [n for n in scene.shapes if n != move])
            and scene.L._footprints_clear(shape, scene.bin, rules.NO_TOUCH_M))
    # Not part of "works": the plan asks only about other objects, and the model never got the base outline.
    off_base = not scene.L._footprint_overlaps_polygon(shape, scene.base, scene.L._piece_aabb(scene.base))
    fits = free and any(scene.fit(at, rules.NO_TOUCH_M, g) for g in (rules.COARSE, rules.FINE))
    return dict(key=question["key"], move=move, away_by_cm=cm, touches_nothing=bool(free), works=bool(fits),
                leaves_1_cm=bool(fits and scene.fit(at, rules.COMFORT_M)), off_robot_base=bool(off_base),
                inside_authors_region=bool(scene.allowed(move, at[move])),
                smallest_known=question["fix"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    found = {}
    for s in rules.SOURCES:
        layouts = {r["trial_id"]: r for r in rules.read_jsonl(rules.BENCH / f"tasks/layouts/{s}_layouts.jsonl")}
        found.update({f"{s}-{e['trial_id']}": (e, layouts[e["trial_id"]]) for e in rules.read_jsonl(rules.BENCH / f"tasks/{s}.jsonl")})
    blocked = {q["key"]: q for q in json.loads(args.questions.read_text(encoding="utf-8"))["questions"] if q["kind"] == "blocked"}
    if args.result:
        answers = json.loads(args.result.read_text(encoding="utf-8"))["observations"]["answers"]
        sets = [(*k.split("/"), a["change"]) for k, a in answers.items() if a and a["change"] and k.split("/")[0] in blocked]
    else:
        sets = [(k, name, [q["fix"]["move"], q["fix"]["away_by_cm"] * f]) for k, q in blocked.items() for name, f in (("found", 1), ("half", 0.5))]
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(test, [(*found[blocked[k]["group"]], blocked[k], c) for k, _, c in sets]))
    rows = [dict(source=name, **row) for (_, name, _), row in zip(sets, rows)]
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name in dict.fromkeys(r["source"] for r in rows):
        mine = [r for r in rows if r["source"] == name]
        print(name, len(mine), "changes;", *(f"{k} {sum(r[k] for r in mine)}" for k in ("touches_nothing", "works", "leaves_1_cm", "off_robot_base", "inside_authors_region")))


if __name__ == "__main__":
    main()
