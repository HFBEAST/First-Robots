"""Turn checked scenes into the frozen question file. A group stays only if simulation agrees with all three labels.

    python research/experiments/so101_bench_questions.py --groups <groups.json> --scenes <run dir> --out <file.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(Path(__file__).resolve().parent)]
import so101_bench_no_room as rules  # noqa: E402
from research.protocols.bench_no_room import at_pose, outline  # noqa: E402

MAX_SHIFT_MM = 5.0  # an object that settled further from its planned place makes the outline data wrong


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("groups", "scenes", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    checked = {r["key"]: r for r in rules.read_jsonl(args.scenes / "scenes.jsonl")}
    layouts = {(s, r["trial_id"]): r for s in rules.SOURCES for r in rules.read_jsonl(rules.BENCH / f"tasks/layouts/{s}_layouts.jsonl")}
    episodes = {(s, e["trial_id"]): e for s in rules.SOURCES for e in rules.read_jsonl(rules.BENCH / f"tasks/{s}.jsonl")}
    questions, dropped = [], []
    for row in json.loads(args.groups.read_text(encoding="utf-8")):
        if "scenes" not in row:
            continue
        where = row["source"], row["trial_id"]
        group = f"{where[0]}-{where[1]}"
        rows = {kind: checked[f"{group}-{kind}"] for kind in row["scenes"]}
        why = [f"{k}: success {r['success']} ({r['failure']})" for k, r in rows.items() if r["success"] != (k != "blocked")]
        blocked = rows["blocked"]
        if blocked["failure"] != "made_contact" and max(blocked["others_moved_mm"].values()) < 1.0:
            why.append("blocked: no contact seen")
        why += [f"{k}: settled {max(r['layout_error_mm'].values())} mm away" for k, r in rows.items() if max(r["layout_error_mm"].values()) > MAX_SHIFT_MM]
        if why:
            dropped.append(dict(group=group, why=why))
            continue
        shapes = {n: outline(v.reshape(-1, 2)) for n, v in rules.Scene(episodes[where], layouts[where]).shapes.items()}
        for kind, scene in row["scenes"].items():
            names = [f"{group}-{kind}-{camera}.png" for camera in ("overhead", "wrist")]
            questions.append(dict(
                key=f"{group}-{kind}", group=group, kind=kind, instruction=row["instruction"], target=row["target"],
                referents=row["referents"], fix=dict(move=row["moved"], away_by_cm=row["fix_cm"]) if kind == "blocked" else None,
                poses=scene["at"], points_cm={n: [round(v * 100, 1) for v in p[:2]] for n, p in scene["at"].items()},
                outlines_cm={n: at_pose(shapes[n], p) for n, p in scene["at"].items()}, pictures=names,
                picture_sha256=[hashlib.sha256((args.scenes / n).read_bytes()).hexdigest() for n in names]))
    args.out.write_text(json.dumps(dict(dropped=dropped, questions=questions), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(len(questions), "questions,", len({q["group"] for q in questions}), "groups; dropped:", *(dropped or ["none"]), sep="\n")


if __name__ == "__main__":
    main()
