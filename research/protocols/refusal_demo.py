"""Demo clip: the console refuses, says how to turn the mug, a person does it, the arm finishes.

    record [--astra]   drive the real console logic once and save dialogue and joint traces
    render --lang ja   draw the clip from the saved traces, no physics stepping

Run from the root with PYTHONPATH=src;. and FFmpeg on PATH. A demo, not a registered experiment.
"""
import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STEM = ROOT / "research/reports/20261224-refusal-demo"
ASK, ASK_OFFLINE = "帮我把杯子收到托盘里", "把带把手的杯子放到托盘里"
BEFORE = dict(cupX=355, cupY=0, yaw=105, trayX=355, trayY=-120, missing=False)
# The person follows the advice of 45 degrees but is 4 degrees and a few mm off, as in the 2026-12-23 check.
AFTER = dict(BEFORE, cupX=357, cupY=2, yaw=49)
EVERY = .02  # Seconds of simulated time between saved poses.


def blocked_path(report, trace):
    """Joint path of the rejected phase up to the sampled pose that touched, exactly as the precheck built it."""
    last = report["phase_checkpoints"][-1]
    if "path_fraction" not in last:
        return None
    start = trace["qpos"][-1]
    goal = np.array(report["side_pose_solutions"][last["phase"]]["qpos_rad"])
    path = np.repeat(start[None], 40, axis=0)
    path[:, :6] += np.linspace(0, last["path_fraction"], 40)[:, None] * (goal - start[:6])
    return path


def record(astra, out):
    from first_robots import mug_demo

    demo = mug_demo.Demo(mug_demo.cloud if astra else None)
    arrays, sims, rows = {}, [], []

    def send(event):
        if "status" in event:
            rows[-1]["reply"] = {k: v for k, v in event.items() if k not in ("token", "image")}

    def act(action, scene, **extra):
        rows.append(dict(action=action, scene=scene, **{k: v for k, v in extra.items() if k == "text"}))
        begin, count = time.perf_counter(), len(sims)
        demo.handle(dict(action=action, scene=scene, token=demo.token, speed=3, **extra), send)
        rows[-1].update(seconds=round(time.perf_counter() - begin, 1), simulations=list(range(count, len(sims))))
        return rows[-1]["reply"]

    act("reset", BEFORE, astra=astra)
    session = demo.session
    simulate = session.simulate

    def watched(plan, *, execute=False):
        facts, report, trace = simulate(plan, execute=execute)
        key = f"s{len(sims)}"
        keep = np.unique(np.searchsorted(trace["time_s"], np.arange(0, trace["time_s"][-1], EVERY))) if trace else []
        if trace:
            arrays[key + "_qpos"], arrays[key + "_time"] = trace["qpos"][keep], trace["time_s"][keep]
            arrays[key + "_phase"] = trace["phase"][keep].astype("U16")
            path = blocked_path(report, trace)
            if path is not None:
                arrays[key + "_blocked"] = path
        sims.append(dict(execute=execute, zone=plan.zone, part=plan.part, yaw=plan.yaw, center_xy_m=plan.center_xy_m,
                         reason=report["reason"], last_checkpoint=report["phase_checkpoints"][-1:],
                         error_m=report.get("evaluation_only_radial_error_to_b_m"), tray=report.get("tray")))
        return facts, report, trace

    session.simulate = watched
    first = act("ask", BEFORE, text=ASK if astra else ASK_OFFLINE)
    assert first["status"] == "blocked" and "时针转约" in first["message"], first
    act("scene", AFTER)
    again = act("ask", AFTER, text="重新观察")
    assert again["status"] == "ready", again
    done = act("confirm", AFTER)
    assert done["status"] == "completed", done
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    out.with_suffix(".json").write_text(json.dumps(dict(
        note="One pass through the operator console logic. Demo, not a registered experiment.", astra=astra,
        advice_target_deg=45, turns=rows, simulations=sims), ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    for row in rows:
        print(row["action"], row.get("text", ""), row["seconds"], "s", row["simulations"], "|", row["reply"].get("message"), "|",
              row["reply"].get("model"), row["reply"].get("usage") and {k: row["reply"]["usage"][k] for k in ("prompt_tokens", "completion_tokens")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=("record", "render"))
    parser.add_argument("--astra", action="store_true")
    parser.add_argument("--lang", choices=("ja", "zh"), default="ja")
    parser.add_argument("--data", type=Path, default=STEM)
    parser.add_argument("--stills", type=Path, help="write one still per scene here instead of the clip")
    args = parser.parse_args()
    if args.what == "record":
        record(args.astra, args.data)
    else:
        from research.protocols.refusal_demo_film import film

        film(args.data, args.lang, args.stills)
