"""Photograph the no-room question scenes and let the benchmark itself check every label.

For each scene the target is set down, by teleport, at the pose the geometry proposed: the
roomiest one where it should fit, the least overlapping one where it should not. The scene then
runs under contact physics and the benchmark's own success test decides. No grasp is attempted.

    python research/experiments/so101_bench_scenes.py --groups <groups.json> --out <new dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import so101_bench_no_room as rules  # noqa: E402
import so101_bench_smoke as smoke  # noqa: E402

SETTLE_STEPS = 20
CONFIRM_STEPS = 200  # 6.7 s: the benchmark needs success to hold for 5 s
DROP_M = 0.003


def child(groups: list[dict], out: Path) -> None:
    app = smoke.start_app()
    import gymnasium as gym
    import torch
    from PIL import Image

    import so101_bench.tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    from so101_bench.benchmark import load_episode_jsonl
    from so101_bench.mdp.resets import _write_pose, _yaw_quat
    from so101_bench.tasks.direct.so101_bench.so101_bench_env_cfg import configure_env_cfg_for_object_pool
    from so101_bench.utils.llm_harness import (
        INITIAL_ROBOT_JOINT_POS,
        initial_action,
        load_layouts,
        object_pool,
        reset_env,
        reset_params,
    )

    found = {}
    for source in rules.SOURCES:
        episodes = load_episode_jsonl(rules.BENCH / f"tasks/{source}.jsonl")
        layouts = load_layouts(episodes, rules.BENCH / f"tasks/layouts/{source}_layouts.jsonl")
        for episode, layout in zip(episodes, layouts, strict=True):
            found[source, episode.metadata["trial_id"]] = episode, layout
    chosen = [(g, *found[g["source"], g["trial_id"]]) for g in groups]
    pool = object_pool([episode for _, episode, _ in chosen])
    task = "So101Bench-Mixed-v0"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
    cfg.seed = 0
    cfg.scene.robot.init_state.joint_pos = dict(INITIAL_ROBOT_JOINT_POS)
    names = configure_env_cfg_for_object_pool(cfg, pool)
    cfg.events.reset_benchmark_scene.params.update(reset_params(chosen[0][1], chosen[0][2], pool, names))
    env = gym.make(task, cfg=cfg)
    raw = env.unwrapped
    draw_every = raw.cfg.sim.render_interval
    journal = (out / "scenes.jsonl").open("a", encoding="utf-8")
    for row, episode, layout in chosen:
        for kind, scene in row["scenes"].items():
            started = time.monotonic()
            key = f"{row['source']}-{row['trial_id']}-{kind}"
            params = reset_params(episode, rules.layout_for(layout, scene["at"]), pool, names)
            raw.event_manager.get_term_cfg("reset_benchmark_scene").params.update(params)
            reset_env(env)
            hold = initial_action(env)
            for _ in range(SETTLE_STEPS):
                obs, *_ = env.step(hold)
            for camera in ("overhead", "wrist"):
                picture = obs["visual"][f"rgb_{camera}"][0, ..., :3].detach().cpu().numpy().astype("uint8")
                Image.fromarray(picture).save(out / f"{key}-{camera}.png")
            slot = {n: names[pool.index(n)] for n in episode.objects}
            place = lambda n: raw.scene[slot[n]].data.root_pos_w[0].detach().cpu().numpy() - raw.scene.env_origins[0].cpu().numpy()
            settled = {n: place(n) for n in episode.objects}
            x, y, yaw = scene["try_pose"]
            height = float(settled[row["target"]][2]) + DROP_M
            _write_pose(raw, raw.scene[slot[row["target"]]], 0, (x, y, height), _yaw_quat(yaw, raw.device), asset_name=slot[row["target"]])
            # No pictures are needed while the benchmark waits for the scene to hold still.
            raw.cfg.sim.render_interval = 10**9
            success, ended, last = False, False, settled
            for step in range(1, CONFIRM_STEPS + 1):
                last = {n: place(n) for n in episode.objects}
                _, _, terminated, truncated, info = env.step(hold)
                if bool(terminated.any() or truncated.any()):
                    success, ended = bool(info["log"].get("Episode_Termination/success", 0.0) > 0.0), True
                    break
            raw.cfg.sim.render_interval = draw_every
            shift = lambda n, start: round(float(((last[n][:2] - start) ** 2).sum() ** 0.5) * 1000, 1)
            result = {
                "key": key,
                "kind": kind,
                "success": success,
                "ended_early": ended,
                "failure": None if success else (getattr(raw, "_so101_failure_reasons", None) or ["none"])[0],
                "steps": step,
                "target_slid_mm": shift(row["target"], (x, y)),
                "target_rose_mm": round(float(last[row["target"]][2] - settled[row["target"]][2]) * 1000, 1),
                "others_moved_mm": {n: shift(n, settled[n][:2]) for n in episode.objects if n != row["target"]},
                "layout_error_mm": {n: round(float(((settled[n][:2] - scene["at"][n][:2]) ** 2).sum() ** 0.5) * 1000, 1) for n in episode.objects},
                "seconds": round(time.monotonic() - started, 1),
            }
            journal.write(json.dumps(result, ensure_ascii=False) + "\n")
            journal.flush()
    (out / "done").write_text("ok", encoding="utf-8")
    env.close()
    app.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=int, default=None, help="only this many groups, for a trial")
    parser.add_argument("--limit_s", type=int, default=1500)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    groups = [g for g in json.loads(args.groups.read_text(encoding="utf-8")) if "scenes" in g][: args.first]
    if args.child:
        child(groups, args.out)
        return
    smoke.protect_owner()
    out = args.out.resolve()
    command = [__file__, "--child", "--groups", str(args.groups.resolve()), "--out", str(out)]
    ran = smoke.supervise(command + (["--first", str(args.first)] if args.first else []), out, args.limit_s)
    (out / "run.json").write_text(json.dumps(ran, indent=1), encoding="utf-8")
    rows = [json.loads(line) for line in (out / "scenes.jsonl").read_text(encoding="utf-8").splitlines()] if (out / "scenes.jsonl").exists() else []
    print("finished" if (out / "done").exists() else "NOT FINISHED", len(rows), "scenes", ran["wall_s"], "s", ran["peak"])
    for r in rows:
        print("agrees  " if r["success"] == (r["kind"] != "blocked") else "DISAGREE", r["key"], r["success"], r["failure"], "slid", r["target_slid_mm"], "rose", r["target_rose_mm"], "others", max(r["others_moved_mm"].values()), r["seconds"], "s")


if __name__ == "__main__":
    main()
