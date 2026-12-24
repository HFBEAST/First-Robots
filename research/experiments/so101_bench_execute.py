"""Carry out many placements at once in SO-101 Bench and let its own success test decide each one.

Every job names a benchmark episode, where all objects lie, and where the target is set down (by
teleport, no grasp). Jobs of one episode run side by side, without cameras.

    python research/experiments/so101_bench_execute.py --jobs <jobs.json> --out <new dir>
"""

from __future__ import annotations

import argparse
import faulthandler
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


def child(jobs: list[dict], out: Path, width: int) -> None:
    faulthandler.dump_traceback_later(75, repeat=True)  # shows where a silent hang sits
    app = smoke.start_app()
    import gymnasium as gym
    import torch

    import so101_bench.tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    from so101_bench.benchmark import load_episode_jsonl
    from so101_bench.mdp.resets import _write_pose, _yaw_quat
    from so101_bench.tasks.direct.so101_bench.so101_bench_env_cfg import configure_env_cfg_for_object_pool
    from so101_bench.utils.llm_harness import INITIAL_ROBOT_JOINT_POS, initial_action, load_layouts, object_pool, reset_env, reset_params

    found = {}
    for source in rules.SOURCES:
        episodes = load_episode_jsonl(rules.BENCH / f"tasks/{source}.jsonl")
        layouts = load_layouts(episodes, rules.BENCH / f"tasks/layouts/{source}_layouts.jsonl")
        found.update({f"{source}-{e.metadata['trial_id']}": (e, l) for e, l in zip(episodes, layouts, strict=True)})
    groups = list(dict.fromkeys(j["group"] for j in jobs))
    pool = object_pool([found[g][0] for g in groups])
    task = "So101Bench-Mixed-v0"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=width)
    cfg.seed = 0
    cfg.scene.robot.init_state.joint_pos = dict(INITIAL_ROBOT_JOINT_POS)
    cfg.scene.camera_wrist = cfg.scene.camera_overhead = cfg.observations.visual = None
    names = configure_env_cfg_for_object_pool(cfg, pool)
    cfg.events.reset_benchmark_scene.params.update(reset_params(*found[groups[0]], pool, names))
    env = gym.make(task, cfg=cfg)
    raw = env.unwrapped
    raw.cfg.sim.render_interval = 10**9  # only after start-up, which runs this many physics steps at once
    hold = initial_action(env).repeat(width, 1)
    journal = (out / "results.jsonl").open("a", encoding="utf-8")
    for group in groups:
        episode, layout = found[group]
        slot = {n: names[pool.index(n)] for n in episode.objects}
        target = episode.objects[episode.target_object_id]
        for batch in _batched([j for j in jobs if j["group"] == group], width):
            started = time.monotonic()
            term = raw.event_manager.get_term_cfg("reset_benchmark_scene")
            term.params.update(reset_params(episode, layout, pool, names))
            reset_env(env)
            for i, job in enumerate(batch):
                own = {**term.params, **reset_params(episode, rules.layout_for(layout, job["at"]), pool, names)}
                term.func(raw, torch.tensor([i], device=raw.device), **own)
            raw.scene.write_data_to_sim()
            raw.sim.forward()
            for _ in range(SETTLE_STEPS):
                env.step(hold)

            def where(name):
                return (raw.scene[slot[name]].data.root_pos_w - raw.scene.env_origins).detach().cpu().numpy().copy()

            settled = {n: where(n) for n in episode.objects}
            for i, job in enumerate(batch):
                x, y, yaw = job["put"]
                _write_pose(raw, raw.scene[slot[target]], i, (x, y, float(settled[target][i][2]) + DROP_M),
                            _yaw_quat(yaw, raw.device), asset_name=slot[target])
            open_jobs = dict(enumerate(batch))
            for step in range(1, CONFIRM_STEPS + 1):
                last = {n: where(n) for n in episode.objects}
                _, _, terminated, truncated, _ = env.step(hold)
                done = (terminated | truncated).cpu().numpy()
                won = raw.termination_manager.get_term("success").cpu().numpy()
                reasons = list(getattr(raw, "_so101_failure_reasons", None) or ["none"] * width)
                for i in list(open_jobs):
                    if not (done[i] or step == CONFIRM_STEPS):
                        continue
                    job = open_jobs.pop(i)
                    shift = lambda n, start: round(float(((last[n][i][:2] - start) ** 2).sum() ** 0.5) * 1000, 1)
                    journal.write(json.dumps({
                        "key": job["key"], "group": group, "success": bool(won[i]) and bool(done[i]), "steps": step,
                        "failure": None if won[i] and done[i] else str(reasons[i]),
                        "target_slid_mm": shift(target, job["put"][:2]),
                        "target_rose_mm": round(float(last[target][i][2] - settled[target][i][2]) * 1000, 1),
                        "others_moved_mm": {n: shift(n, settled[n][i][:2]) for n in episode.objects if n != target},
                        "layout_error_mm": max(round(float(((settled[n][i][:2] - job["at"][n][:2]) ** 2).sum() ** 0.5) * 1000, 1) for n in episode.objects),
                    }, ensure_ascii=False) + "\n")
                if not open_jobs:
                    break
            journal.flush()
            print(group, len(batch), "jobs", round(time.monotonic() - started, 1), "s", flush=True)
    (out / "done").write_text("ok", encoding="utf-8")
    env.close()
    app.close()


def _batched(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=6, help="placements simulated side by side")
    parser.add_argument("--limit_s", type=int, default=1500)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if args.child:
        child(json.loads(args.jobs.read_text(encoding="utf-8")), args.out, args.width)
        return
    smoke.protect_owner()
    out = args.out.resolve()
    ran = smoke.supervise([__file__, "--child", "--jobs", str(args.jobs.resolve()), "--out", str(out), "--width", str(args.width)], out, args.limit_s)
    (out / "run.json").write_text(json.dumps(ran, indent=1), encoding="utf-8")
    file = out / "results.jsonl"
    rows = rules.read_jsonl(file) if file.exists() else []
    print("finished" if (out / "done").exists() else "NOT FINISHED", len(rows), "placements,", sum(r["success"] for r in rows), "succeed,", ran["wall_s"], "s", ran["peak"])


if __name__ == "__main__":
    main()
