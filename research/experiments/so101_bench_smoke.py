"""Level-1 trial of SO-101 Bench (PD-20261223-24): does the simulator start, see and move here?

Parent mode starts fresh simulator processes one after another, keeps them off the faulty
CPU core 6 and records peak memory. Child mode is one simulator launch. Nothing is imported
from src/, and nothing is learned about task success: the arm only turns its base joint.

    python research/experiments/so101_bench_smoke.py --out <dir> --launches 3
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = ROOT / "research/external"
BENCH = EXTERNAL / "so101_bench"
CACHE = EXTERNAL / "cache"
SETTLE_STEPS = 45
MOVE_STEPS = 60
TURN_RAD = 0.30
TURN_TOLERANCE_RAD = 0.05
MIN_IMAGE_STD = 5.0
BAD_CPUS = {12, 13}
# The owner's other programs share this memory. Do not start, or stop our own simulator, below these.
START_COMMIT_GIB = 14.0
STOP_COMMIT_GIB = 1.5


def judge(proof: dict) -> dict[str, bool]:
    """The pass conditions written in 20261223-so101-bench-check.md before the trial."""
    images = proof.get("images", {})
    return {
        "both_cameras": set(images) == {"overhead", "wrist"}
        and all(i["shape"] == [480, 640, 3] and min(i["std"]) > MIN_IMAGE_STD for i in images.values()),
        "steps_after_settling": proof.get("steps_after_settling", 0) > 45,
        "arm_follows_command": abs(proof.get("turned_rad", 0.0) - TURN_RAD) <= TURN_TOLERANCE_RAD,
        "clean_finish": proof.get("episode_ended_early") is False,
    }


def start_app():
    from isaaclab.app import AppLauncher

    return AppLauncher(
        headless=True,
        enable_cameras=True,
        experience="isaaclab.python.rendering.kit",
        kit_args="--/telemetry/enableAnonymousData=false --/telemetry/enableAnonymousAnalytics=false "
        # Otherwise Kit keeps fetched extensions and textures in the user profile, outside the project.
        f"--/app/extensions/registryCacheFull={(CACHE / 'exts').as_posix()} "
        f"--/rtx-transient/resourcemanager/localTextureCachePath={(CACHE / 'textures').as_posix()}",
    ).app


def child(out: Path, index: int) -> None:
    started = time.monotonic()
    app = start_app()
    app_ready = time.monotonic() - started

    import gymnasium as gym
    import numpy as np
    from PIL import Image

    import so101_bench.tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    from so101_bench.benchmark import load_episode_jsonl
    from so101_bench.tasks.direct.so101_bench.so101_bench_env_cfg import configure_env_cfg_for_object_pool
    from so101_bench.utils.llm_harness import (
        INITIAL_ROBOT_JOINT_POS,
        SimArm,
        load_layouts,
        object_pool,
        reset_env,
        reset_params,
    )

    episodes = load_episode_jsonl(BENCH / "tasks/val_set.jsonl")
    layouts = load_layouts(episodes, BENCH / "tasks/layouts/val_set_layouts.jsonl")
    episode, layout = episodes[index], layouts[index]
    pool = object_pool([episode])
    task = "So101Bench-Mixed-v0"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
    cfg.seed = 0
    cfg.scene.robot.init_state.joint_pos = dict(INITIAL_ROBOT_JOINT_POS)
    names = configure_env_cfg_for_object_pool(cfg, pool)
    params = reset_params(episode, layout, pool, names)
    cfg.events.reset_benchmark_scene.params.update(params)
    env = gym.make(task, cfg=cfg)
    env.unwrapped.event_manager.get_term_cfg("reset_benchmark_scene").params.update(params)
    obs = reset_env(env)
    env_ready = time.monotonic() - started

    arm = SimArm(env, episode, out, obs)
    ended = any(arm.step() for _ in range(SETTLE_STEPS))
    before, still = arm.joints(), arm.images()
    first = float(arm.action[0, 0])
    moving = time.monotonic()
    for step in range(MOVE_STEPS):
        arm.action[0, 0] = first + TURN_RAD * min(1.0, (step + 1) / (MOVE_STEPS * 0.6))
        ended = arm.step() or ended
    wall = time.monotonic() - moving
    after, moved = arm.joints(), arm.images()
    for name in moved:
        Image.fromarray(still[name]).save(out / f"{name}_settled.png")
        Image.fromarray(moved[name]).save(out / f"{name}_moved.png")
    arm.video.close()
    proof = {
        "episode": index,
        "instruction": episode.instruction,
        "objects": list(episode.objects),
        "images": {
            n: {
                "shape": list(moved[n].shape),
                "std": [round(float(still[n].std()), 2), round(float(moved[n].std()), 2)],
                "mean_change": round(float(np.abs(moved[n].astype(int) - still[n].astype(int)).mean()), 2),
            }
            for n in moved
        },
        "steps_after_settling": arm.step_id - SETTLE_STEPS,
        "turned_rad": round(float(after[0] - before[0]), 4),
        "episode_ended_early": bool(ended),
        "app_ready_s": round(app_ready, 1),
        "env_ready_s": round(env_ready, 1),
        "sim_s_per_wall_s": round(MOVE_STEPS * arm.control_dt / wall, 3),
    }
    # Kit can hide a Python error behind exit code 0, so the proof file is the evidence.
    (out / "proof.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding="utf-8")
    env.close()
    app.close()


def free_commit_gib() -> float:
    """Memory Windows can still promise to programs; at zero, any program may fail."""
    fields = ("total", "avail", "total_commit", "avail_commit", "total_virtual", "avail_virtual", "extended")

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *((f, ctypes.c_ulonglong) for f in fields)]

    status = Status()
    status.length = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return round(status.avail_commit / 2**30, 2)


def gpu_used_mib() -> int:
    shown = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True
    )
    return int(shown.stdout.split()[0])


def supervise(command: list[str], out: Path, limit_s: int) -> dict:
    """Run one simulator process off core 6, stop it if memory runs out, and report the peaks."""
    import psutil

    out.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        OMNI_KIT_ACCEPT_EULA="YES",  # accepted by the owner, PD-20261223-24
        OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA="1",
        PYTHONUTF8="1",
        WARP_CACHE_PATH=str(CACHE / "warp"),
        OPTIX_CACHE_PATH=str(CACHE / "optix"),
        TORCH_HOME=str(CACHE / "torch"),
        HF_HOME=str(CACHE / "hf"),
    )
    base = {
        "gpu_mib": gpu_used_mib(),
        "free_ram_gib": round(psutil.virtual_memory().available / 2**30, 1),
        "free_commit_gib": free_commit_gib(),
    }
    peak = {"gpu_mib": 0, "process_gib": 0.0, "lowest_free_ram_gib": 1e9, "lowest_free_commit_gib": 1e9}
    started, timed_out, done = time.monotonic(), False, threading.Event()
    stopped_for_memory = threading.Event()
    with (out / "console.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-X", "faulthandler", *command],
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=out,
        )

        def watch() -> None:
            while not done.wait(1.0):
                try:
                    tree = [psutil.Process(process.pid), *psutil.Process(process.pid).children(recursive=True)]
                    used = sum(p.memory_info().private for p in tree) / 2**30
                except psutil.Error:
                    continue
                peak["gpu_mib"] = max(peak["gpu_mib"], gpu_used_mib())
                peak["process_gib"] = max(peak["process_gib"], round(used, 2))
                free = round(psutil.virtual_memory().available / 2**30, 2)
                peak["lowest_free_ram_gib"] = min(peak["lowest_free_ram_gib"], free)
                commit = free_commit_gib()
                peak["lowest_free_commit_gib"] = min(peak["lowest_free_commit_gib"], commit)
                if commit < STOP_COMMIT_GIB:
                    stopped_for_memory.set()
                    for one in reversed(tree):
                        one.kill()

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            process.wait(limit_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            for one in psutil.Process(process.pid).children(recursive=True):
                one.kill()
            process.kill()
            process.wait()
        done.set()
        watcher.join()
    return {
        "exit_code": process.returncode,
        "timed_out": timed_out,
        "stopped_for_memory": stopped_for_memory.is_set(),
        "wall_s": round(time.monotonic() - started, 1),
        "before": base,
        "peak": peak,
    }


def launch(out: Path, index: int, limit_s: int) -> dict:
    ran = supervise([__file__, "--child", "--out", str(out), "--episode", str(index)], out, limit_s)
    file = out / "proof.json"
    proof = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    checks = judge(proof)
    return {"passed": bool(proof) and all(checks.values()) and not ran["timed_out"], "checks": checks, **ran, "proof": proof}


def protect_owner() -> None:
    """Keep this process tree off the faulty core and refuse to start without spare memory."""
    import psutil

    me = psutil.Process()
    me.cpu_affinity([c for c in me.cpu_affinity() if c not in BAD_CPUS])
    free = free_commit_gib()
    if free < START_COMMIT_GIB:
        raise SystemExit(f"NOT STARTED: {free} GiB of commit memory free, {START_COMMIT_GIB} needed. Close large programs.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--launches", type=int, default=1)
    parser.add_argument("--limit_s", type=int, default=1500)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if args.child:
        child(args.out, args.episode)
        return
    protect_owner()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for number in range(1, args.launches + 1):
        rows.append(launch(args.out.resolve() / f"launch{number}", args.episode, args.limit_s))
        (args.out / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
        if not rows[-1]["passed"]:
            break
    print("PASSED" if len(rows) == args.launches and all(r["passed"] for r in rows) else "NOT PASSED")


if __name__ == "__main__":
    main()
