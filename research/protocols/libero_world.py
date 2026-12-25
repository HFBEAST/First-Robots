"""LIBERO (Liu et al. 2023) and a public SmolVLA policy on this Windows machine, for a comparison outside our own scene (PD-20261225-32).

LeRobot offers LIBERO on Linux only. Nothing in it needs Linux: robosuite 1.4 wants a second copy of mujoco.dll, Linux rendering and /tmp,
all stepped around here without changing an installed file. Everything stays in research/external/libero, ignored by git.
"""
import ctypes
from functools import lru_cache
import gc
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from multiprocessing import get_context
from multiprocessing.connection import wait
import os
from pathlib import Path
import sys
import time
import traceback
from types import ModuleType

import numpy as np

HOME = Path(__file__).resolve().parents[2] / "research/external/libero"


def ready():
    """Call before anything imports LIBERO or robosuite."""
    os.environ.update(LIBERO_CONFIG_PATH=str(HOME / "config"), MUJOCO_GL="glfw", HF_HOME=str(HOME / "hf"), HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      NUMBA_CACHE_DIR=str(HOME / "numba"))
    place = Path(find_spec("robosuite").origin).with_name("macros.py")  # Its settings, loaded first and changed before anyone reads them.
    spec = spec_from_file_location("robosuite.macros", place)
    settings = sys.modules[spec.name] = module_from_spec(spec)
    spec.loader.exec_module(settings)
    settings.MUJOCO_GPU_RENDERING, settings.FILE_LOGGING_LEVEL = False, None  # Else it asks for EGL and writes to /tmp.
    real = ctypes.WinDLL
    ctypes.WinDLL = lambda name, *a, **k: None if str(name).endswith("mujoco.dll") else real(name, *a, **k)
    try:
        import robosuite  # noqa: F401
    finally:
        ctypes.WinDLL = real
    import libero.libero as root
    root._assets_path_cache = str(HOME / "assets")


class Policy:
    """SmolVLA fine-tuned on LIBERO, HuggingFaceVLA/smolvla_libero, unchanged. Called with many observations at once."""

    def __init__(self):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        home, words = HOME / "smolvla_libero", str(HOME / "smolvlm2_words")
        config = PreTrainedConfig.from_pretrained(home)
        config.vlm_model_name, config.load_vlm_weights, config.device = words, False, "cuda"  # The checkpoint holds all weights itself.
        self.torch, self.config = torch, config
        self.net = SmolVLAPolicy.from_pretrained(home, config=config).eval()
        self.before, self.after = make_pre_post_processors(config, home, preprocessor_overrides=dict(
            tokenizer_processor=dict(tokenizer_name=words), device_processor=dict(device="cuda")))

    def __call__(self, looks):
        """looks: dicts with image, image2 (uint8 HWC, upright), state, task, draw. Same draw and same look, same action."""
        torch, config = self.torch, self.config
        batch = {f"observation.images.{k}": torch.from_numpy(np.stack([o[k] for o in looks])).permute(0, 3, 1, 2).float() / 255 for k in ("image", "image2")}
        batch |= {"observation.state": torch.from_numpy(np.stack([o["state"] for o in looks])), "task": [o["task"] for o in looks]}
        noise = np.stack([np.random.default_rng(o["draw"]).standard_normal((config.chunk_size, config.max_action_dim), np.float32) for o in looks])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):  # A third faster, actions change by about 0.01 of their range.
            out = self.net.predict_action_chunk(self.before(batch), noise=torch.from_numpy(noise).cuda())
            return self.after(out.flatten(0, 1)).reshape(out.shape).float().cpu().numpy()


def episode(job, ask):
    """One run of LIBERO as LeRobot plays it. job: suite, task, init, draw, hold (actions carried out per look). ask(look) -> actions."""
    from lerobot.sim.integrations.libero import LiberoEnv, canonical_observation

    suite = suite_of(job["suite"])
    env = LiberoEnv(suite, job["task"], job["suite"], obs_type="pixels_agent_pos", episode_index=job["init"])
    try:
        seen, _ = env.reset(seed=job["init"])
        for step in range(env._max_episode_steps):
            if step % job["hold"] == 0:
                look = canonical_observation(seen)
                plan = ask(dict(image=look["observation.images.image"], image2=look["observation.images.image2"], state=look["observation.state"],
                                task=env.task_description, draw=[job["draw"], step]))
            seen, _, _, _, info = env.step(plan[step % job["hold"]].astype(float))
            if info["is_success"]:
                return dict(job, ok=True, steps=step + 1)
        return dict(job, ok=False, steps=step + 1)
    finally:
        env.close()


@lru_cache(None)
def suite_of(name):
    from lerobot.sim.integrations.libero import _get_suite
    return _get_suite(name)


def tidy():
    """Give back what building a scene left behind: MuJoCo keeps the decoded pictures of every object, Windows the pages nobody uses."""
    import mujoco

    mujoco.mj_clearCache(mujoco.mj_getCache())
    gc.collect()
    if sys.platform == "win32":
        ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(-1))


def starts():
    """LIBERO's start positions as plain arrays, so that the workers need no torch (0.9 GB each). Needs torch once, in the main process."""
    import torch
    import yaml
    from libero.libero import get_libero_path

    old, new = Path(get_libero_path("init_states")), HOME / "init"
    for f in old.glob("libero_object/*.pruned_init") if old != new else ():
        to = new / f.parent.name / (f.name + ".npy")
        if not to.exists():
            to.parent.mkdir(parents=True, exist_ok=True)
            np.save(to, np.asarray(torch.load(f, weights_only=False)))
    config = HOME / "config/config.yaml"
    config.write_text(yaml.safe_dump(yaml.safe_load(config.read_text(encoding="utf-8")) | dict(init_states=str(new))), encoding="utf-8")


def work(pipe):
    sys.modules["torch"] = ModuleType("torch")  # LIBERO imports it and never uses it here.
    os.environ["LEROBOT_SIM_REQUIRE_NUMPY"] = "1"
    ready()

    def ask(look):
        pipe.send(("look", look))
        return pipe.recv()
    while (task := pipe.recv()) is not None:
        play, job = task
        try:
            pipe.send(("done", play(job, ask)))
        except Exception:
            pipe.send(("done", dict(error=traceback.format_exc(), job=job)))


GATHER = .25  # Seconds. A look costs the policy half a second, alone or with eleven others; ten steps of simulation take less than this.


def run(play, jobs, policy, workers=12):
    """play(job, ask) for every job in worker processes; all of them ask the one policy on the graphics card together."""
    starts()
    if sys.platform == "win32":
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)  # The workers inherit it: whoever uses the computer goes first.
    ways = get_context("spawn")
    left, out, idle, hands = list(enumerate(jobs))[::-1], [None] * len(jobs), [], {}
    for _ in range(min(workers, len(jobs))):
        mine, theirs = ways.Pipe()
        p = ways.Process(target=work, args=(theirs,), daemon=True)
        p.start()
        idle.append((mine, p))
    team = list(idle)
    try:
        while left or hands:
            while left and idle:
                (pipe, p), (k, job) = idle.pop(), left.pop()
                pipe.send((play, job))
                hands[pipe] = p, k
            looks, waiting, until = [], set(hands), None
            while waiting and (until is None or time.time() < until):
                for pipe in wait(list(waiting), None if until is None else max(until - time.time(), 0)):
                    waiting.discard(pipe)
                    kind, what = pipe.recv()
                    if kind == "look":
                        looks.append((pipe, what))
                    else:
                        p, k = hands.pop(pipe)
                        out[k] = what
                        idle.append((pipe, p))
                until = until or time.time() + GATHER
            if looks:
                for (pipe, _), plan in zip(looks, policy([w for _, w in looks])):
                    pipe.send(plan)
    finally:
        for pipe, p in team:
            try:
                pipe.send(None)
            except OSError:
                pass
        for _, p in team:
            p.join(5)
            if p.is_alive():
                p.terminate()
    return out
