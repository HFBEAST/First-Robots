"""A small ACT policy (Zhao et al. 2023, LeRobot's code unchanged) trained on act_demos, and one simulated run of it.

    research/.venvs/act-py312/Scripts/python.exe -m research.protocols.act_model demos-20261700 a 20000 [--eyes [--things]]   # data, name, steps

Two versions. Both get the six joint angles now and which part to grip, and give the joint commands of the next CHUNK ticks.
  told   where the cameras saw the mug before the start
  eyes   nothing about the mug, only the colour pictures of both cameras now (act_eyes)
Neither knows anything of the planner, its phases, the tray's edges or other things on the table.
"""
from functools import lru_cache
import json
import math
import sys
import time

import mujoco
import numpy as np

from research.protocols.act_demos import OUT, PARTS, TICK, TRAY

CHUNK, TICKS = 20, 260  # Two seconds of commands at a time. Demonstrations take 241 ticks.
VIEWS = ("observation.images.left", "observation.images.right")


def mug_row(xy_m, yaw, part):
    a = math.radians(yaw)
    return [10 * (xy_m[0] - .355), 10 * xy_m[1], math.cos(a), math.sin(a), 1. if part == PARTS[1] else -1.]


def network(eyes=False):
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from torchvision.ops.misc import FrozenBatchNorm2d

    from research.protocols.act_eyes import SIZE

    inputs = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(7,))}
    if eyes:
        inputs |= {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, *SIZE)) for k in VIEWS}
    else:
        inputs["observation.environment_state"] = PolicyFeature(type=FeatureType.ENV, shape=(4,))
    net = ACTPolicy(ACTConfig(
        input_features=inputs, output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        chunk_size=CHUNK, n_action_steps=CHUNK, pretrained_backbone_weights=None, device="cpu",
        dim_model=256, dim_feedforward=1024, use_vae=False, dropout=0.))  # One demonstration per layout and grasp: nothing for the VAE to explain.

    def renorm(module):
        """Without downloaded ImageNet weights a frozen batch norm does nothing, so group norm, as in Diffusion Policy (Chi et al. 2023)."""
        for name, child in module.named_children():
            if isinstance(child, FrozenBatchNorm2d):
                setattr(module, name, torch.nn.GroupNorm(child.weight.numel() // 16, child.weight.numel()))
            else:
                renorm(child)
    renorm(net)
    return net


def tint(pictures):
    """uint8 pictures to the numbers the network gets."""
    return (pictures.float() / 255 - .45) / .25


def train(data, name, steps, *, eyes=False, seen_file="seen", noise=.01, handle_share=.3, seed=0):
    import torch

    batch, lr = (96, 2e-4) if eyes else (512, 3e-4)
    torch.manual_seed(seed)
    d = np.load(OUT / f"{data}.npz")
    q, a, ends = d["qpos"][:, :6], d["action"], d["ends"]
    episode = np.repeat(np.arange(len(ends)), np.diff(ends, prepend=0))
    told = np.array([mug_row((p[0] / 1000, p[1] / 1000), p[2], PARTS[k]) for p, k in zip(d["pose"], d["part"])], np.float32)[episode]
    stats = dict(q_mean=q.mean(0), q_std=q.std(0) + 1e-4, a_mean=a.mean(0), a_std=a.std(0) + 1e-4)
    held_out, handle = np.arange(len(ends)) % 20 == 0, d["part"][episode] == 1
    weight = np.where(handle, handle_share / max(handle.sum(), 1), (1 - handle_share) / max((~handle).sum(), 1)) * ~held_out[episode]
    cuda = lambda x, t=torch.float32: torch.as_tensor(x, dtype=t, device="cuda")
    Q, A, E = cuda((q - stats["q_mean"]) / stats["q_std"]), cuda((a - stats["a_mean"]) / stats["a_std"]), cuda(told)
    last, ahead = cuda(ends[episode] - 1, torch.long), torch.arange(CHUNK, device="cuda")
    scale, no_pad = cuda(noise / stats["q_std"]), torch.zeros(batch, CHUNK, dtype=torch.bool, device="cuda")
    at = cuda(np.load(OUT / f"{data}-at.npy") if eyes else np.arange(len(q)), torch.long)  # Rows that have a picture.
    seen = torch.as_tensor(np.load(OUT / f"{data}-{seen_file}.npy"), device="cuda") if eyes else None
    w, test = cuda(weight)[at], torch.nonzero(cuda(held_out[episode], torch.bool)[at])[:, 0]
    net = network(eyes).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4, fused=True)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.05)

    def rows(k, jitter=0.):  # After the end of a demonstration the arm holds its last command.
        i = at[k]
        out = {"observation.state": torch.cat([Q[i] + jitter * torch.randn_like(Q[i]), E[i, 4:]], 1),
               "action": A[torch.minimum(i[:, None] + ahead, last[i][:, None])], "action_is_pad": no_pad[:len(i)]}
        if eyes:
            return out | {name: tint(seen[k, v]) for v, name in enumerate(VIEWS)}
        return out | {"observation.environment_state": E[i, :4]}

    def loss_of(b):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=eyes):
            return net(b)[0]

    log, begin = [], time.time()
    for k in range(1, steps + 1):
        net.train()
        loss = loss_of(rows(torch.multinomial(w, batch, replacement=True), scale))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        plan.step()
        if k % (steps // 8) == 0:
            net.eval()
            with torch.no_grad():
                val = float(np.mean([loss_of(rows(test[torch.randint(len(test), (batch,), device="cuda")])).item() for _ in range(20)]))
            log.append(dict(step=k, loss=round(loss.item(), 5), held_out=round(val, 5), s=round(time.time() - begin)))
            print(json.dumps(log[-1]), flush=True)
    torch.save(dict(weights={k: v.cpu() for k, v in net.state_dict().items()}, stats=stats, log=log, data=data, steps=steps, eyes=eyes,
                    demos=int((~held_out).sum())), OUT / f"{name}.pt")


@lru_cache(1)
def policy(name):
    import torch

    torch.set_num_threads(1)
    saved = torch.load(OUT / f"{name}.pt", weights_only=False)  # Written by train() on this machine.
    net = network(saved["eyes"])
    net.load_state_dict(saved["weights"])
    net.eval()
    st = saved["stats"]

    def chunk(qpos, row, pictures=None):
        batch = {"observation.state": torch.tensor(np.r_[(qpos - st["q_mean"]) / st["q_std"], row[4]], dtype=torch.float32)[None]}
        if saved["eyes"]:
            batch |= {name: tint(torch.from_numpy(pictures[v].copy()))[None] for v, name in enumerate(VIEWS)}
        else:
            batch["observation.environment_state"] = torch.tensor(row[:4], dtype=torch.float32)[None]
        with torch.inference_mode():
            out = net.predict_action_chunk(batch)
        return out[0].numpy() * st["a_std"] + st["a_mean"]

    def gist(pictures):
        """What the network itself makes of the two pictures: mean picture feature per camera, for the familiarity check."""
        with torch.inference_mode():
            return torch.cat([net.model.backbone(tint(pictures[:, v]))["feature_map"].mean((2, 3)) for v in range(2)], 1).numpy()
    chunk.eyes, chunk.gist = saved["eyes"], gist
    return chunk


def rollout(act, told, part, world, things=(), tray=TRAY, colours=None, shift=None, wipe=None):
    """The policy is told where the mug is; the simulated `world` = (xy in m, yaw) can differ. A policy with eyes gets pictures of
    that world instead, with `colours` of the things and a camera `shift`, and changed by `wipe` (act_erase.Wipe) if there is one. Same
    contact rules and final checks as the planner.
    Returns dict(ok, reason, contact, touched, trace, tick)."""
    from first_robots import grasping, mug, tray as tray_model
    from research.protocols import act_eyes

    model, data, task = act_eyes.table(world[0], world[1], things, tray, colours, shift)
    eyes = act_eyes.Eyes(model) if getattr(act, "eyes", False) else None
    kind, limits = "handle" if part == PARTS[1] else "body", grasping.robot_limits(model)
    qpos, row = [], mug_row(*told, part)

    def step(ctrl):
        data.ctrl[:] = np.clip(ctrl, limits[:, 0], limits[:, 1])
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        qpos.append(data.qpos.copy())
        hits = mug.contacts(model, data, kind)["forbidden_penetrations"]
        return hits or (["limits"] if not np.isfinite(data.qpos).all() or any(w.number for w in data.warning) else None)

    def finish(ok, reason, hits=(), tick=TICKS):
        for looker in (eyes, wipe):
            if looker:
                looker.close()
        names = sorted({str(n) for h in hits if h != "limits" for n in h[:2]})
        return dict(ok=ok, reason=reason, contact=names, touched=[n for n in names if n.startswith("thing_")], tick=tick, trace=dict(qpos=np.array(qpos)))

    for _ in range(round((task["fixture_settle_s"] + task["motion"]["hold_s"]) / model.opt.timestep)):
        hits = step(data.ctrl.copy())
        if hits:
            return finish(False, "settle", hits, 0)
    before = data.ctrl.copy()
    for tick in range(TICKS):
        if tick % CHUNK == 0:
            seen = [eyes(data)] if eyes else []
            if wipe:
                seen = [wipe(seen[0], data.qpos, len(qpos) - 1)]
            plan = act(data.qpos[:6].copy(), row, *seen)
        for k in range(TICK):
            hits = step(before + (k + 1) / TICK * (plan[tick % CHUNK] - before))
            if hits:
                return finish(False, "contact", hits, tick)
        before = plan[tick % CHUNK]
    for _ in range(round((task["motion"]["final_settle_s"] + task["motion"]["hold_s"]) / model.opt.timestep)):
        hits = step(before)
        if hits:
            return finish(False, "contact", hits)
    end = mug.contacts(model, data, kind)
    resting = end["tray_support_force_n"] > 0 and end["floor_support_force_n"] == end["fixed_jaw_force_n"] == end["moving_jaw_force_n"] == 0
    inside = bool(np.all(tray_model.margin_xy(model, data) >= 0))
    return finish(resting and inside, "finished" if resting and inside else "not in the tray" if not inside else "not released")


def remember(name, data, seen_file="seen"):
    """For act_check's familiarity check: features of the first picture of every demonstration, and the distance that 99 % of them
    have to their nearest neighbour."""
    import torch

    act = policy(name)
    torch.set_num_threads(8)
    d, at, seen = np.load(OUT / f"{data}.npz"), np.load(OUT / f"{data}-at.npy"), np.load(OUT / f"{data}-{seen_file}.npy", mmap_mode="r")
    first = np.searchsorted(at, np.r_[0, d["ends"][:-1]])
    mine = np.concatenate([act.gist(torch.from_numpy(np.array(seen[k]))) for k in np.array_split(first, 20)])
    far = torch.cdist(torch.from_numpy(mine), torch.from_numpy(mine)).fill_diagonal_(np.inf)
    np.savez(OUT / f"{name}-known.npz", features=mine, usual=float(np.quantile(far.min(1).values.numpy(), .99)))


if __name__ == "__main__":
    which = dict(seen_file="seen-things" if "--things" in sys.argv else "seen")
    train(sys.argv[1], sys.argv[2], int(sys.argv[3]), eyes="--eyes" in sys.argv, **which)
    if "--eyes" in sys.argv:
        remember(sys.argv[2], sys.argv[1], **which)
