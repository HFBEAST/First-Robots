"""Single known mug on an otherwise unchanged table. Estimate only from paired depth."""
import copy
import json
from pathlib import Path

import mujoco
import numpy as np

from . import mug, tray
from .depth import add_fixed_cameras, unproject_pixels
from .perception import depth_foreground
from .visual_grasping import capture_settled_pairs

CAMERAS = Path("config/sim_depth_observation.json")
VERSION = "mug-paired-depth-v1"
TRAY_VERSION = "mug-tray-paired-depth-v1"


def capture_mug_depth(task, source_xy_m, yaw):
    """Only this virtual sensor needs the fixture's physical starting pose."""
    task = copy.deepcopy(task)
    task["cylinder"]["initial_center_world_m"][:2] = source_xy_m
    observation = json.loads(CAMERAS.read_text(encoding="utf-8"))
    observation["scene_version"] = TRAY_VERSION if "tray_xy_m" in task else VERSION
    spec = mujoco.MjSpec.from_file(task["model"])
    add_fixed_cameras(spec, observation)
    empty = spec.compile()
    model, data = mug.scene(task["model"], task, yaw, scene_spec=spec)
    # Keep depth-buffer near/far scaling independent of the inserted mug.
    model.stat.extent = empty.stat.extent
    return capture_settled_pairs(empty, mujoco.MjData(empty), model, data, task["fixture_settle_s"],
                                 observation, lambda m, d: mug.contacts(m, d, "handle"))


def _mug_clouds(pairs, with_tray):
    if len(pairs) != 2 or {cur.frame_id for _, cur, _ in pairs} != {"fixed_depth_01", "fixed_depth_02"}:
        raise ValueError("需要两个不同的固定相机视角")
    clouds, counts = [], {}
    version = TRAY_VERSION if with_tray else VERSION
    for before, after, cal in pairs:
        if after.scene_version != version:
            raise ValueError("杯子场景版本不一致")
        mask, components = depth_foreground(before, after, cal)
        if not with_tray and len(components) != 1:
            raise ValueError(f"{after.frame_id} 无法分离单只杯子")
        points = unproject_pixels(after, cal, np.column_stack(np.nonzero(mask)[::-1]))
        clouds.append(points)
        counts[after.frame_id] = dict(foreground=len(points))
    full = clouds
    if with_tray:
        clouds = [cloud[cloud[:, 2] > 2*tray.TOP] for cloud in full]
        if not all(map(len, clouds)):
            raise ValueError("无法观测杯子，请检查双相机视野")
    return version, full, clouds, counts


def _rim_center(clouds):
    all_points = np.vstack(clouds)
    half_height = mug.HANDLE_HALF_SIZE[2]
    # The rim extends above the entire handle. Use the upper half of that gap.
    top = all_points[:, 2].max()
    rim = all_points[all_points[:, 2] > top - (.055 - half_height) / 2, :2]
    low, high = rim.min(axis=0), rim.max(axis=0)
    inner = mug.WALL_RADIUS - mug.WALL_HALF_WIDTH
    outer = (mug.WALL_RADIUS + mug.WALL_HALF_WIDTH) / np.cos(np.pi / 24)
    if np.any(high - low < 2 * inner) or np.any(high - low > 2 * outer):
        raise ValueError("杯沿轮廓与当前杯型不符")
    return (low + high) / 2, low, high, len(rim)


def estimate_mug(pairs, *, with_tray=False):
    """No pose, geometry ID, controller or simulator state in the inputs."""
    version, full, clouds, counts = _mug_clouds(pairs, with_tray)
    half_depth, half_width, _ = mug.HANDLE_HALF_SIZE
    center, low, high, rim_points = _rim_center(clouds)
    votes = []
    for cloud, (_, cur, _) in zip(clouds, pairs, strict=True):
        xy = cloud[:, :2] - center
        # The grip starts beyond the body and the inner bridge.
        grip = xy[np.linalg.norm(xy, axis=1) >= mug.HANDLE_OFFSET - half_depth]
        if not len(grip):
            raise ValueError("缺少杯把观测，请重新观察")
        direction = grip.mean(axis=0)
        candidates = []
        for yaw, axis in ((0, (1, 0)), (90, (0, 1)), (180, (-1, 0))):
            forward = direction @ axis
            lateral = direction @ (-axis[1], axis[0])
            if mug.HANDLE_OFFSET - half_depth <= forward <= mug.HANDLE_OFFSET + half_depth and abs(lateral) <= half_width:
                candidates.append(yaw)
        if len(candidates) != 1:
            raise ValueError("杯把方向不在当前支持范围内")
        votes.append(candidates[0])
        counts[cur.frame_id].update(handle=len(grip), direction_deg=candidates[0])
    if votes[0] != votes[1]:
        raise ValueError("两台相机的杯把方向不一致")
    result = dict(source=version, center_xy_m=center.tolist(), yaw=votes[0], cameras=counts,
                  rim_span_m=(high - low).tolist(), rim_points=rim_points)
    if with_tray:
        result["tray"] = tray.locate(full, center, np.hypot(mug.HANDLE_OFFSET + half_depth, half_width),
                                     mug.WALL_RADIUS + mug.WALL_HALF_WIDTH)
    return result


HEADING_VERSION = "mug-handle-heading-v1"
# Estimator consistency checks for this simulated mug, not adopted sensor or safety thresholds.
HEADING_TOP_BAND_M = .003
HEADING_MIN_POINTS = 30
HEADING_MAX_DISAGREEMENT_DEG = 10.


def estimate_handle_heading(pairs, *, with_tray=False):
    """Optional continuous handle direction. The default three-pose vote in estimate_mug is unchanged.

    Each camera sees the handle's side faces differently, which biases a plain mean of all handle points
    by several degrees. Only the top face of the handle, seen by both elevated cameras, is averaged.
    """
    version, full, clouds, counts = _mug_clouds(pairs, with_tray)
    half_depth, half_width, _ = mug.HANDLE_HALF_SIZE
    center, low, high, rim_points = _rim_center(clouds)
    units = []
    for cloud, (_, cur, _) in zip(clouds, pairs, strict=True):
        xy = cloud[:, :2] - center
        outer = np.linalg.norm(xy, axis=1) >= mug.HANDLE_OFFSET - half_depth
        if not outer.any():
            raise ValueError("缺少杯把观测，请重新观察")
        z = cloud[outer, 2]
        top = xy[outer][z > z.max() - HEADING_TOP_BAND_M]
        if len(top) < HEADING_MIN_POINTS:
            raise ValueError("缺少杯把观测，请重新观察")
        direction = top.mean(axis=0)
        unit = direction / np.linalg.norm(direction)
        forward, lateral = top @ unit, top @ np.array([-unit[1], unit[0]])
        if (not mug.HANDLE_OFFSET - half_depth <= forward.mean() <= mug.HANDLE_OFFSET + half_depth
                or np.abs(lateral).max() > half_width + HEADING_TOP_BAND_M):
            raise ValueError("杯把形状与当前杯型不符")
        units.append(unit)
        counts[cur.frame_id].update(handle_top=len(top),
                                    heading_deg=float(np.degrees(np.arctan2(unit[1], unit[0])) % 360))
    disagreement = float(np.degrees(np.arccos(np.clip(units[0] @ units[1], -1, 1))))
    if disagreement > HEADING_MAX_DISAGREEMENT_DEG:
        raise ValueError("两台相机的杯把方向不一致")
    mean = units[0] + units[1]
    result = dict(source=version, method=HEADING_VERSION, center_xy_m=center.tolist(),
                  heading_deg=float(np.degrees(np.arctan2(mean[1], mean[0])) % 360),
                  camera_disagreement_deg=disagreement, cameras=counts,
                  rim_span_m=(high - low).tolist(), rim_points=rim_points)
    if with_tray:
        result["tray"] = tray.locate(full, center, np.hypot(mug.HANDLE_OFFSET + half_depth, half_width),
                                     mug.WALL_RADIUS + mug.WALL_HALF_WIDTH)
    return result
