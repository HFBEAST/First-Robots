"""Paired-depth foreground and an upright single-cylinder numerical baseline; no control."""
from __future__ import annotations

from collections import deque

import numpy as np

from .depth import CameraCalibration, DepthFrame, unproject_pixels


def depth_foreground(reference: DepthFrame, current: DepthFrame, calibration: CameraCalibration) -> tuple[np.ndarray, list[dict]]:
    """Use a float32 round-off screen, not a physical sensor noise threshold."""
    for frame in (reference, current):
        unproject_pixels(frame, calibration, np.empty((0, 2), dtype=int))
        if not np.isfinite(frame.depth_m).all() or np.any(frame.depth_m <= 0):
            raise ValueError("Paired depth must be finite and positive throughout")
    if reference.source_kind != current.source_kind:
        raise ValueError("Paired depth source kinds differ")
    before, after = reference.depth_m.astype(float), current.depth_m.astype(float)
    budget = 32 * np.finfo(np.float32).eps * np.maximum(1, np.maximum(before, after))
    mask = before - after > budget
    seen = np.zeros_like(mask)
    height, width = mask.shape
    components = []
    for row, column in zip(*np.nonzero(mask)):
        if seen[row, column]:
            continue
        queue = deque([(int(row), int(column))])
        seen[row, column] = True
        pixels = []
        while queue:
            y, x = queue.popleft()
            pixels.append((x, y))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    queue.append((ny, nx))
        positions = np.asarray(pixels)
        lower, upper = positions.min(axis=0), positions.max(axis=0)
        components.append({"pixel_count": len(pixels), "bbox_xywh": [int(lower[0]), int(lower[1]), int(upper[0] - lower[0] + 1), int(upper[1] - lower[1] + 1)]})
    return mask, sorted(components, key=lambda item: item["pixel_count"], reverse=True)


def fit_upright_cylinder_points(points_world_m: np.ndarray, half_height_m: float, support_plane_z_m: float) -> dict:
    """Fit measured XY; Z is explicitly a support/height prior, never measured truth."""
    points = np.asarray(points_world_m, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Cylinder fitting needs finite Nx3 points")
    if not np.isfinite([half_height_m, support_plane_z_m]).all() or half_height_m <= 0:
        raise ValueError("Invalid upright-cylinder height/support prior")
    median_z = float(np.median(points[:, 2]))
    side = points[points[:, 2] < median_z]
    if len(side) < 3:
        raise ValueError("Insufficient lower-height side samples")
    origin = side[:, :2].mean(axis=0)
    xy = side[:, :2] - origin
    matrix = np.column_stack((2 * xy, np.ones(len(xy))))
    solution, _, rank, singular = np.linalg.lstsq(matrix, np.sum(xy ** 2, axis=1), rcond=None)
    if rank != 3:
        raise ValueError("Cylinder side samples do not define a full-rank XY circle")
    radius_squared = float(solution[2] + np.sum(solution[:2] ** 2))
    if not np.isfinite(solution).all() or not np.isfinite(radius_squared) or radius_squared <= 0:
        raise ValueError("Invalid fitted circle")
    center_xy = origin + solution[:2]
    radius = float(np.sqrt(radius_squared))
    residual = float(np.sqrt(np.mean((np.linalg.norm(side[:, :2] - center_xy, axis=1) - radius) ** 2)))
    return {"center_world_m": [float(center_xy[0]), float(center_xy[1]), float(support_plane_z_m + half_height_m)], "z_source": "support_plane_plus_known_half_height_prior", "fitted_radius_m": radius, "circle_radial_rms_m": residual, "matrix_rank": int(rank), "matrix_singular_values": singular.tolist(), "foreground_point_count": len(points), "side_point_count": len(side), "side_selection": "world_z_below_combined_median", "combined_median_z_m": median_z}


def estimate_upright_cylinder(observations: list[tuple[DepthFrame, DepthFrame, CameraCalibration]], half_height_m: float, support_plane_z_m: float) -> dict:
    """Require the two distinct, unambiguous fixed-depth observations of this baseline."""
    if len(observations) != 2 or len({current.frame_id for _, current, _ in observations}) != 2:
        raise ValueError("Two distinct depth cameras are required")
    if len({current.scene_version for _, current, _ in observations}) != 1:
        raise ValueError("Depth cameras have different scene versions")
    points, detections = [], {}
    for reference, current, calibration in observations:
        mask, components = depth_foreground(reference, current, calibration)
        if len(components) != 1:
            raise ValueError(f"{current.frame_id}: expected one foreground component, got {len(components)}")
        rows, columns = np.nonzero(mask)
        points.append(unproject_pixels(current, calibration, np.column_stack((columns, rows))))
        detections[current.frame_id] = components
    return {"detections": detections, "fit": fit_upright_cylinder_points(np.vstack(points), half_height_m, support_plane_z_m)}
