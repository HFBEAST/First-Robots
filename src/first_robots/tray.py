"""One known, axis-aligned, shallow tray on the virtual table. SI units."""
import mujoco
import numpy as np

HALF = np.array([.105, .076])
WALL = .005
BED = .004
TOP = .014


def add_tray(spec, xy):
    if np.shape(xy) != (2,) or not np.isfinite(xy).all():
        raise ValueError("托盘场景需要有限的平面坐标")
    x, y = xy
    a, b = HALF

    def box(name, center, size, color):
        geom = spec.worldbody.add_geom()
        geom.name = "tray_" + name
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.pos = center
        geom.size = size
        geom.rgba = [*color, 1]

    box("base", [x, y, BED/2], [a, b, BED/2], [.39, .80, .69])
    z, h = (TOP + BED)/2, (TOP - BED)/2
    for sign in (-1, 1):
        box(f"x{sign}", [x + sign*(a - WALL/2), y, z], [WALL/2, b, h], [.06, .48, .40])
        box(f"y{sign}", [x, y + sign*(b - WALL/2), z], [a - WALL, WALL/2, h], [.06, .48, .40])


def margin_xy(model, data):
    """Clearance from the full projection of the cylinder base to the four inner walls."""
    base = data.geom("body_base")
    radius, height = model.geom("body_base").size[:2]
    axis = base.xmat.reshape(3, 3)[:2, 2]
    extent = radius * np.sqrt(np.maximum(0, 1 - axis**2)) + height * np.abs(axis)
    return HALF - WALL - np.abs(base.xpos[:2] - data.geom("tray_base").xpos[:2]) - extent


def locate(clouds, mug_center, mug_radius):
    """Fit each view independently. The fixture's XY is never an input."""
    views = []
    for points in clouds:
        low = points[(points[:, 2] < 2*TOP) &
                     (np.linalg.norm(points[:, :2] - mug_center, axis=1) > mug_radius)]
        rim = low[low[:, 2] > (BED + TOP)/2, :2]
        if not len(rim):
            raise ValueError("未识别到托盘，请让托盘完整进入两台相机的视野")
        lo, hi = rim.min(axis=0), rim.max(axis=0)
        center = (lo + hi)/2
        if np.any(hi - lo < 2*(HALF - WALL)) or np.any(hi - lo > 2*HALF + WALL):
            raise ValueError("托盘边界不完整或尺寸不符，请检查遮挡和托盘数量")
        # Require separate evidence on all four sides away from the corners.
        for axis in (0, 1):
            middle = rim[np.abs(rim[:, 1-axis] - center[1-axis]) < HALF[1-axis] - WALL]
            for sign in (-1, 1):
                if not np.any(sign * (middle[:, axis] - center[axis]) >= HALF[axis] - WALL):
                    raise ValueError("托盘边缘受遮挡，请露出四边")
        inside = low[np.all(np.abs(low[:, :2] - center) < (HALF - WALL)/2, axis=1)]
        if not len(inside) or not np.all((inside[:, 2] > BED/2) & (inside[:, 2] < (BED + TOP)/2)):
            raise ValueError("无法确认托盘底面，请检查放置空间")
        views.append(dict(center_xy_m=center.tolist(), span_m=(hi-lo).tolist(), rim=len(rim), bed=len(inside)))
    centers = np.array([v["center_xy_m"] for v in views])
    if len(views) != 2 or np.any(np.ptp(centers, axis=0) > WALL):
        raise ValueError("双相机的托盘位置不一致，请固定托盘后重新观察")
    return dict(center_xy_m=centers.mean(axis=0).tolist(), views=views, bed_height_prior_m=BED)
