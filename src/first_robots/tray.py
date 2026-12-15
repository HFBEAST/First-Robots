"""One known, axis-aligned, shallow tray on the virtual table. SI units."""
import mujoco
import numpy as np

HALF = np.array([.105, .076])
WALL = .005
BED = .004
TOP = .014
TILE_HALF = .040
TILE_HEIGHTS = (.004, .008)


def add_tray(spec, xy, tile=None):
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
    if tile is not None:
        tile_x, height = tile
        if height not in TILE_HEIGHTS or not np.isfinite(tile_x) or abs(tile_x - x) + TILE_HALF > a - WALL:
            raise ValueError("方块厚度须为 4 或 8 mm，且完整放在托盘内")
        box("tile", [tile_x, y, BED + height/2], [TILE_HALF, TILE_HALF, height/2], [.81, .24, .34])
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


def _occupied(views, center):
    """Fuse partial silhouettes of a single square, centered along the tray Y axis."""
    tops = [v[v[:, 2] > BED + min(TILE_HEIGHTS)/2] for v in views]
    if not any(map(len, tops)):
        return None
    if not all(map(len, tops)):
        raise ValueError("两台相机未同时看清盘中物品，请检查遮挡")
    heights = [min(TILE_HEIGHTS, key=lambda h: abs(v[:, 2].max() - BED - h)) for v in tops]
    points = np.vstack(tops)
    lo, hi = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    xy = (lo + hi)/2
    if (heights[0] != heights[1] or np.any(np.abs(hi - lo - 2*TILE_HALF) > WALL)
            or abs(xy[1] - center[1]) > WALL or abs(xy[0] - center[0]) + TILE_HALF > HALF[0] - WALL
            or abs(points[:, 2].max() - BED - heights[0]) > min(TILE_HEIGHTS)/2):
        raise ValueError("盘中物品的轮廓或高度不一致，请重新观察")
    return [float(xy[0]), heights[0]]


def _landings(views, center, tile, radius):
    # The tile covers every legal Y coordinate of the cup center.
    if tile is None:
        candidates = [center[0]]
    else:
        side = 1 if tile[0] < center[0] else -1
        near = tile[0] + side * (TILE_HALF + radius)
        far = center[0] + side * (HALF[0] - WALL - radius)
        if side * (far - near) <= 0:
            return []
        candidates = [near + f*(far - near) for f in (.5, .75, .25)]
    # Require measured bed returns throughout each candidate footprint, including occluded regions.
    pts = np.vstack(views)
    bed = pts[(pts[:, 2] > BED/2) & (pts[:, 2] < BED + min(TILE_HEIGHTS)/2), :2]
    edges = np.linspace(-radius, radius, round(2*radius/WALL) + 1)
    mid = (edges[1:] + edges[:-1])/2
    disk = np.hypot(mid[:, None], mid) <= radius
    visible = []
    for x in candidates:
        counts = np.histogram2d(*(bed - [x, center[1]]).T, bins=(edges, edges))[0]
        if np.all(counts[disk] > 0):
            visible.append(float(x))
    if not visible:
        raise ValueError("无法看清杯底所需的托盘底面，请排除遮挡")
    return visible


def locate(clouds, mug_center, mug_radius, base_radius):
    """Fit each view independently. The fixture's XY is never an input."""
    views, interiors = [], []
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
        inside = low[np.all(np.abs(low[:, :2] - center) < HALF - 2*WALL, axis=1)]
        interiors.append(inside)
        bed = inside[(inside[:, 2] > BED/2) & (inside[:, 2] < BED + min(TILE_HEIGHTS)/2)]
        if not len(bed):
            raise ValueError("无法确认托盘底面，请检查放置空间")
        views.append(dict(center_xy_m=center.tolist(), span_m=(hi-lo).tolist(), rim=len(rim), bed=len(bed)))
    centers = np.array([v["center_xy_m"] for v in views])
    if len(views) != 2 or np.any(np.ptp(centers, axis=0) > WALL):
        raise ValueError("双相机的托盘位置不一致，请固定托盘后重新观察")
    center = centers.mean(axis=0)
    tile = _occupied(interiors, center)
    return dict(center_xy_m=center.tolist(), views=views, bed_height_prior_m=BED, tile=tile,
                landing_x_m=_landings(interiors, center, tile, base_radius))
