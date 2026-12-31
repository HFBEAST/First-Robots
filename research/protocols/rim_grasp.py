"""More ways to take the 78 mm mug: at its rim from above, at its handle, and round its body from either side.

Until now this project's real-photo chain knew one way, level round the body with the fixed jaw on one side. The solver only knew level
poses. This arm has five joints, so at one place the gripper can also point down at any slant its reach allows (75 degrees up to 32-37 cm
away, 60 up to 39-41, straight down up to 32; measured in the model). Simulation only.

A way is a dict: kind "rim", "bar" (the handle) or "body"; pitch, degrees down from level; roll, degrees of the wrist, which says where the
jaws sit; around (rim only), degrees along the rim from the point nearest the arm, positive to the arm's right; depth, mm of the tips below
the rim, or z, mm above the table; past (body only), mm the tips go beyond the axis; gap, mm between the fixed jaw and the mug before
closing (the moving jaw then pulls the mug that far); open, start opening in rad; up, mm it is lifted.
"""
import math

import mujoco
import numpy as np

from first_robots import grasping, mug, reachability, tray

LEVEL, ENDPOINTS, CONFIGURE = grasping.solve_side_pose, reachability.preflight_pick_place_endpoints, mug.configure


FIXED, CLOSE, WALL = -.0194, -.15, .004     # inner face of the fixed jaw on the site's z axis, m; closing command, rad; wall of the mug, m
REACH = .079                               # axis of the mug to the outside of the handle, m


def solve(model, target, initial, settings):
    """Joint angles that bring the site to `target` with the gripper `pitch_down_rad` below level. Same least squares as the level one."""
    if "pitch_down_rad" not in settings:
        return LEVEL(model, target, initial, settings)
    target, q, limits = np.asarray(target, float), np.asarray(initial, float).copy(), grasping.robot_limits(model)
    q[4] = settings["wrist_roll_rad"]
    data, site = mujoco.MjData(model), model.site("gripperframe").id
    jp, jr, w, down = np.zeros((3, model.nv)), np.zeros((3, model.nv)), settings["orientation_weight_m"], settings["pitch_down_rad"]

    def miss(q):
        data.qpos[:6] = q
        mujoco.mj_forward(model, data)
        axis = data.site_xmat[site].reshape(3, 3)[:, 0]
        # The three pitch joints share one axis, so their sum is the slant; no sine, which goes flat when pointing straight down.
        return np.r_[target - data.site_xpos[site], w * (down - q[1:4].sum())], axis

    reason = "iteration_budget_exhausted"
    for k in range(settings["max_iterations"]):
        error, axis = miss(q)
        if np.linalg.norm(error) <= settings["numerical_tolerance"]:
            break
        mujoco.mj_jacSite(model, data, jp, jr, site)
        jac = np.vstack((jp[:, :4], w * np.array([0., 1., 1., 1.])))
        step = jac.T @ np.linalg.solve(jac @ jac.T + settings["damping"] ** 2 * np.eye(4), error)
        scale = min(1., settings["max_joint_step_rad"] / max(float(np.abs(step).max()), 1e-15))
        for t in range(10):
            new = q.copy()
            new[:4] = np.clip(q[:4] + step * scale * .5 ** t, limits[:4, 0], limits[:4, 1])
            if np.linalg.norm(miss(new)[0]) < np.linalg.norm(error):
                q = new
                break
        else:
            reason = "no_improving_limited_step"
            break
    error, axis = miss(q)
    ok = bool(np.linalg.norm(error) <= settings["numerical_tolerance"])
    return dict(converged=ok, reason="side_pose_converged" if ok else reason, iterations=k + 1, qpos_rad=q.tolist(), position_residual_m=float(np.linalg.norm(error[:3])),
                approach_world_axis=axis.tolist(), weighted_pose_residual_m=float(np.linalg.norm(error)), site_world_m=data.site_xpos[site].tolist())


def endpoints(model, configuration, *, sequence=grasping.PICK_PLACE_PHASES):
    """For a slanted grasp the exact level test does not apply: every place must be reached by the solver itself."""
    if "pitch_down_rad" not in configuration["side_pose_ik"]:
        return ENDPOINTS(model, configuration, sequence=sequence)
    q = configuration["initial_qpos_rad"]
    for phase, target, _ in sequence:
        if target is None:
            continue
        got = solve(model, configuration[target], q, configuration["side_pose_ik"])
        if not got["converged"]:
            return dict(status="blocked", blocking_phase=phase, reason=got["reason"])
        q = got["qpos_rad"]
    return dict(status="ready", blocking_phase=None, reason="all places reached")


def pan(place):
    """Direction in which the arm reaches for a place, seen from above."""
    return math.atan2(place[1], place[0] - .0388)


def landing(origin, dest, yaw):
    """The handle reaches farther than the wall of the tray, so it may not come to lie across it: aim that much farther in. All in m."""
    turned = math.radians(yaw) + pan(dest) - pan(origin)          # the held mug turns with the arm
    over = abs(REACH * math.sin(turned)) + .010 - (tray.HALF[1] - tray.WALL)
    return np.array([dest[0], dest[1] - math.copysign(max(0., over), math.sin(turned))])


def configure(base, yaw, part, fixture, *, model=None, landing_shift=True):
    way = fixture[part]
    if "kind" not in way:
        return CONFIGURE(base, yaw, part, fixture, model=model)
    task = CONFIGURE(base, yaw, part, dict(fixture, **{part: dict(close_rad=CLOSE, xy_offset_m=[0., 0.], z_m=.1)}, heading_compensation=False), model=model)
    task["side_pose_ik"] = dict(task["side_pose_ik"], pitch_down_rad=math.radians(way["pitch"]), wrist_roll_rad=math.radians(way["roll"]))
    task["initial_qpos_rad"] = [*task["initial_qpos_rad"][:5], way["open"]]
    robot = model or mujoco.MjModel.from_xml_path(str(task["model"]))
    data, frame = mujoco.MjData(robot), robot.site("gripperframe").id
    radius, top, kind = task["cylinder"]["radius_m"], 2 * task["cylinder"]["half_height_m"], way["kind"]
    start = {}

    def surface(centre, heading, fixed):
        """Where the fixed jaw will touch the mug. `heading` is the way the arm reaches, `fixed` the level direction towards that jaw."""
        if kind == "rim":
            a = heading + math.pi - math.radians(way["around"])
            u = np.array([math.cos(a), math.sin(a)])
            return centre + u * (radius if u @ fixed > 0 else radius - WALL)
        if kind == "bar":
            a = math.radians(yaw) + heading - start.setdefault("heading", heading)      # the held mug turns with the arm
            u = np.array([math.cos(a), math.sin(a)])
            return centre + mug.HANDLE_OFFSET * u + fixed * (abs(u @ fixed) * mug.HANDLE_HALF_SIZE[0] + abs(u[0] * fixed[1] - u[1] * fixed[0]) * mug.HANDLE_HALF_SIZE[1])
        return centre + radius * fixed + way["past"] / 1000 * np.array([math.cos(heading), math.sin(heading)])

    def site(centre, z, gap):
        """Place of the gripper's site that puts the fixed jaw `gap` away from that point. Found by repeating, since the arm turns with it."""
        q, at = np.array(task["initial_qpos_rad"], float), np.array([*centre, z])
        for _ in range(25):
            q = np.array(solve(robot, at, q, task["side_pose_ik"])["qpos_rad"])
            data.qpos[:6] = q
            mujoco.mj_forward(robot, data)
            turn = data.site_xmat[frame].reshape(3, 3)
            out = -turn[:2, 2] / max(np.linalg.norm(turn[:2, 2]), 1e-9)
            new = np.array([*surface(centre, -q[0], out), z]) - turn @ [0., 0., FIXED + gap]
            if np.linalg.norm(new - at) < 1e-5:
                break
            at = new
        return at.tolist()

    origin, dest, gap = np.array(fixture["source_xy_m"]), np.array(fixture["destination_xy_m"]), way["gap"] / 1000
    low, up = way["z"] / 1000 if "z" in way else top - way["depth"] / 1000, way["up"] / 1000
    grasp = site(origin, low, gap)
    dest = landing(origin, dest, yaw) if landing_shift else dest
    for phase, place in (("pregrasp", [*grasp[:2], low + up]), ("grasp", grasp), ("lift", [*grasp[:2], low + up]),
                         ("transfer", site(dest, low + up, 0.)), ("place", site(dest, low + tray.BED + .002, 0.))):
        task[phase + "_site_world_m"] = place
    return task


def install():
    grasping.solve_side_pose, reachability.preflight_pick_place_endpoints, mug.configure = solve, endpoints, configure


install()
