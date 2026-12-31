"""The owner's real mug as a simulated one: 95 mm wide, 135 mm high, handle 40 mm out, joined to the wall at its top only.

Width, height and reach were measured by the owner. The handle bar (15 x 10 mm, 27 to 119 mm above the table) was read off
two colour pictures by laying a box model over them, about +-3 mm. The mass is assumed. Research only, simulation only.
`python -m research.protocols.real_mug scan MASS_KG body|handle|fine` tries grasps with the exact pose: can this gripper take it at all?
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import ctypes
from dataclasses import dataclass
import json
import math
import sys
import time

import mujoco

from first_robots import mug as product
from research.protocols import cup_types as ct
from research.protocols import grasp_finder as gf


@dataclass(frozen=True)
class RealMug(ct.Cup):
    radius: float = .0475
    height: float = .135
    wall: float = .005
    reach: float = .0825          # axis to the middle of the bar
    bar: tuple = (.005, .0075)
    bar_half_height: float = .046
    mass: float = .300
    bar_center: float = .073      # height of the middle of the bar above the table


SPOT_Y = 45                    # mm; the wide mug needs this much room from the tray, whose rim is at -45 mm
BASE_SCENE = ct.scene_for


def scene_for(cup):
    if not isinstance(cup, RealMug):
        return BASE_SCENE(cup)

    def scene(path, task, yaw, *, scene_spec=None):
        spec = scene_spec if scene_spec is not None else mujoco.MjSpec.from_file(str(path))
        if task.get("tray_xy_m") is not None:
            ct.tray.add_tray(spec, task["tray_xy_m"], task.get("tile"))
        obj = spec.worldbody.add_body()
        obj.name, obj.pos = "task_cylinder", task["cylinder"]["initial_center_world_m"]
        turn = lambda a: [math.cos(a / 2), 0, 0, math.sin(a / 2)]
        obj.quat = turn(math.radians(yaw))
        obj.add_freejoint().name = "cylinder_free"

        def add(name, pos, size, share, theta=0.):
            g = obj.add_geom()
            g.name, g.pos, g.quat = name, pos, turn(theta)
            g.type = mujoco.mjtGeom.mjGEOM_BOX if len(size) == 3 else mujoco.mjtGeom.mjGEOM_CYLINDER
            g.size, g.mass = list(size) + [0.] * (3 - len(size)), share * cup.mass
            g.friction, g.condim = [1, .005, .0001], 6
            g.rgba = [.93, .93, .90, 1]

        half, r = cup.height / 2, cup.radius
        add("body_base", [0, 0, .003 - half], [r, .003], .20)
        for i in range(24):
            t = math.pi * i / 12
            add(f"body_wall_{i}", [(r - cup.wall / 2) * math.cos(t), (r - cup.wall / 2) * math.sin(t), .003], [cup.wall / 2, r * math.tan(math.pi / 24), half - .003], .72 / 24, t)
        z = cup.bar_center - half
        add("handle_grip", [cup.reach, 0, z], [*cup.bar, cup.bar_half_height], .06)
        inner = r - .002
        add("handle_link_1", [(inner + cup.reach) / 2, 0, z + cup.bar_half_height - .004], [(cup.reach - inner) / 2, cup.bar[1], .004], .02)
        model = spec.compile()
        data = mujoco.MjData(model)
        data.qpos[:6] = task["initial_qpos_rad"]
        data.ctrl[:] = data.qpos[:6]
        mujoco.mj_forward(model, data)
        return model, data
    return scene


ct.scene_for = scene_for                      # also in worker processes, which import this module to unpickle a RealMug


CONFIGURE = product.configure


def configure(base, yaw, part, fixture, *, model=None):
    """A grasp may also say how wide the jaws start (`open_rad`), how high to travel (`travel_z_m`) a correction of
    the landing place (`land_shift_m`) and how much higher to let go (`place_up_m`). The product has none of these."""
    style = fixture[part]
    task = CONFIGURE(base, yaw, part, fixture, model=model)
    if "open_rad" in style:
        task["initial_qpos_rad"] = [*task["initial_qpos_rad"][:5], style["open_rad"]]
    for phase in ("pregrasp", "lift", "transfer") if "travel_z_m" in style else ():
        task[phase + "_site_world_m"][2] = style["travel_z_m"]
    for phase in ("transfer", "place"):          # The closing jaws push a wide mug sideways; aim that much to the other side.
        for i, d in enumerate(style.get("land_shift_m", (0., 0.))):
            task[phase + "_site_world_m"][i] += d
    task["place_site_world_m"][2] += style.get("place_up_m", 0.)      # let go this much above the usual height
    return task


product.configure = configure


def spare_core():
    """Keep off the faulty core of this machine; child processes inherit it."""
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype, k.SetProcessAffinityMask.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t]
    k.SetProcessAffinityMask(k.GetCurrentProcess(), 0xFFFCFFF)


if __name__ == "__main__":
    from research.protocols.real_mug import RealMug as Mug

    spare_core()
    begin, sets = time.time(), dict(
        body=[(z, x, y, o, up) for z in (.075, .100) for x in (0, .01) for y in (.015, .025, .035) for o in (1.3, 1.7) for up in (.160, .185)],
        handle=[(z, x, y, o, up) for z in (.060, .080) for x in (-.010, 0, .008) for y in (-.006, 0, .006) for o in (.3, .5, .7) for up in (.160, .185)])
    sets['fine'] = [(z, x, y, 1.7, .160) for z in (.070, .085, .100) for x in (-.008, 0, .008) for y in (.030, .035, .040, .045)]
    cup, name = Mug(mass=float(sys.argv[2])), sys.argv[3]
    part = 'handle' if name == 'handle' else 'body'
    turns = range(0, 360, 30) if name == 'fine' else range(0, 360, 60) if name == 'body' else (150, 165, 180, 195, 210)
    styles = [dict(xy_offset_m=[x, y], z_m=z, close_rad=gf.CLOSE_RAD, open_rad=o, travel_z_m=up) for z, x, y, o, up in sets[name]]
    jobs = [(cup, part, s, (355, SPOT_Y, h, (0, 0, 0, 0, 0))) for s in styles for h in turns if ct.gap_mm(cup, 355, SPOT_Y, h) > 2]
    with ProcessPoolExecutor(int(sys.argv[4]) if len(sys.argv) > 4 else 18) as pool:
        got = list(pool.map(gf.attempt, jobs, chunksize=2))
    print(name, cup.mass, "kg finished", sum(g[0] == 1 for g in got), "of", len(got), dict(Counter(g[1] for g in got).most_common(7)), "%.0f s" % (time.time() - begin))
    table = {}
    for j, g in zip(jobs, got):
        table.setdefault(json.dumps(j[2]), {})[j[3][2]] = g[0]
    for s in sorted(table, key=lambda s: -sum(v == 1 for v in table[s].values()))[:6]:
        if 1 in table[s].values():
            print("   ", s, "works at", [h for h, v in table[s].items() if v == 1])
