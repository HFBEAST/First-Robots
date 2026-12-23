"""mug.contacts with the same answers, read as arrays. About 30 percent less time per feasibility check.

Written to avoid worker aborts in pybind11_object_dealloc, which it does not: 6 of 16 checks aborted before and
6 of 21 after. It is kept for speed only. The product function stays the reference and is unchanged.
"""
from contextlib import contextmanager
from unittest.mock import patch

import mujoco
import numpy as np

from first_robots import mug

_last = [None, None]


def _table(model):
    """Names and bodies of the last model seen. Only one model is kept alive."""
    if _last[0] is not model:
        names = [model.geom(g).name for g in range(model.ngeom)]
        _last[:] = [model, dict(
            floor=model.geom("floor").id, mug=model.body("task_cylinder").id,
            jaws={model.body(b).id: k for b, k in mug.JAW.items()}, names=names,
            body=model.geom_bodyid.tolist(), weld=model.body_weldid.tolist(),
            jaw_geom=[n.startswith(("fixed_jaw_", "moving_jaw_")) or g == 4 for n, g in zip(names, model.geom_group.tolist())])]
    return _last[1]


def contacts(model, data, part):
    t = _table(model)
    names, body, weld, jaws = t["names"], t["body"], t["weld"], t["jaws"]
    forces = {k: 0. for k in mug.JAW.values()}
    forces["floor_support_force_n"] = 0.
    forces["tray_support_force_n"] = 0.
    blocked, parts = [], set()
    column = data.contact
    pairs, dist = column.geom.tolist(), column.dist.tolist()
    force = np.zeros(6)
    for i, (g, h) in enumerate(pairs):
        a, b = body[g], body[h]
        if weld[a] == weld[b] == 0:
            continue
        if b == t["mug"]:
            g, h, a, b = h, g, b, a
        force[:] = 0
        mujoco.mj_contactForce(model, data, i, force)
        push = float(force[0])
        if a == t["mug"]:
            name = names[g]
            if names[h] == "tray_base" and name == "body_base":
                forces["tray_support_force_n"] += push
                continue
            if h == t["floor"] and name == "body_base":
                forces["floor_support_force_n"] += push
                continue
            if b in jaws and t["jaw_geom"][h] and name.startswith(part + "_"):
                forces[jaws[b]] += push
                if push > 0:
                    parts.add(name)
                continue
        if dist[i] < 0 or push > 0:
            blocked.append([names[g] or g, names[h] or h, dist[i]])
    return {**forces, "forbidden_penetrations": blocked, "mug_contact": sorted(parts)}


@contextmanager
def faster():
    with patch.object(mug, "contacts", contacts):
        yield
