"""Live, single-observation failed-return screening. No run IDs or prior results."""
import hashlib
from time import perf_counter, process_time
from unittest.mock import patch

from research.protocols import mug_entry_range as search
from research.protocols import mug_pixel_recovery as pixel
from research.protocols.mug_retreat_replay_cost import canonical, witness_inputs
from research.protocols.mug_revision import require


class _ReturnBlocked(Exception):
    """Stop before requesting a further delivery probe, never manufacture a pass."""


def check_prefix(probe, base, styles, est, path, cameras, log, prior):
    limit = prior["offset"]

    def bounded(*args):
        if len(log) == limit:
            raise _ReturnBlocked
        return probe(*args)

    try:
        complete = pixel.check_path(bounded, base, styles, est, path, cameras, log)
    except _ReturnBlocked:
        complete = False
    if log and not log[-1]["landed"]:
        return ["delivery", len(log), log[-1]["reason"]]
    require(len(log) == limit and (not complete or limit == 8), "Unexpected offset count")
    if limit:
        require(log[-1]["center"] == prior["pose"][0], "Changed failed offset")
    return ["return", limit, prior["reason"]]


class RetreatScreen:
    """One instance per call. Observe only finished failures in this planning session."""
    def __init__(self, params, row):
        self.params = params
        self.row = row
        self.failed = {}
        self.events = row["early"] = []
        self.seconds = 0.0

    def match(self, est, path):
        checks = self.row["checks"]
        require(checks[-1]["path"] == path, "Candidate binding changed")
        if len(checks) > 1:
            last = checks[-2]
            back = last["return"]
            if back and not back[-1]["placed"]:
                require(len(last["delivery"]) == 8 and all(p["landed"] for p in last["delivery"])
                        and len(back) <= 9 and all(p["placed"] for p in back[:-1]), "Incomplete source")
                offset = len(back)-1
                pose = None if not offset else [last["delivery"][offset-1]["center"], est["heading_deg"],
                                                est["tray"]["center_xy_m"]]
                source = last["path"]
                inputs = witness_inputs(self.params, est, source, pose)
                key = canonical([source["entry"], source["via"]])
                self.failed[key] = dict(source=len(checks)-1, pose=pose, inputs=inputs, offset=offset,
                                        reason=back[-1]["reason"])
        prior = self.failed.get(canonical([path["entry"], path["via"]]))
        if prior and witness_inputs(self.params, est, path, prior["pose"]) == prior["inputs"]:
            return prior
        return None

    def __call__(self, probe, base, styles, est, path, cameras, log):
        start = perf_counter()
        prior = self.match(est, path)
        self.seconds += perf_counter() - start
        if prior is None:
            return pixel.check_path(probe, base, styles, est, path, cameras, log)
        diagnosis = check_prefix(probe, base, styles, est, path, cameras, log, prior)
        self.events.append(dict(index=len(self.row["checks"]), source=prior["source"], checked=len(log),
                                inputs_sha256=hashlib.sha256(prior["inputs"].encode()).hexdigest(),
                                diagnosis=diagnosis))
        return False


def plan_once(params, physical, command, row, extra_tiers, *, early):
    """Run the live bounded planner in an isolated process. Return cameras for independent execution."""
    start, cpu = perf_counter(), process_time()
    planner = search.planner
    screen = RetreatScreen(params, row) if early else pixel.check_path

    def expanded(settings, selection, est):
        yield from search.extend(settings, selection, est, extra_tiers, lambda index: None)

    with patch.object(planner, "groups", expanded), patch.object(planner, "check_path", screen):
        cameras = planner.plan_once(params, physical, command, row)
    row["timing"] = dict(wall_s=perf_counter()-start, cpu_s=process_time()-cpu,
                         matching_s=screen.seconds if early else 0.0)
    return cameras
