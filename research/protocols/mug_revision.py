"""Offline, single-threaded plan invalidation using 012 messages and 001 physics."""
from dataclasses import dataclass
from pathlib import Path
import re

import mujoco
import numpy as np
from experiment_management.run import sha256_bytes

from research.protocols import mug
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


@dataclass(frozen=True)
class Plan:
    revision: int
    zone: str
    part: str
    trace: dict


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode(text):
    """Closed grammar for the verified replay corpus, never a live instruction parser."""
    fields = text.split("|")
    if len(fields) != 3 or not fields[2]:
        return "invalid", None
    state, missing, reply = fields
    if state == "停止" and missing == "无":
        return "cancelled", None
    if state == "追问" and missing in ("对象", "目的地", "部位", "对象、目的地"):
        return "clarify", None
    if state != "已明确" or missing != "无":
        return "invalid", None
    match = re.fullmatch(
        r"(?:(?:要把|改为把)(左边的红色大杯|中间的红色小杯)移到(靠窗的甲区|靠门的乙区)，(?:移动时)?"
        r"|目的地改为(靠门的乙区|靠窗的甲区)，移动(左边的红色大杯|中间的红色小杯)时仍)"
        r"(只能碰杯把|只能夹杯身)。", reply)
    if not match:
        return "invalid", None
    if (match[1] or match[4]) != "左边的红色大杯":
        return "unknown_object", None
    zone = (match[2] or match[3])[-2]
    return "preview", (zone, "body" if match[5] == "只能夹杯身" else "handle")


class Replay:
    """At most one accepted plan. Input arrival revokes it before interpretation."""

    def __init__(self, params):
        self.params = params
        self.revision = self.steps = self.index = 0
        self.active = self.running = self.data = None
        self.events = []
        self.pending = False

    def log(self, event, **details):
        self.events.append(dict(event=event, revision=self.revision, steps=self.steps, index=self.index, **details))

    def receive(self):
        self.revision += 1
        self.active = None
        self.pending = True
        self.log("revoked", previous=self.revision - 1)
        return self.revision

    def resolve(self, version, text, preview):
        if version != self.revision or not self.pending:
            self.log("ignored_reply", supplied=version)
            return "ignored"
        self.pending = False
        decision, target = decode(text)
        self.log("interpreted", decision=decision, target=target)
        if decision != "preview":
            return decision
        zone, part = target
        trace = preview(zone, part)
        if trace is None:
            return "blocked"
        if self.running is not None:
            previous = self.running
            if part != previous.part or not all(np.array_equal(previous.trace[k][:self.index], trace[k][:self.index])
                                                 for k in ("time_s", "qpos", "qvel", "ctrl")):
                self.log("prefix_mismatch")
                return "replan"
        self.active = Plan(version, zone, part, trace)
        self.log("accepted", zone=zone, part=part)
        return "ready"

    def tick(self, plan):
        if plan is None or plan is not self.active or plan.revision != self.revision:
            self.log("rejected", supplied=plan.revision if plan else None)
            return False
        p = self.params
        a, i = plan.trace, self.index
        if self.data is None:
            self.model, self.data = mug.scene(ROOT / p["task"]["model"], mug.configure(p["task"], p["yaw"], plan.part, p["fixture"]), p["yaw"])
        m, d = self.model, self.data
        if plan is not self.running:
            self.log("dispatch", zone=plan.zone, part=plan.part)
            self.running = plan
        if i and a["time_s"][i] > a["time_s"][i-1]:
            d.ctrl[:] = a["ctrl"][i]
            mujoco.mj_step(m, d)
            self.steps += 1
        mujoco.mj_forward(m, d)
        self.contacts = mug.contacts(m, d, plan.part)
        self.center = d.body("task_cylinder").xpos.copy()
        require(not self.contacts["forbidden_penetrations"] and not any(w.number for w in d.warning)
                and d.time == a["time_s"][i] and np.array_equal(self.center, a["cylinder_center_m"][i])
                and all(np.array_equal(getattr(d, name), a[name][i]) for name in ("qpos", "qvel", "ctrl")),
                f"Unexpected replay state at {i}")
        self.index += 1
        if self.index == len(a["time_s"]):
            self.active = None
            self.log("completed", zone=plan.zone)
        return True

    def finish(self):
        plan = self.active
        require(plan is not None, "Missing active plan")
        for _ in range(self.index, len(plan.trace["time_s"])):
            require(self.tick(plan), "Unexpected execution rejection")
        require(not self.tick(plan), "Completed plan replayed")
        task = self.params["task"]
        errors = {k: float(np.linalg.norm(self.center[:2] - xy)) for k, xy in self.params["zones"].items()}
        radius = task["placement_region"]["radius_m"]
        require(errors[plan.zone] + task["cylinder"]["radius_m"] <= radius
                and all(v > radius for k, v in errors.items() if k != plan.zone)
                and self.contacts["floor_support_force_n"] > 0
                and all(self.contacts[j] == 0 for j in mug.JAW.values()), "Invalid placement or release")
        self.log("placement", center=self.center.tolist(), errors_m=errors, contacts=self.contacts)
        return "placed_" + plan.zone


def snapshot(sim):
    if sim.data is None:
        return {"steps": sim.steps}
    return dict(steps=sim.steps, time_s=sim.data.time, phase=str(sim.running.trace["phase"][sim.index-1]),
                center=sim.center.tolist(), contacts=sim.contacts)


def simulate(params, zone, part):
    fixture = dict(params["fixture"], destination_xy_m=params["zones"][zone])
    return mug.trial(ROOT / params["task"]["model"], params["task"], params["yaw"], part, fixture)


def validate_preview(report, trace, part):
    if not report["completed"]:
        return False
    checks = {x["phase"]: x for x in report["phase_checkpoints"]}
    for phase in ("close", "lift", "transfer"):
        pt = checks[phase]
        ct = pt["contacts"]
        require(ct["mug_contact"] and all(k.startswith(part + "_") for k in ct["mug_contact"])
                and all(ct[j] > 0 for j in mug.JAW.values()), "Unexpected grasp")
        if phase != "close":
            require(pt["cylinder_bottom_z_m"] > 0 and ct["floor_support_force_n"] == 0, "Not lifted")
    require(len(trace["time_s"]) == 5810 and report["released_on_support"]
            and report["region_b_contains_cylinder"], "Missing task evidence")
    return True


def feedback(outcome, text):
    if outcome.startswith("placed_"):
        return "已夹住杯把，杯底放入" + outcome[-1] + "区，已释放并确认台面支撑。"
    return {"unknown_object": "没有新选小杯的定位信息。旧计划已撤销，请先定位小杯。",
            "blocked": "改夹杯身的下探路径会碰到杯把。未启动搬运，是否允许调整杯子朝向？",
            "cancelled": "已取消，未启动搬运。",
            "clarify": text.split("|")[-1],
            "replan": "当前位置与新轨迹不一致，已中断回放，需要从当前状态重新规划。"}.get(outcome, "无法确认新要求，未执行。")


def queued(params, row, preview):
    sim = Replay(params)
    row["events"] = sim.events
    initial = sim.receive()
    require(sim.resolve(initial, row["initial"], preview) == "ready", "Missing initial plan")
    old = sim.active
    if row["case"] == "baseline":
        return sim.finish()
    ticket = sim.receive()
    require(not sim.tick(old), "Old plan ran during interpretation")
    if row["case"] == "late_reply":
        ticket = sim.receive()
        require(sim.resolve(ticket-1, row["late"], preview) == "ignored", "Late change accepted")
        require(not sim.tick(old), "Original plan ran after late change")
    outcome = sim.resolve(ticket, row["text"], preview)
    require(sim.resolve(initial, row["initial"], preview) == "ignored", "Stale answer accepted")
    require(not sim.tick(old) and sim.steps == 0 and sim.data is None, "Old motion started")
    if outcome == "ready":
        return sim.finish()
    require(sim.active is None, "Obsolete action remains eligible")
    return outcome

def checked_trace(manifest, path, files):
    entry = next(item for item in manifest["artifacts"] if item["path"] == path)
    p = ROOT / path
    require(sha256_bytes(p.read_bytes()) == entry["sha256"], "Changed trace")
    files.append(p)
    with np.load(p, allow_pickle=False) as src:
        return dict(src)


def run(script, config):
    exp = read_json(config)
    files = [Path(__file__), Path(mug.__file__)]
    parent, dialogue = verified_result(exp["predecessor"], files)
    require(exp["stage"] == "revision" and exp["dialogue"] == exp["predecessor"]
            and dialogue["controls_passed"] and not dialogue["skipped"] and not dialogue["dispatch_calls"],
            "Incomplete dialogue baseline")
    physics, prior = verified_result(exp["physical"], files)
    for f in physics["inputs"]:
        if f["path"].startswith(("src/", "assets/", "config/", "research/configs/", "research/protocols/mug.py")):
            require(sha256_bytes((ROOT / f["path"]).read_bytes()) == f["sha256"], f["path"])
    refs = {r["part"]: r for r in prior["conditions"] if r["yaw"] == exp["yaw"]}
    controls = {part: checked_trace(physics, r["trace"], files) for part, r in refs.items()}
    base = physics["execution"]["parameters"]
    params = dict(experiment=exp, task=base["task"], fixture=base["fixture"], yaw=exp["yaw"], zones=exp["zones"])
    cases = dialogue["conditions"]
    summary = dict(conditions={}, previews={}, skipped=[x[0] for x in exp["tests"]])
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    cache = {}
    with start_run(script, config, params, files, "Invalidate queued actions and verify a new mug destination.") as rec:
        out.mkdir(parents=True)

        def preview(zone, part):
            key = zone + "-" + part
            if key in cache:
                return cache[key]
            require(len(cache) < 3, "Preview budget")
            facts, report, trace = simulate(params, zone, part)
            item = summary["previews"][key] = dict(facts=facts, report=report)
            if trace:
                path = out / (("window" if zone == "甲" else "door") + "-" + part + ".npz")
                np.savez_compressed(path, **trace)
                rec.add_artifact(path)
                item["trace"] = path.relative_to(ROOT).as_posix()
            if zone == "甲":
                ref = refs[part]
                require(report == ref["report"] and facts == ref["facts"] and len(trace) == 10
                        and set(trace) == set(controls[part])
                        and all(np.array_equal(trace[k], controls[part][k]) for k in trace),
                        "Changed 001 control")
                item["matched_001"] = True
            valid = validate_preview(report, trace, part)
            if not valid:
                require(report["reason"] == "forbidden_sampled_penetration:descend" and part == "body",
                        "Review unexpected physical failure")
            cache[key] = trace if valid else None
            return cache[key]

        passed = False
        try:
            require(len(exp["tests"]) == 9, "Unexpected test count")
            for name, source, expected in exp["tests"]:
                row = summary["conditions"][name] = dict(case=name, source=source,
                    initial=cases["A2"]["raw"]["text"], text=cases[source]["raw"]["text"])
                if name == "late_reply":
                    row["late"] = cases["R2"]["raw"]["text"]
                outcome = queued(params, row, preview)
                row.update(outcome=outcome, feedback=feedback(outcome, row["text"]))
                print(name, outcome, flush=True)
                require(outcome == expected, "Unexpected decision: " + name)
                summary["skipped"].remove(name)
            passed = not summary["skipped"]
        except Exception as error:
            summary["error"] = repr(error)
            print(summary["error"], summary["skipped"])
        rec.add_metric("checked_cases", len(exp["tests"]) - len(summary["skipped"]), "count")
        finish_run(rec, summary, passed, "Reproduce controls, reject stale revisions and verify placement and feedback.")
    if not passed:
        raise SystemExit("Review the first blocked case")
