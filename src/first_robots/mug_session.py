"""Single virtual mug. A language proposal never authorizes execution."""
from dataclasses import dataclass, replace
import json
import re
from pathlib import Path

import mujoco

from . import mug
from . import mug_hold
from . import mug_things
from .mug_pose import estimate_pose
from .mug_vision import capture_mug_depth, estimate_handle_heading, estimate_mug

PARTS = {"杯把": "handle", "杯身": "body"}
ZONES = {"甲": ("甲", "窗"), "乙": ("乙", "门")}
TRAY = {"托盘": ("托盘",)}
CONFIG = Path("config/sim_mug.json")
MAX_TURNS = 16
TILE_CLEARANCE_M = .010  # Human-confirmed minimum settled gap to a tray tile, simulation only.
# Handle headings well inside the ranges where the body and the handle grasp pass (console sweep, 2026-12-23).
TURN_TARGETS_DEG = (45, 180)
TURN_SLACK_DEG = 5  # The advice must survive a handle placed this far off.
# Staged requests carry one step: a distance or a sequencing word means a second step follows.
STEP = re.compile(r"(?:[0-9]+(?:\.[0-9]+)?|[一二三四五六七八九十两半])\s*(?:毫米|厘米|公分|米|mm|cm|m)"
                  r"|然后|接着|之后|随后|再(?:往|向|把|放|移|抬|举|挪|拿|提)", re.IGNORECASE)


STAGES = {"pregrasp": "接近", "descend": "下探", "close": "夹紧", "lift": "抬升", "transfer": "移动杯子",
          "lower": "放下", "release": "松爪", "retreat": "退回"}  # Same words as the console timeline.


def held_explanation(reason):
    """Chinese wording for a stop by the opt-in held-object check, else None."""
    code, _, phase = reason.partition(":")
    if code != "held_contact_predicted":
        return None
    return f"持物预测显示{STAGES.get(phase, phase)}时可能碰撞"


def preview_explanation(reason):
    """Chinese wording for a failed preview; unknown codes stay visible as they are."""
    code, _, phase = reason.partition(":")
    stage = STAGES.get(phase, phase)
    if code == "forbidden_sampled_penetration":
        return "下探路径有碰撞" if phase == "descend" else f"{stage}路径预检有碰撞"
    if code == "forbidden_actual_penetration":
        return f"{stage}时仿真发生碰撞"
    return held_explanation(reason) or reason


def tray_unreachable(previews):
    return bool(previews) and all(p["reason"] in ("endpoint_preflight_blocked:transfer",
                                                   "endpoint_preflight_blocked:lower") for p in previews)


def tray_contradiction(text, restriction):
    """Veto explicit negatives even if a proposed action looks physically feasible."""
    if re.search(r"(?:别|不要|不许|禁止|不能|不用|先不)(?:把[^，。！？,]{0,10})?(?:放|送|搬|移|往|用)[^，。！？,]{0,8}托盘", text):
        return True
    for label, names in (("杯把", "杯把|把手"), ("杯身", "杯身|杯体")):
        denied = re.search(rf"(?:别|不要|不许|不能|禁止)(?:碰|抓|夹|握|接触)(?:它的)?(?:{names})", text)
        only = re.search(rf"只(?:能|准|许|允许)?(?:碰|抓|夹|握|接触)(?:它的)?(?:{names})", text)
        if (denied and restriction in ("不限", label)) or (only and restriction != label):
            return True
    return False


def explicit_redirect(text, previous, proposed):
    """Only accept an explicit negated old destination followed by a positive replacement."""
    match = re.fullmatch(r"(?:别|不要)(?:往|向)(甲|乙)区(?:送|搬|放)了?[，,。]\s*(?:改为|改)?(?:放|送|搬)(?:到|去)?(甲|乙)区(?:去|吧)?[。！!]?", text)
    return bool(match and previous != proposed and match.groups() == (previous, proposed))


@dataclass(frozen=True)
class Plan:
    revision: int
    yaw: float
    zone: str
    part: str
    center_xy_m: tuple[float, float]
    tray_xy_m: tuple[float, float] | None = None
    tile: tuple[float, float] | None = None
    landing_x_m: float | None = None
    displacement: tuple[float, float, float] | None = None
    things: tuple = ()  # Solids for whatever else was seen on the table, with a margin.


@dataclass
class TrayScene:
    """Physical simulator fixture. None means the tray is absent."""
    xy_m: tuple[float, float] | None
    tile: tuple[float, float] | None = None


def placed(report, part, *, continuing=False):
    if not (report["motion_started"] and report["completed"] and report["released_on_support"]
            and report["region_b_contains_cylinder"] and report["reason"] == "pick_place_completed"):
        return False
    phases = {p["phase"]: p for p in report["phase_checkpoints"]}
    for name in (("transfer",) if continuing else ("close", "lift", "transfer")):
        phase = phases[name]
        contacts = phase["contacts"]
        if not (contacts["mug_contact"] and all(g.startswith(PARTS[part] + "_") for g in contacts["mug_contact"])
                and all(contacts[k] > 0 for k in mug.JAW.values())):
            return False
        if name != "close" and (phase["cylinder_bottom_z_m"] <= 0 or contacts["floor_support_force_n"] != 0):
            return False
    return True


def tile_gap(report, tile):
    """X gap between the settled mug bottom and the tile, from the preview's final state."""
    x = report["final_cylinder_center_world_m"][0]
    return abs(x - tile[0]) - mug.tray.TILE_HALF - mug.BASE_RADIUS


class MugSession:
    """One object, one pending request and at most one synchronous execution."""

    def __init__(self, infer, yaw=180, *, vision=False, contextual=False, tray=None,
                 heading_compensation=None, tile_clearance_m=TILE_CLEARANCE_M, continuous_heading=False, staged=False,
                 held_check=False, tolerant=False, clutter=False):
        if staged and (tray is None or not continuous_heading or tray.tile is not None):
            raise ValueError("分步操作仅用于连续朝向、无盘内障碍物的单杯场景。")
        if tolerant and (tray is None or not continuous_heading or tray.tile is not None):
            raise ValueError("容错抓取仅用于连续朝向、无盘内障碍物的单杯场景。")
        if clutter and not tolerant:
            raise ValueError("识别桌上其他东西需要容错抓取。")
        self.staged = staged
        self.held = self.pick = None
        # Owner decision PD-20261225-29, console only. `things` is the simulated table, `seen` what the cameras made of it.
        self.clutter, self.things, self.seen, self.advice = bool(clutter), (), [], None
        if continuous_heading:
            if tray is None or not 0 <= yaw < 360:
                raise ValueError("连续朝向仅用于托盘仿真，布景角度须在 [0, 360) 度内。")
        elif yaw not in (0, 90, 180):
            raise ValueError("仅支持 0、90、180 度仿真姿态。")
        self.continuous_heading = continuous_heading
        self.infer, self.yaw = infer, yaw
        self.contextual = contextual
        if tray is not None and contextual != callable(infer):
            raise ValueError("托盘任务需要限定指令或带观测的模型接口。")
        self.tray = tray
        # Adopted 2026-12-15 for tray tasks only (026). Zone tasks keep the fixed offset until verified.
        self.heading_compensation = tray is not None if heading_compensation is None else heading_compensation
        self.tile_clearance_m = tile_clearance_m
        self.vision = vision or contextual or tray is not None
        self.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        self.task = json.loads(Path(self.config["task"]).read_text(encoding="utf-8"))
        # Owner decision PD-20261224-28, console only: grasp in the middle of what each part tolerates, fit known shapes.
        self.tolerant = bool(tolerant)
        if self.tolerant:
            self.config["fixture"].update(self.config["tolerant_grasp"])
        # Owner opt-in PD-20261217-12: perturbed-dynamics precheck in gripping phases. Off by default.
        self.held_check = bool(held_check)
        if self.held_check:
            self.task["held_check"] = True
        self.revision = self.turns = 0
        self.closed = False
        self.trace = {}
        self.on_step = None
        self.executed_task = None
        self.last_status = None
        self.reset()

    def reset(self):
        self.requested = False
        self.zone = self.plan = None
        self.restriction = "不限"

    def observe(self):
        xy = self.config["fixture"]["source_xy_m"]
        if self.clutter:
            self.seen = []
            scene = dict(self.task, things=self.things)
            if self.tray.xy_m is not None:
                scene.update(tray_xy_m=self.tray.xy_m, tile=None)
            problem = mug_things.clash(scene, xy, self.yaw)
            if problem:
                raise ValueError(problem)
            observation, self.seen = mug_things.estimate_scene(capture_mug_depth(scene, xy, self.yaw), with_tray=self.tray.xy_m is not None)
            observation["yaw"] = observation.pop("heading_deg")
            return observation
        if self.tray is not None:
            estimate = estimate_pose if self.tolerant else estimate_handle_heading
            if self.staged and self.tray.xy_m is None:
                observation = estimate(capture_mug_depth(self.task, xy, self.yaw))
                observation["yaw"] = observation.pop("heading_deg")
                return observation
            scene = dict(self.task, tray_xy_m=self.tray.xy_m, tile=self.tray.tile)
            pairs = capture_mug_depth(scene, xy, self.yaw)
            if self.continuous_heading:
                observation = estimate(pairs, with_tray=True)
                observation["yaw"] = observation.pop("heading_deg")
                return observation
            return estimate_mug(pairs, with_tray=True)
        if self.vision:
            return estimate_mug(capture_mug_depth(self.task, xy, self.yaw))
        return dict(source="configured", center_xy_m=xy, yaw=self.yaw)

    def simulate(self, plan, *, execute=False):
        task = self.task
        if self.clutter:
            task = dict(task, things=self.things if execute else plan.things)
        lift = self.staged and plan.zone == "拿起"
        if lift:
            destination = plan.center_xy_m
            if plan.tray_xy_m is not None:
                task = dict(task, tray_xy_m=self.tray.xy_m if execute else plan.tray_xy_m)
        elif self.tray is not None:
            if plan.zone != "托盘" or plan.tray_xy_m is None:
                raise ValueError("缺少托盘观测")
            if plan.landing_x_m is None:
                raise ValueError("缺少可放置位置")
            destination = (plan.landing_x_m, plan.tray_xy_m[1])
            task = dict(task, tray_xy_m=self.tray.xy_m if execute else plan.tray_xy_m,
                        tile=self.tray.tile if execute else plan.tile)
        else:
            destination = self.config["zones"][plan.zone]
        fixture = dict(self.config["fixture"], source_xy_m=plan.center_xy_m, destination_xy_m=destination,
                       heading_compensation=self.heading_compensation and not lift)
        physical_pose = (self.config["fixture"]["source_xy_m"], self.yaw) if self.vision and execute else None
        return mug.trial(Path(task["model"]), task, plan.yaw, PARTS[plan.part], fixture,
                         physical_pose=physical_pose, continuous_heading=self.continuous_heading,
                         on_step=self.on_step if execute else None, lift_only=lift)

    def _locate(self, row):
        observation = self.observe()
        row["yaw"] = observation["yaw"]
        if self.vision:
            row["observation"] = observation
        return observation["yaw"], tuple(observation["center_xy_m"])

    def _candidate(self, row, yaw, center, area, part):
        target = row.get("observation", {}).get("tray")
        if area == "托盘" and not target:
            return None, dict(passed=False, reason="missing_tray")
        xy = tuple(target["center_xy_m"]) if target else None
        tile = tuple(target["tile"]) if target and target.get("tile") else None
        slots = target["landing_x_m"] if target and area != "拿起" else [None]
        things = mug_things.columns(self.seen)[0]
        for x in slots:
            plan = Plan(self.revision, yaw, area, part, center, xy, tile, x, things=things)
            _, report, _ = self.simulate(plan)
            ok = mug_hold.gripped(report, PARTS[part]) if area == "拿起" else placed(report, part)
            reason = report["reason"]
            if tile:
                phases = report["phase_checkpoints"]
                blocked = phases[-1].get("blocking_contacts", []) if phases else []
                trial = dict(part=part, x_m=x, passed=ok, reason=reason, contacts=blocked)
                if ok and self.tile_clearance_m is not None:
                    gap = tile_gap(report, tile)
                    trial["tile_gap_m"] = gap
                    if gap < self.tile_clearance_m:
                        ok = trial["passed"] = False
                        reason = trial["reason"] = "tile_clearance_below_minimum"
                row.setdefault("landing_trials", []).append(trial)
            if ok:
                return plan, dict(passed=True, reason=reason)
            if reason.endswith(":descend"):
                break  # Changing only the destination cannot change the approach to the cup.
        return None, dict(passed=False, reason=reason if slots else "no_space")

    def _space_feedback(self, row, reply):
        if self.tray is not None and not self.staged and not row["observation"]["tray"]["landing_x_m"]:
            if self.contextual:
                self.reset()
            return reply("no_space", "盘内剩余空间放不下整个杯底。请挪开盘中物品后重新说明要求。未启动搬运。")

    def _turn_advice(self, row, area, allowed):
        """Nearest usual heading whose previews pass, else the general wording. Advice never creates a plan."""
        general = "请调整抓法或杯子朝向。"
        if not self.continuous_heading or (self.tray and self.tray.tile):
            return general
        seen = row["observation"]
        for turn in sorted(((target - seen["yaw"] + 180) % 360 - 180 for target in TURN_TARGETS_DEG), key=abs):
            for part in allowed:
                if all(self._candidate(dict(observation=seen), (seen["yaw"] + turn + slack) % 360,
                                       tuple(seen["center_xy_m"]), area, part)[0]
                       for slack in (0, -TURN_SLACK_DEG, TURN_SLACK_DEG)):
                    way = "逆" if turn > 0 else "顺"
                    heading = round((seen["yaw"] + turn) % 360)
                    return (f"请把杯把{way}时针转约 {abs(turn):.0f}°（从上往下看），到 {heading}° 附近，再说“重新观察”。"
                            f"按这个朝向预演，可以夹{part}。")
        return general

    def _advice(self, row, area, allowed):
        """What the person should change: things to take away, the handle to turn, or both. Never creates a plan."""
        if not self.seen:
            return self._turn_advice(row, area, allowed)
        view = row["observation"]
        center, target = tuple(view["center_xy_m"]), view.get("tray")
        spot = tuple(target["center_xy_m"]) if target else None
        task = dict(self.task, tray_xy_m=spot)

        def run(part, turn, things):
            plan = Plan(self.revision, (view["yaw"] + turn) % 360, area, part, center, spot, None,
                        target["landing_x_m"][0] if target and area != "拿起" else None, things=mug_things.columns(things)[0])
            _, report, trace = self.simulate(plan)
            return (mug_hold.gripped(report, PARTS[part]) if area == "拿起" else placed(report, part)), trace

        self.advice = mug_things.advise(
            run, lambda turn, trace: mug_things.in_the_way(task, center, (view["yaw"] + turn) % 360, trace, self.seen), self.seen, allowed,
            sorted(((t - view["yaw"] + 180) % 360 - 180 for t in TURN_TARGETS_DEG), key=abs), TURN_SLACK_DEG)
        if self.advice is None:
            return "拿走东西或转动杯把，都没有找到能通过预演的办法。请把杯子换个位置，再说“重新观察”。"
        steps = ["拿走" + "，以及".join(mug_things.describe(center, self.seen[k]) for k in self.advice["take"])] if self.advice["take"] else []
        turn = self.advice["turn"]
        if turn:
            steps.append(f"把杯把{'逆' if turn > 0 else '顺'}时针转约 {abs(turn):.0f}°（从上往下看），到 {round((view['yaw'] + turn) % 360) % 360}° 附近")
        return f"请{'，再'.join(steps)}。然后说“重新观察”。这样预演能通过，会夹{self.advice['part']}。"

    def _as_seen(self):
        """The paused hold with the things as the cameras saw them, so a preview never uses the simulator's own table."""
        task = dict(self.task, tray_xy_m=self.tray.xy_m, things=self.pick.things)
        model, data = mug.scene(task["model"], task, self.yaw)
        data.time = self.held.time
        for name in ("qpos", "qvel", "ctrl", "qacc_warmstart"):
            getattr(data, name)[:] = getattr(self.held, name)
        mujoco.mj_forward(model, data)
        return data

    def _destination(self, plan):
        if plan.zone == "拿起":
            return "只提起并保持夹持，等待下一条指令"
        if not plan.tile:
            return "托盘里" if plan.tray_xy_m else f"{plan.zone}区"
        side = "正" if plan.landing_x_m > plan.tray_xy_m[0] else "负"
        return f"托盘内避开方块的空位（X 轴{side}向一侧）"

    def confirm(self, plan: Plan):
        """For a serial event loop, pass the exact plan shown when confirmation was requested."""
        if not isinstance(plan, Plan) or plan is not self.plan or plan.revision != self.revision:
            return dict(status="stale_confirmation", revision=self.revision, motion_started=False,
                        completed=False, message="确认与当前计划不符，未启动搬运。请核对最新要求。")
        return self.turn("确认执行")

    def turn(self, text):
        if self.closed or self.turns >= MAX_TURNS:
            raise ValueError("会话已结束，请重新开始。")
        self.turns += 1
        self.advice = None
        current, self.plan = self.plan, None
        text = text.strip()
        row = dict(input=text, yaw=None if self.vision else self.yaw, scene=self.config["scene"], previews=[], motion_started=False,
                   completed=False)

        def reply(status, message):
            self.last_status = status
            return dict(row, status=status, message=message, revision=self.revision, zone=self.zone,
                        restriction=self.restriction)

        if self.held is not None:
            return self._continue(text, current, row, reply)

        if text == "确认执行":
            if not current or current.revision != self.revision:
                return reply("no_plan", "没有可执行的当前计划，请重新说明任务。")
            try:
                pose = self._locate(row)
            except ValueError as error:
                retry = "调整好后请说“重新观察”。" if self.tray is not None else ""
                return reply("unobserved", f"复查失败，原计划已撤回。{error}。未启动搬运。" + retry)
            if self.tray is not None:
                target = row["observation"].get("tray")
                differences = []
                if pose[0] != current.yaw:
                    differences.append("杯把朝向")
                if pose[1] != current.center_xy_m:
                    differences.append("杯子位置")
                if (tuple(target["center_xy_m"]) if target else None) != current.tray_xy_m:
                    differences.append("托盘位置")
                if mug_things.columns(self.seen)[0] != current.things:
                    differences.append("桌上其他东西")
                if differences:
                    fields = "、".join(differences)
                    return reply("changed", f"{fields}的估计值与原计划不符。已撤回计划，未启动搬运。"
                                 "请重新说明要求，再确认新计划。")
                tile = tuple(target["tile"]) if target and target.get("tile") else None
                if current.zone != "拿起" and (tile != current.tile or current.landing_x_m not in target["landing_x_m"]):
                    return reply("changed", "托盘内的物品或空位已改变，原计划已撤回。请重新观察并确认。未启动搬运。")
            elif pose != (current.yaw, current.center_xy_m):
                return reply("changed", "复查时杯子位置或把手方向发生变化，已撤回计划。请重新说明要求。")
            self.closed = True
            facts, report, self.trace = self.simulate(current, execute=True)
            row.update(part=current.part, report=report, motion_started=report["motion_started"])
            if current.zone == "拿起":
                if not mug_hold.gripped(report, PARTS[current.part]):
                    return reply("failed", "未核实离桌及夹持接触。原因 " + (held_explanation(report["reason"]) or report["reason"]))
                self.held, self.pick = facts["state"], current
                self.closed = False
                row["completed"] = True
                options = "移动或放回原位" if current.tray_xy_m is None else "移动、放回原位或放入托盘"
                return reply("holding", f"已夹住{current.part}并提起，仿真暂停在持杯状态。可继续{options}。")
            if not placed(report, current.part):
                return reply("failed", "仿真未通过搬运验收，请检查当前状态。原因 " + (held_explanation(report["reason"]) or report["reason"]))
            row["completed"] = True
            self.executed_task = facts["task"]
            if self.tray is not None:
                return reply("completed", f"已夹住{current.part}将杯子放进托盘，杯底完全在盘内，已松爪并确认托盘承重。")
            return reply("completed", f"已夹住{current.part}将杯底放入{current.zone}区，已松爪并确认台面支撑。")

        self.revision += 1
        if not text or len(text) > 256:
            self.reset()
            return reply("invalid", "请用 1 到 256 个字符重新描述搬杯任务。")
        if text in ("取消", "取消任务", "停止", "算了", "别动"):
            self.reset()
            return reply("cancelled", "已取消，未启动搬运。")

        if self.tray is not None and not self.contextual:
            if self.staged and re.fullmatch(r"(?:我只需要你|请)?(?:把(?:它|他|杯子))?(?:拿起来|拿起杯子|提起来|举起来)[。！!]?", text):
                self.requested, self.zone = True, "拿起"
            elif re.fullmatch(r"(?:请)?把(?:带把手的)?杯子放(?:到|进)托盘里[。！!]?", text):
                self.requested, self.zone = True, "托盘"
            elif text != "重新观察" or not self.requested:
                self.reset()
                if self.staged:
                    return reply("clarify", "离线只认示例句：“把带把手的杯子放到托盘里”或“把杯子拿起来”。")
                return reply("clarify", "请明确说“把带把手的杯子放到托盘里”。当前仅支持这一项离线任务。")
            return self._preview(row, reply)

        zones = {**TRAY, "拿起": ()} if self.staged else TRAY if self.tray is not None else ZONES
        recheck = self.tray is not None and text == "重新观察"
        if recheck:
            if not (self.requested and self.zone):
                return reply("clarify", "请重新说明搬杯要求和目的地。")
            return self._preview(row, reply)
        proposal = None
        if self.contextual:
            try:
                yaw, center = self._locate(row)
            except ValueError as error:
                if self.tray is not None:
                    self.reset()
                    return reply("unobserved", f"观测失败。{error}。未启动搬运。调整后请重新说明要求。")
                return reply("unobserved", f"观测失败。{error}。未启动搬运。")
            if self.staged and "tray" not in row["observation"] and "托盘" in text and "拿" not in text:
                return reply("unobserved", "未看到托盘。可只拿起杯子，或先放回托盘。")
            space = self._space_feedback(row, reply)
            if space:
                return space
            previous = dict(active=self.requested, zone=self.zone, restriction=self.restriction,
                            status=self.last_status, proposed=current.part if current else None)
            capabilities = {}
            plans = {}
            for area in zones:
                capabilities[area] = {}
                for part in PARTS:
                    plans[area, part], capabilities[area][part] = self._candidate(row, yaw, center, area, part)
            # The previews already account for other things, so the model's input stays as it was verified.
            context = row["context"] = dict(previous=previous, observation={k: v for k, v in row["observation"].items() if k != "things"},
                                            previews=capabilities)
            raw = row["model"] = self.infer(text, context)
        else:
            raw = row["model"] = self.infer(text)
        fields = raw["text"].strip().split("|")
        if self.contextual:
            if len(fields) != 4 or fields[-1] not in (*PARTS, "追问", "受阻", "停止"):
                self.reset()
                return reply("invalid", "模型建议格式无效，已撤回计划。")
            proposal = row["proposal"] = fields.pop()
        if not raw["eos"] or len(fields) != 3 or fields[0] not in ("搬杯", "补充", "取消", "未知", "冲突") or (
                fields[1] not in (*zones, "未提", "撤回") or fields[2] not in (*PARTS, "未提", "不限")):
            self.reset()
            return reply("invalid", "模型回复不完整或格式无效，已撤回计划，请重新说明。")
        action, zone, part = fields
        if action == "取消":
            self.reset()
            return reply("cancelled", "已取消，未启动搬运。")
        if action in ("未知", "冲突"):
            self.reset()
            if action == "冲突":
                return reply("clarify", "要求有冲突，请重新指定一个目的地和允许的抓取部位。")
            if self.staged:
                return reply("clarify", "请说明要只拿起杯子，还是把它放到托盘里。")
            return reply("unsupported", "只支持桌上这只空杯。请重新说明要搬的物品、区域和抓法。")
        if not self.requested and (action != "搬杯" or ("杯" not in text and not self.staged)):
            return reply("clarify", "还没有搬运任务，请说明是否要移动桌上的杯子及放到哪里。")
        if self.requested and zone == part == "未提":
            self.reset()
            return reply("clarify", "无法确认修改内容，旧计划已撤回。请重新说明搬杯要求。")
        if self.staged and STEP.search(text):
            # A plan for the first step alone would silently drop the rest (041). One step per request.
            self.reset()
            return reply("clarify", "分步模式一次只做一步，未启动搬运。请先说“把杯子拿起来”或“放进托盘”，"
                                    "提起后再说下一步，如“向上移 2 厘米”。")
        self.requested = True
        if self.tray is not None and part == "不限" and self.restriction != "不限" and not re.search(
                r"不限|都行|都可以|解除|不再限制|随便|怎么.*都", text):
            self.zone = None
            return reply("clarify", "原抓法限制仍保留。请明确是否解除限制及最终目的地。")
        if part != "未提":
            self.restriction = part
        mentioned = [z for z, words in zones.items() if any(w in text for w in words)]
        if self.staged and zone == "拿起":
            if re.search(r"(?:别|不要|不许|禁止|不用|不能|先不)(?:把.{1,10}?)?(?:拿|抓起|提|举|抬|夹起)", text):
                self.reset()
                return reply("clarify", "已撤回。请明确是否要提起杯子。")
            mentioned = ["拿起"]
        if self.tray is not None and (tray_contradiction(text if zone != "拿起" else text.replace("托盘", ""), self.restriction)
                                      or any(w in text for words in ZONES.values() for w in words)):
            self.zone = None
            return reply("clarify", "目的地或抓法需要重新确认，旧计划已撤回。请说明是否要放入托盘及允许的抓法。")
        if self.tray is None and action == "补充" and explicit_redirect(text, self.zone, zone):
            mentioned = [zone]
        if zone == "撤回" or ((mentioned or zone in zones) and mentioned != [zone]):
            self.zone = None
        elif zone in zones:
            self.zone = zone
        if not self.zone:
            if self.tray is not None:
                return reply("clarify", "只拿起杯子，还是放到托盘里？" if self.staged else "已看到托盘。请确认是否要把杯子放入托盘？")
            return reply("clarify", "请确认杯子要放到靠窗的甲区，还是靠门的乙区？")

        if self.contextual:
            allowed = list(PARTS) if self.restriction == "不限" else [self.restriction]
            evidence = capabilities[self.zone]
            row["previews"] = [dict(part=k, **evidence[k]) for k in allowed]
            feasible = [k for k in allowed if evidence[k]["passed"]]
            if proposal in feasible:
                self.plan = plans[self.zone, proposal]
                row["part"] = proposal
                basis = f"按要求只夹{proposal}" if self.restriction != "不限" else f"建议夹{proposal}"
                if len(feasible) < len(allowed):
                    other = next(k for k in allowed if k not in feasible)
                    basis = f"夹{other}的预演未通过，" + basis
                destination = self._destination(self.plan)
                verb = "" if self.zone == "拿起" else "放到"
                return reply("ready", f"{basis}，{verb}{destination}。{self._around()}预演通过，尚未搬运。输入“确认执行”、修改要求或取消。")
            if proposal == "受阻" and not feasible:
                if self.tray is not None and tray_unreachable(row["previews"]):
                    return reply("blocked", "已看到托盘，但当前抓法无法到达放置位置。请把托盘移近后说“重新观察”。未启动搬运。")
                if row.get("landing_trials"):
                    return reply("blocked", "盘内有空位，但允许的抓法在所试位置均未通过预演。请调整盘中物品或杯子朝向。未启动搬运。")
                detail = "下探会碰撞" if all(c["reason"].endswith(":descend") and
                        "penetration" in c["reason"] for c in row["previews"]) else "未通过预演"
                held = [held_explanation(c["reason"]) for c in row["previews"] if held_explanation(c["reason"])]
                if held and detail == "未通过预演":
                    detail = "未通过预演（" + "；".join(held) + "）"
                return reply("blocked", f"夹{'或'.join(allowed)}{detail}。未启动搬运。"
                             + self._advice(row, self.zone, allowed))
            if self.tray is not None:
                self.zone = None
            return reply("clarify", "当前建议无法确认，未启动搬运。请明确最终区域和允许的抓法。")

        return self._preview(row, reply)

    def _continue(self, text, current, row, reply):
        """The simulator is paused at a verified hold. Only confirmation advances it."""
        execute = text == "确认执行"
        part = self.pick.part
        if execute:
            if not current or current.revision != self.revision:
                return reply("no_plan", "没有待执行动作，仍在持杯。")
            plan = current
        else:
            self.revision += 1
            if not text or len(text) > 256:
                return reply("invalid", "请用 1 到 256 个字符说明下一步。")
            if text in ("取消", "取消任务", "停止", "算了", "别动"):
                return reply("cancelled", "已取消下一步，保持夹持，未松爪。")
            goal, delta = mug_hold.instruction(text, self.infer, row, part, self.pick.tray_xy_m is not None)
            if goal == "取消":
                return reply("cancelled", "已取消下一步，保持夹持，未松爪。")
            if goal == "追问":
                options = "“放回原位”" if self.pick.tray_xy_m is None else "“放回原位”“放进托盘”"
                return reply("clarify", f"还夹着杯子。请给一个方向和距离，如“向上移 2 厘米”，或说{options}。")
            if goal == "托盘" and self.pick.tray_xy_m is None:
                return reply("unobserved", "没有托盘，仍在持杯。可以放回原位。")
            plan = replace(self.pick, revision=self.revision, zone=goal, displacement=delta)
        start = self.held if execute or not (self.things or self.pick.things) else self._as_seen()
        state, report, trace = mug_hold.resume(start, self.task, self.config["fixture"], plan, PARTS[part],
                                               self.on_step if execute else None)
        moving = plan.zone == "移动"
        ok = mug_hold.gripped(report, PARTS[part]) if moving else placed(report, part, continuing=True)
        row.update(part=part, goal=plan.zone)
        row["previews"].append(dict(part=part, passed=ok, reason=report["reason"]))
        if not execute:
            if not ok and any(str(name).startswith("thing_") for contact in (report["phase_checkpoints"] or [{}])[-1].get("blocking_contacts", [])
                              for name in contact[:2]):
                return reply("blocked", "这一步会碰到桌上的其他东西，仍在持杯。请换个目标，或先放回原位，挪开东西后重新拿。")
            if not ok:
                return reply("blocked", f"这一步预演未通过，仍在持杯。请缩短距离或更换目标。原因 {held_explanation(report['reason']) or report['reason']}")
            self.plan = plan
            if moving:
                axis = next(i for i, v in enumerate(plan.displacement) if v)
                value = plan.displacement[axis]
                expected = abs(report["measured_delta_mm"][axis])
                goal = (f"向{('前后','左右','上下')[axis][int(value < 0)]}移动夹爪 {abs(value)*1000:g} mm，"
                        f"预计杯心沿该方向移动 {expected:.1f} mm，继续夹持")
            else:
                goal = "放入托盘并松爪" if plan.zone == "托盘" else "放回原位并松爪"
            return reply("ready", f"从当前持杯位置{goal}。预演通过，请确认。")
        self.trace = trace
        row.update(report=report, motion_started=report["motion_started"], completed=ok)
        if not ok:
            self.closed = True
            return reply("failed", "执行未通过验收，请重置。原因 " + (held_explanation(report["reason"]) or report["reason"]))
        if moving:
            self.held = state
            delta = "、".join(f"{v:+.1f}" for v in report["measured_delta_mm"])
            return reply("holding", f"仍在夹持。杯心实际位移 X、Y、Z 分别为 {delta} mm。请说明下一步。")
        self.held = None
        self.closed = True
        return reply("completed", "已放入托盘并确认托盘承重。" if plan.zone == "托盘" else "已放回原位，松爪并确认桌面承重。")

    def _around(self):
        return f"已避开桌上另外 {len(self.seen)} 件东西，" if self.seen else ""

    def _preview(self, row, reply):
        try:
            yaw, center = self._locate(row)
        except ValueError as error:
            retry = "调整好后请说“重新观察”。" if self.tray is not None else ""
            return reply("unobserved", f"观测失败。{error}。未启动搬运。" + retry)
        if self.zone == "托盘" and "tray" not in row["observation"]:
            return reply("unobserved", "未看到托盘，请调整布景或改为只拿起杯子。")
        space = self._space_feedback(row, reply)
        if space:
            return space
        for candidate in (PARTS if self.restriction == "不限" else [self.restriction]):
            plan, check = self._candidate(row, yaw, center, self.zone, candidate)
            row["previews"].append(dict(part=candidate, **check))
            if plan:
                self.plan = plan
                row["part"] = candidate
                prefix = "夹杯把的预演未通过。" if len(row["previews"]) == 2 else ""
                destination = self._destination(plan)
                verb = "" if self.zone == "拿起" else "把空杯放到"
                return reply("ready", prefix + f"计划夹{candidate}，{verb}{destination}。{self._around()}预演通过，尚未搬运。"
                             "输入“确认执行”、修改要求或取消。")
        if row.get("landing_trials"):
            return reply("blocked", "盘内有空位，但允许的抓法在所试位置均未通过预演。请调整盘中物品或杯子朝向。未启动搬运。")
        if self.tray is not None and tray_unreachable(row["previews"]):
            return reply("blocked", "已看到托盘，但当前抓法无法到达放置位置。请把托盘移近后说“重新观察”。未启动搬运。")
        explanations = []
        for check in row["previews"]:
            explanations.append(check["part"] + "抓法" + preview_explanation(check["reason"]))
        return reply("blocked", "预演受阻，" + "、".join(explanations) + "。未启动搬运。"
                     + self._advice(row, self.zone, [check["part"] for check in row["previews"]]))
