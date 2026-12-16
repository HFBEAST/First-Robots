"""Product entrypoint for status and bounded virtual single-arm tasks."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectStatus:
    name: str
    stage: str
    research: str
    runtime_capabilities: tuple[str, ...]


def current_status() -> ProjectStatus:
    """Return only product state; never inspect the optional research sidecar."""
    return ProjectStatus(
        name="First-Robots",
        stage="single_arm_simulation",
        research="optional_active",
        runtime_capabilities=("project_status", "virtual_reach", "virtual_pick_place", "bounded_instruction_preview", "virtual_instruction", "virtual_mug_session"),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="First-Robots project entrypoint")
    parser.add_argument("command", nargs="?", choices=("status", "reach", "pick-place", "ground", "instruct", "mug"), default="status")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--instruction")
    parser.add_argument("--yaw", type=float, default=180, help="仿真杯把方向，默认仅 0、90、180 度")
    parser.add_argument("--continuous-heading", action="store_true", help="托盘仿真从双深度估计连续杯把朝向")
    parser.add_argument("--vision", action="store_true", help="mug 使用双固定深度观测，--yaw 仅设置仿真场景")
    tray = parser.add_mutually_exclusive_group()
    tray.add_argument("--tray-xy", type=float, nargs=2, metavar=("X", "Y"), help="托盘任务，米制坐标仅用于仿真布景")
    tray.add_argument("--missing-tray", action="store_true", help="托盘任务，仿真桌面无托盘")
    parser.add_argument("--tile", type=float, nargs=2, metavar=("X", "HEIGHT"), help="仿真盘内方块的世界 X 和厚度，单位米")
    parser.add_argument("--astra", action="store_true", help="mug 启用双深度和按用量计费的 Azure Astra")
    parser.add_argument("--weights", type=Path, default=Path(".venv/models/Qwen3-4B-Instruct-2507"))
    parser.add_argument("--llm-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--gif", type=Path, help="mug 成功后把实际仿真轨迹保存为新 GIF")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tray_mode = args.tray_xy is not None or args.missing_tray
    if args.continuous_heading:
        if not tray_mode or not 0 <= args.yaw < 360:
            parser.error("--continuous-heading 需要托盘场景，--yaw 须在 [0, 360) 度内。")
    elif args.yaw not in (0, 90, 180):
        parser.error("默认仅支持 0、90、180 度。其他角度请在托盘仿真中启用 --continuous-heading。")
    else:
        args.yaw = int(args.yaw)
    if args.tile and not args.tray_xy:
        parser.error("--tile 需要 --tray-xy。")
    if tray_mode and args.command != "mug":
        parser.error("托盘模式仅用于 mug。")
    if (args.vision or args.astra) and args.command != "mug":
        parser.error("--vision 和 --astra 仅用于 mug")
    if args.command == "mug":
        if args.config:
            parser.error("mug 使用固定单杯场景，不能覆盖配置。")
        if args.gif and (args.gif.exists() or args.gif.suffix.lower() != ".gif" or not args.gif.parent.is_dir()):
            parser.error("请指定已有目录下尚不存在的 .gif 文件。")
        try:
            from .mug_language import local_model
            from .mug_session import MugSession, MAX_TURNS, TrayScene

            tray = TrayScene(tuple(args.tray_xy) if args.tray_xy else None) if tray_mode else None
            if args.tile:
                tray.tile = tuple(args.tile)
            if args.astra:
                from .mug_astra import astra_model
                model = astra_model(tray=tray_mode)
                mode = "双固定深度 · Azure Astra（按用量计费，发送本轮文字与结构化仿真状态）"
            elif tray_mode:
                model = nullcontext((None, None))
                mode = "双固定深度 · 离线限定指令"
            else:
                model = local_model(args.llm_python, args.weights)
                mode = "本地 Qwen · " + ("双固定深度观测" if args.vision else f"已知朝向 {args.yaw}°")
            hint = "把带把手的杯子放到托盘里。" if tray_mode else "甲区靠窗，乙区靠门。"
            print(f"单杯仿真 · {mode} · {hint}", flush=True)
            with model as (_, infer):
                session = MugSession(infer, args.yaw, vision=args.vision, contextual=args.astra, tray=tray,
                                     continuous_heading=args.continuous_heading)
                for index in range(MAX_TURNS):
                    text = args.instruction if index == 0 and args.instruction is not None else input("你 > ")
                    if text.strip() == "退出":
                        return 2
                    result = session.turn(text)
                    if "observation" in result:
                        obs = result["observation"]
                        x, y = obs["center_xy_m"]
                        direction = f"{obs['yaw']:.2f}" if args.continuous_heading else str(obs["yaw"])
                        print(f"双深度 > 杯心 ({1000*x:.1f}, {1000*y:.1f}) mm，杯把方向 {direction}°。")
                        if "tray" in obs:
                            x, y = obs["tray"]["center_xy_m"]
                            print(f"双深度 > 托盘中心 ({1000*x:.1f}, {1000*y:.1f}) mm。")
                    print("机械臂 >", result["message"], flush=True)
                    if session.closed:
                        if args.gif and result["completed"]:
                            from .mug import save_replay
                            try:
                                save_replay(args.gif, session.executed_task, session.yaw, session.trace)
                            except (ImportError, OSError, ValueError, RuntimeError) as error:
                                parser.exit(1, f"仿真搬运已完成，但 GIF 导出失败。{error}\n")
                            print(f"回放已保存到 {args.gif}（绿色为目标区域）。")
                        return 0 if result["completed"] else 1
                    if result["status"] == "cancelled":
                        return 2
                print("已达会话轮数上限，未启动搬运。")
                return 2
        except EOFError:
            print("输入结束，未启动搬运。")
            return 2
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f"仿真会话中断，未确认完成。{error}\n")
    if args.command == "status":
        print(json.dumps(asdict(current_status()), ensure_ascii=False, indent=2))
        return 0
    if args.command in ("ground", "instruct") and args.instruction is None:
        parser.error(f"{args.command} requires --instruction")
    if args.command == "ground":
        from .language import resolve_instruction

        context = json.loads((args.config or Path("config/sim_instruction_grounding.json")).read_text(encoding="utf-8"))
        resolution = resolve_instruction(args.instruction, context)
        print(json.dumps(asdict(resolution), ensure_ascii=False, indent=2))
        return 0 if resolution.status == "ready" else 2
    if args.command == "instruct":
        from .feedback import instruction_feedback
        try:
            from .visual_grasping import simulate_scene_instruction
        except ModuleNotFoundError as error:
            if error.name not in ("mujoco", "numpy"):
                raise
            parser.exit(1, "请先激活已安装 requirements-simulation.txt 的 Python 仿真环境。\n")

        observation = json.loads(Path("config/sim_depth_observation.json").read_text(encoding="utf-8"))
        binding = json.loads(Path("config/sim_depth_grasp.json").read_text(encoding="utf-8"))
        context = json.loads(Path("config/sim_instruction_grounding.json").read_text(encoding="utf-8"))
        task = json.loads((args.config or Path(observation["task_configuration"])).read_text(encoding="utf-8"))
        report, _ = simulate_scene_instruction(args.instruction, context, Path(task["model"]), task, observation, binding)
        feedback = instruction_feedback(report)
        print(json.dumps(feedback, ensure_ascii=False, indent=2, allow_nan=False))
        if feedback["status"] in ("needs_clarification", "rejected"):
            return 2
        return 0 if feedback["completed"] else 1
    config_path = args.config or Path("config/sim_pick_place.json" if args.command == "pick-place" else "config/sim_reach.json")
    configuration = json.loads(config_path.read_text(encoding="utf-8"))
    if args.command == "pick-place":
        from .grasping import simulate_pick_place

        report, _ = simulate_pick_place(Path(configuration["model"]), configuration)
        passed = report["completed"]
    else:
        from .simulation import simulate_reach

        report, _ = simulate_reach(Path(configuration["model"]), configuration)
        passed = report["reason"] == "motion_completed"
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
