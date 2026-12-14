"""Product entrypoint for status and bounded virtual single-arm tasks."""

from __future__ import annotations

import argparse
import json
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
        runtime_capabilities=("project_status", "virtual_reach", "virtual_pick_place", "bounded_instruction_preview", "virtual_instruction"),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="First-Robots project entrypoint")
    parser.add_argument("command", nargs="?", choices=("status", "reach", "pick-place", "ground", "instruct"), default="status")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--instruction")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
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
