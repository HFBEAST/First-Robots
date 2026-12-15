"""Run a separately authorized Azure dialogue comparison."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from research.protocols.mug_azure import run

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=Path)
    budget = p.add_mutually_exclusive_group(required=True)
    budget.add_argument("--allow-six-requests", action="store_true")
    budget.add_argument("--allow-scenario-requests", action="store_true")
    args = p.parse_args()
    run(Path(__file__), ROOT / args.config, scenarios=args.allow_scenario_requests)
