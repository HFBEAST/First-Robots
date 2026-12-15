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
    p.add_argument("--allow-six-requests", action="store_true", required=True)
    args = p.parse_args()
    run(Path(__file__), ROOT / args.config)
