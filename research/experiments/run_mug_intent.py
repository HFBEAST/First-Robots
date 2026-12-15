"""Entry for isolated mug semantics and matched prompt evaluation."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from research.protocols.mug_intent import run

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--llm-python", required=True, type=Path)
    p.add_argument("--weights", required=True, type=Path)
    args = p.parse_args()
    run(Path(__file__), ROOT / args.config, args.llm_python, args.weights)
