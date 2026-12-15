"""Run the frozen mug astra_session protocol."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from research.protocols.mug_astra_session import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--allow-six-requests", required=True, action="store_true")
    args = parser.parse_args()
    run(Path(__file__), ROOT / args.config)
