"""Ask Astra the frozen 108 questions about SO-101 Bench scenes."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from research.protocols.bench_no_room import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--allow-azure", required=True, action="store_true")
    args = parser.parse_args()
    run(Path(__file__).resolve(), ROOT / args.config)
