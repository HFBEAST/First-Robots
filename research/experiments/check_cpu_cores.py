"""Run one fixed simulation pinned to each performance core and count faults. Reads only, about eight minutes.

python -B -X utf8 research/experiments/check_cpu_cores.py [rounds]
Every core should print only "ready". Core numbers assume two logical processors per performance core, listed first.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from research.protocols.mug_repair_advice import moved  # noqa: E402
from research.protocols.pick_place_evidence import read_json, verified_result  # noqa: E402

CODE = """import ctypes, sys
k = ctypes.WinDLL("kernel32")
k.GetCurrentProcess.restype = ctypes.c_void_p
assert k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t(int(sys.argv[1])))
from contextlib import redirect_stdout
import json
from research.protocols.mug_repair_advice import feasible
with redirect_stdout(sys.stderr):
    out = feasible(*json.load(sys.stdin))
print(json.dumps(out))
"""


def main(rounds=4, cores=8):
    exp = read_json(ROOT / "research/configs/EXP-20261222-106-mug-repair-advice.json")
    found = verified_result(exp["settings"], [])[0]["execution"]["parameters"]
    params = {k: v for k, v in found.items() if k not in ("experiment", "trial")}
    trial = found["trial"]
    job = json.dumps([params, moved([[0.355, 0], 99, [0.355, -0.12]], (0, 0, -5)), trial["command"], trial["extra_tiers"], 1])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

    def lane(core):  # one job at a time per core
        out = []
        for _ in range(rounds):
            done = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", CODE, str(3 << 2 * core)], input=job,
                                  capture_output=True, encoding="utf8", errors="replace", env=env, cwd=ROOT)
            got = json.loads(done.stdout) if done.returncode == 0 else {}
            out.append(got.get("why") or got.get("decision") or f"crash {done.returncode & 0xffffffff:#x}")
        return out

    with ThreadPoolExecutor(cores) as pool:
        for core, out in enumerate(pool.map(lane, range(cores))):
            print(f"P{core}", out, flush=True)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:2]))
