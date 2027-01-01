"""Run all research tests, eight files at a time, without the faulty processor core of this computer.

`python -B -X utf8 -m research.protocols.run_tests`, with the project's own Python, from the root; with names (`... run_tests test_suit`) only those. Written after a run on all cores broke off
twice in unrelated tests on 31 December 2026: the core's fault was known and written down (research/reports/20261223-cpu-core-fault.md), but
whoever typed the command had to remember it. The camera tests need another Python, whose path is in research/external/real/python.txt."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
CAMERA = "test_cut_out", "test_see_mug"
PYTHON = ROOT / "research/external/real/python.txt"
GOOD_CORES = 0xFFFCFFF


def spare_core():
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype, k.SetProcessAffinityMask.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t]
        if not k.SetProcessAffinityMask(k.GetCurrentProcess(), GOOD_CORES):
            raise OSError("could not leave out the faulty core")


def one(name):
    camera = name in CAMERA
    if camera and not PYTHON.exists():
        return name, None, ""
    env = dict(os.environ, PYTHONPATH="." if camera else os.pathsep.join(("src", ".")), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    python = PYTHON.read_text(encoding="utf-8").strip() if camera else sys.executable
    done = subprocess.run([python, "-B", "-X", "utf8", "-X", "faulthandler", "-W", "ignore", "-m", "unittest", "research.protocols." + name], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return name, done.returncode == 0, done.stdout + done.stderr


if __name__ == "__main__":
    spare_core()                                           # the tests' processes keep it
    begin, names = time.time(), sys.argv[1:] or sorted(p.stem for p in Path(__file__).parent.glob("test_*.py"))
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(one, names))
    bad = [(n, text) for n, ok, text in got if ok is False]
    for name, text in bad:
        print("FAILED", name, text[-3000:], sep="\n")
    print(f"{len(got)} files, {len(bad)} failed, not run: {[n for n, ok, _ in got if ok is None]}, {time.time() - begin:.0f} s")
    sys.exit(bool(bad))
