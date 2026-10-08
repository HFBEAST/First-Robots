# Local X variation: stopped at low side-pose IK

Formal run 006 used clean commit `197fd24c1a1c37761155fd0e4a5dcbadb3f39e66`.
The immutable result/run/execution record preserve X300 pass, X290 failure and X310 not evaluated.
Manifest and record-pair validation passed; null seed warning remains under the predeclared exception.
This validates provenance, not successful completion of the full experiment.

X300 freshly captured current/reference frames equal 001/002; all ten execution arrays equal 005.
At X290 both cameras provide one component (4,045 pixels each), estimated center is
`[0.289997872,-0.000000010,0.055] m`, and the three source targets follow the estimate. Calibration,
reference geometry, language intent and snapshot-to-execution state checks pass. Pregrasp completes,
but descend IK reports `no_improving_limited_step` after 16 iterations. The candidate wrist_flex equals
the effective model/actuator lower limit -1.65806 rad; position residual is 0.921 mm and the weighted
pose residual is 2.037 mm. No descend/close/lift/transfer is executed. This does NOT establish that the
robot cannot reach this position with any other approach, configuration or solver.

## Artifact correction

006/X290/lift.png is a misnamed fallback image of the STOPPED PREGRASP, not a lifted object.
Visual inspection confirms the cylinder remains on the floor. Preserve the immutable artifact/hash;
the runner is corrected prospectively to use stopped.png when no transfer phase is present.
The GIF is likewise a partial execution, not a successful task replay. No physical evidence is changed.

## Small isolation check (development diagnostic, not another formal run)

Before further position expansion, hold the exact X290 measured grasp target, model, wrist roll,
gripper=1, numerical settings and all joint/actuator limits fixed. Change ONLY the numerical IK initial
seed: actual stopped X290 robot pose; nominal X300 descend solution; the failed X290 candidate; neutral
initial robot joints. Run four bounded calls to the existing public solve_side_pose, with no motion,
capture, retry loop or new contact/accuracy criterion. Recheck the first output against 006 exactly.

If another seed converges, that supports seed dependence and motivates a separate path/contact check;
it does not authorize executing the alternate solution. If none converges, these four seeds do not
resolve the failure; this is NOT a proof of global infeasibility. A geometry/approach analysis remains
necessary before adjusting a grasp parameter. Do not loosen limits, widen tolerance or rerun X310.

All four seeds failed with `no_improving_limited_step` and wrist_flex=-1.65806 rad. The actual stopped
pose reproduces the formal descend solution dictionary exactly. The nominal case itself still passes.

| Seed | Iterations | Position residual (mm) | Weighted pose residual (mm) |
|---|---:|---:|---:|
| Actual X290 pregrasp | 16 | 0.921 | 2.037 |
| Nominal X300 descend | 2 | 6.793 | 8.160 |
| Failed X290 candidate | 1 | 0.921 | 2.037 |
| Neutral initial | 21 | 1.483 | 2.652 |

This small check did not find a seed-only remedy. The candidate saturating a limit is an observation,
not a global infeasibility proof or adopted causal conclusion. Next isolate low side-grasp geometry/
orientation feasibility at the fixed X290 target BEFORE changing a controller parameter or expanding X.
There is no evidence here of camera failure, language confusion or an execution of the failed IK candidate.

Reproduction (verified interpreter; run from the repository root after the evidence is present):

```python
import json, sys
from pathlib import Path
import numpy as np
root = Path.cwd()
sys.path.insert(0, str(root / "src"))
from first_robots.grasping import build_cylinder_scene, solve_side_pose
result = json.loads((root / "research/reports/EXP-20261008-006-cylinder-x-variation.result.json").read_text(encoding="utf-8"))
nominal, moved = result["observations"]["conditions"]
task = json.loads((root / "config/sim_pick_place.json").read_text(encoding="utf-8"))
model, _ = build_cylinder_scene(root / task["model"], task)
with np.load(root / "research/artifacts/EXP-20261008-006-cylinder-x-variation/X290/trajectory.npz", allow_pickle=False) as trace:
    actual = trace["qpos"][-1, :6].tolist()
seeds = [actual, nominal["task"]["side_pose_solutions"]["descend"]["qpos_rad"], moved["task"]["side_pose_solutions"]["descend"]["qpos_rad"], task["initial_qpos_rad"]]
target = moved["task"]["target_binding"]["source_sites_world_m"]["grasp_site_world_m"]
for index, seed in enumerate(seeds):
    seed = seed.copy()
    seed[5] = 1
    solution = solve_side_pose(model, target, seed, task["side_pose_ik"])
    print(index, solution)
    if index == 0:
        assert solution == moved["task"]["side_pose_solutions"]["descend"]
```

The first diagnostic invocation failed to decode the UTF-8 result with Windows' default GBK codec,
before any IK measurement. It was rerun with explicit UTF-8 and succeeded. This was a data-reading
failure, not another physics failure. Product code/settings were unchanged in this diagnostic; original
run 006 remains immutable. Human adoption and physical capability claims remain pending.
