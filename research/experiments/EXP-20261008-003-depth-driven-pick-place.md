# EXP-20261008-003/004: Frozen depth estimate drives contact pick-and-place

## Question and prerequisite evidence

Can the validated dual-depth estimate replace the known source coordinates in the existing contact task?
002 passed foreground/fit and empty-scene checks; 001 passed camera/plane/dynamics prerequisites; 005/006
passed actual known-coordinate contact motion with a fresh-process repeat. None adopts a hardware capability.
The only intended change is the SOURCE of the three source-side position targets, not task geometry or control.

## Frozen controls and input semantics

Load config/sim_pick_place.json unchanged for physical scene initialization, solver, destination, timing,
closure and safety gates. Reuse 001 current depth/calibration and 002 reference depth; do not copy them.
Recompute the estimate from those arrays rather than read a coordinate out of the predecessor report.
Reject missing/wrong camera identities, scene versions, invalid depth, ambiguous detections or degenerate fit
before calling the motion controller. No fallback to known source coordinates is permitted.

config/sim_depth_grasp.json freezes the existing side-grasp geometry relative to an upright nominal center:
pregrasp/lift offset [0,0.015,0.105] m, low grasp offset [0,0.015,0.015] m. Each source site is the measured
center plus its fixed offset. Z remains support-plane plus known half-height prior, not a depth measurement.
The destination transfer/place sites, B region, mass/radius, initial object pose, joint state, actuator command,
collision rules and durations stay unchanged. Scene initialization describes ground truth, but its object
position is never read to calculate these offsets or source targets. Actual object state remains available
to deterministic collision/contact gates and terminal evaluation, not to correct perception/planning.

This is a stationary, frozen-observation FEED-FORWARD experiment. Depth was recorded after 2.0 s of settling;
the existing controller includes a further 0.5 s hold before pregrasp. Compare the execution trace at exactly
the 400th timestep with the recorded 001 qpos/qvel, and report source-center drift over that additional hold
for evaluation only. Require exact state agreement at the observation instant before accepting the run.
Before new execution, require the already-committed 006 trace at that same index to equal 001's recorded state;
this checks the observation/control fixture correspondence without running downstream motion first.
No live acquisition, temporal synchronization, moving-target freshness, wrist RGB, language or obstacles.

## Criteria and stop conditions

The recomputed fit must equal 002's saved estimate exactly. Source targets must equal center + declared offsets;
all other task fields must be unchanged. Behavior tests must show that changing the supplied measured center
changes all three source targets without changing scene truth or destination, and that invalid perception never
calls the controller. Do not claim a passing nominal task alone demonstrates sensitivity to object displacement.

Reuse 005's physical criteria without widening them: limits/finite state, sampled and actual collision gates,
bilateral jaw contact after close/lift/transfer, geometric bottom above Z=0 and no floor force after lift/transfer,
released on support with the whole nominal radius in the predeclared 70 mm B region. B containment does NOT
mean accurate placement at a point; record final center error and maximum simulated contact force separately.
Any prerequisite, phase or terminal failure stops downstream expansion; preserve evidence and isolate the first
broken premise without tuning offsets/closure/region after viewing results.

003 is the first clean-checkout run. Only if it passes, commit its evidence and run 004 in a fresh process from
a clean committed checkout with identical input/configuration. Require exact equality of all trajectory arrays
and the recomputed perception/binding. A mismatch blocks language and workspace expansion.

## Evidence and limits

Commit plan, both pre-run records/configs, public product adapter and tests before formal execution. Capture
actual versions at start and complete input/code/model hashes. Save the effective task configuration, actual
qpos/qvel/ctrl/object/site/contact trajectory, phase/report/record/manifest and a small first-run replay (close,
lift, transfer, final images plus a subsampled GIF). 004 saves its independent trace but reuses 003's replay
instead of duplicating images. Null seed is the explicit deterministic exception: no random sampling.

Technical pass is evidence for this fixed idealized depth-to-action chain only: no general localization tolerance,
physical force safety, real SO-101 feasibility, real camera calibration, live closed-loop vision, RGB contribution,
natural-language understanding, multi-object or multi-robot capability. Human review remains pending.
