# EXP-20261008-007: Model-derived horizontal side-pose endpoint query

## Question and prerequisite boundary

Can a reusable bounded geometric query distinguish an endpoint constraint failure from a local numerical
IK failure BEFORE motion? 006 preserves fresh X300 success and X290 descend failure; its detection,
calibration, binding and snapshot gates passed, while X310 was skipped. Use ONLY the two recorded grasp
targets and their recorded numerical-IK initial robot states. Do not rerun contact, expand positions,
change height/roll/offsets/limits/tolerance, or infer a new robot capability from a solver result.

## Derivation and model contract

Use the pinned Menagerie SO-101 model, not guessed arm lengths. At zero robot joint coordinates and the
configured wrist roll, read MuJoCo world joint anchors/axes and gripperframe position/approach. Require
a fixed base, serial five-hinge arm followed by the independent jaw, zero joint references, pan about
-world-Z, three parallel pitch axes +world-Y, fixed roll axis -world-X, site on the roll body, and the
zero-pose site approach +world-X. Reject unsupported geometry as unresolved, never as unreachable.
Structural equality uses only 64*float64 epsilon round-off screening, NOT a physical safety tolerance.

Define pan pivot P, shoulder pivot S, elbow E, wrist W and site G, all from the model. Let D=S-P,
A=E-S, B=W-E, C=G-W. The A/B vectors must have zero lateral Y within the structural numerical screen.
For a horizontal approach, pitch sum c=q_shoulder+q_elbow+q_wrist is an integer multiple of pi.
All four positioning-joint limits must be strictly within (-pi,pi), and the summed pitch limits must
lie strictly within (-2*pi,2*pi), so only c=-pi,0,+pi are relevant.
This enumerates forward AND reverse horizontal approaches, not merely the previously converged branch.

In the pan-local frame, lateral offset L=D_y+C_y is fixed. For target relative to P, each admissible
signed radial branch is r=+/-sqrt(target_x^2+target_y^2-L^2), with pan angle derived from atan2.
Rotate C in the XZ plane by -c; subtract D and rotated C from [r,target_z] to form a two-link wrist target.
The two link lengths and zero-angle directions come from A/B. Apply cosine law, enumerate both elbow
branches and equivalent angles within the supported limits, then compute wrist pitch from the sum.
Record every excluded joint and deficit; do not clip a candidate into validity or relax a limit.
Finite arithmetic ambiguity near a discriminant/singular/limit boundary returns unresolved if it can
affect a negative conclusion. A valid candidate must pass independent MuJoCo FK, exact configured limits,
and the EXISTING weighted position/horizontal residual criterion. FK disagreement makes the query
unresolved, not an authoritative negative answer.

## Correctness gates and execution scope

Public product query takes model, site target, existing side_pose_ik settings and jaw command; it returns
endpoint_reachable, endpoint_unreachable or unresolved with branch/candidate evidence. A negative status
is scoped to the exact horizontal endpoint, supported model and configured roll/limits, not all grasp
orientations, tolerance neighbourhoods, collision-free paths, forces or real hardware. The query calls
FK only; no mj_step, actuator command, old iterative solve, research read or physical controller dispatch.
No cache/map, task preflight integration, path planner, new CLI, language or multi-agent change this stage.

Unit tests must derive targets with independent FK from legal joint configurations, exercise pan,
shoulder/elbow combinations, both horizontal directions, changed model dimensions/translation, invalid
inputs and unsupported axes/limits. Check each reachable witness in FK and reject a geometrically far
target without treating iterative failure as proof. Spy against mj_step/numerical IK. Preserve existing
30 tests and contact baseline unchanged. At X300 require a valid witness matching the stored successful
endpoint; X290 may yield a valid alternate witness OR complete branch exclusion, but unresolved blocks
this stage. If a valid alternate witness exists, record it without executing it; collision/contact need
a separate plan. Do not force agreement with the old local IK failure.

## Measurement and stop conditions

Commit code/tests/plan/config/pre-run record before a clean-checkout formal run. Hash source, tests,
configuration, predecessor result/trajectory and all model assets. Capture package versions at start.
Save branch evidence and FK checks; reuse 006 raw depth/trajectory, do not duplicate them or add videos.
Repeat each geometric result five times and require exact dictionary equality. For each of two targets,
time 100 alternating geometric/numerical queries after five warm-up calls; record every elapsed sample,
median/p95/max separately. Both use one already compiled model, identical target/settings/jaw and the
recorded numerical seed; geometric queries intentionally have no seed. Timing includes each query's
model extraction/FK, not model compilation or any motion. Performance is descriptive only: no speed
threshold or real-time guarantee is adopted, and the methods have different completeness contracts.

Stop on first model/FK/repeat/prerequisite contradiction and record skipped targets. The nominal witness
is a blocking prerequisite before interpreting the failed endpoint. Null seed is the deterministic
exception: no random input; finite analytic branches and fixed repetitions. Human review remains pending.

## Primary method references (checked 2026-10-08)

- [Modern Robotics: analytic inverse kinematics](https://modernrobotics.northwestern.edu/nu-gm-book-resource/inverse-kinematics-of-open-chains/)
  describes geometry/cosine-law branches; it does NOT prove our SO-101 adaptation.
- [Modern Robotics: numerical IK](https://modernrobotics.northwestern.edu/nu-gm-book-resource/6-2-numerical-inverse-kinematics-part-1-of-2/)
  explains initial-guess dependence; it does NOT establish the cause of 006.
- [MuJoCo API types](https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html)
  documents model/data fields used for anchors, axes and FK verification.

The upstream model remains Apache-2.0, revision da76818e269b82289eba39808e2fb91d679d6994;
assets/so101/PROVENANCE.json pins XML hashes. No upstream files, licence or hardware configuration change.
