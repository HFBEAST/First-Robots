# EXP-20261008-006: Fresh dual-depth/contact task under cylinder X variation

## Question and prerequisites

Does the same fixed cylinder-to-B instruction/skill consume freshly measured source positions rather
than replay nominal joint commands? 001 established planar-depth/calibration semantics; 002 established
the paired-reference known-cylinder estimator; 003/004 established snapshot binding/contact and a fresh
process repeat; 005 established finite language dispatch. These are technically checked prerequisites,
not human-adopted capability claims. This study tests positions, not richer language or agent planning.

## Controls and sequence

Run X=0.300 m first, then 0.290 m, then 0.310 m. Only cylinder.initial_center_world_m[0] changes.
The +/-10 mm values are test points, NOT an adopted reachable interval or accuracy threshold. Freeze
Y=0, initial Z=0.060, dimensions/mass, arm origin/initial joints, fixed-camera poses AND aim points,
rendering, known height/support prior, source offsets, destination B, closure, timings, IK and all gates.
Use the exact instruction `把圆柱放到B区` and the same registered intent for every condition.
No wrist RGB, obstacle, other object/arm, sensor noise, live feedback, LLM, device or service is added.

For each condition build a fresh scene, step the unchanged 2 s fixture settle, and capture both current
depth frames and an empty-cylinder reference at the SAME robot pose. Check all retained geometry poses,
sizes/types and camera calibration against the reference; camera calibration must also exactly equal 001.
Record settled position/velocity and losslessly compressed raw float32 current/reference depths.
Empty-reference against itself must have zero foreground and reject a center estimate.
No segmentation/object ID/world center enters perception; truth is consulted only for fixture checks and
post-fit evaluation. The estimator retains known upright-cylinder/support/height assumptions.

## Predeclared gates and stop conditions

Before dispatch require an unchanged configuration except X, clean stable fixture (positive floor support,
no forbidden contact or simulation warning), reference geometry/calibration consistency, one component per
camera and a valid full-rank estimate. For the nominal case newly captured current/reference arrays must
exactly equal 001/002 and the estimate must equal 005. All ten nominal execution trace arrays, perception,
binding and intent must exactly equal 005; otherwise stop before varying X.

For each non-nominal case both current frames must differ from nominal, and estimated X must move in
the declared direction relative to nominal. This is a responsiveness check, not an accuracy tolerance.
The adapter may change ONLY its three source targets, each exactly estimate+frozen offset; B and all other
parameters must stay unchanged. The instruction/intent remains identical. Execution step 400 must exactly
match that condition's observation qpos/qvel. For a moved source, at least one actual robot qpos/ctrl entry
must differ from nominal: identical commands must not be mislabeled adaptive behavior.
Recomputed perception/binding must equal the pre-dispatch estimate/targets.

Retain existing physical criteria: gated contact closure, opposed jaw contact and no floor support during
lift/transfer, no forbidden collision/limit/warning, full nominal cylinder radius inside the 70 mm B region,
released with floor support. This is regional placement, not point precision. Stop on first failure;
record its phase/reason and unevaluated conditions. Do not retune offsets, closure, camera or B after results.
Report fitted position/radius/residual and settled-truth differences for evaluation only; no new accuracy
or force threshold, causal claim, capability version or workspace range is adopted.

## Provenance and handoff

Commit this plan/config/pre-run record and runner before a clean-checkout formal run. Hash all inputs,
product code/tests, requirements and model assets; capture package versions at start. Null seed is the
deterministic exception: no random sampling/input, fixed rendering/initial conditions and bounded loops.
Keep raw snapshots and actual trajectories per condition, immutable run/result/execution record and a
brief human-reviewable summary. Render non-nominal replay only after execution; replay qpos assignments
are visual reconstruction, not controller actions. Preserve partial results and skipped conditions.

Passing supports ONLY these three local, noiseless virtual X tests with frozen snapshot feed-forward
and this predefined skill. It cannot prove an interval, 2D/3D generalization, closed-loop tracking, general
language/agent collaboration, real-camera calibration or real-arm safety. Human review remains pending.
