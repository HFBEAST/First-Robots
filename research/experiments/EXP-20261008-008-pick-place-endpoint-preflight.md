# EXP-20261008-008: Endpoint preflight before any pick/place motion

## Question and blocking prerequisites

Can the validated 007 geometric query prevent 006's X290 failure BEFORE fixture/pregrasp motion, while
leaving nominal X300 contact execution exactly unchanged? 006 supplies the two original fresh dual-depth
snapshots, source estimates, bindings and independent trajectories. 007 supplies resolved exact-horizontal
endpoint branch evidence. No new positions, camera capture, grasp parameter or path are explored here.

## Controls and scoped change

Keep the runtime task/binding/grounding configs, fixed instruction `把圆柱放到B区`, object dimensions/mass,
Y/Z, nominal camera calibrations, initial joints, closure, timings, B, IK settings and all safety gates.
Use the X300/X290 paired depth snapshots from 006 with calibration from 001; set only each scene's initial
X to that recorded condition, and bind source targets through the original depth adapter, never truth.

Move the existing eight action phases into one authoritative product tuple. Both the controller and
preflight iterate it; six positional phases (pregrasp/descend/lift/transfer/lower/retreat) use the geometric
query with that phase's original open/closed jaw command. Jaw-only phases have no independent site target;
their model/actuator limit validation remains unchanged. Stop on the first blocked/unresolved endpoint
and expose all positional phases not checked. Do not run a shadow controller or predict object attachment.

The controller imports the preflight locally at call time: reachability continues using the existing
grasping-owned robot_limits/phase definition, without duplicating either or creating a top-level import
cycle. Test import-order behavior. Preflight FK uses private data; it never changes task qpos/qvel/ctrl or
steps physics. It returns ready, blocked or unresolved and is NOT a whole-task feasibility certificate.

## Conservative gate semantics

Require a verified exact-horizontal witness for every positional phase before execution. Exact endpoint
unavailability blocks this fixed-horizontal skill; unsupported geometry/numerical uncertainty returns
unresolved and also prevents movement. Neither means every grasp orientation or tolerance-neighbourhood
pose is impossible. This is a conservative extra gate, not a widened capability or relaxed numerical
tolerance. Do not fall back silently, disable the gate, or execute an analytic witness automatically.
On ready, retain the original seed-dependent per-phase numerical solver, sampled path collision check,
actual per-step state/contact/limit/warning gates and release/containment postconditions. Preflight may
pass while a numerical path or contact task still fails; preserve that difference in reason/metadata.

## Predeclared verification and stop conditions

Unit tests: nominal checks all six positional phases without changing task state/configuration; X290
blocks at descend and an unreachable later transfer target blocks before any earlier phase moves;
actual mj_step and numerical-IK spies are never called on those rejections. Unsupported geometry remains
unresolved, not unreachable. Check both module import orders and both open/closed commands. Existing
initial collision, absent opposed grip and too-small B failures must remain distinct despite preflight.

Formal sequence: X300 first, then X290, using the SAME frozen instruction and observations. For X300,
require ready with all six endpoints checked and none skipped; its descend geometric query equals 007.
Actual task completes the original criteria, all ten trace arrays exactly equal 006/X300, and perception,
binding and instruction intent exactly equal 006. Save one independent new trajectory, reuse old replay.
For X290, require blocked at descend with its query equal 007/X290, no numerical IK calls, ZERO mj_step
calls, motion_started=false, completed=false, empty checkpoints/solutions/trajectory and explicit skipped
positional phases. Perception/binding/intent must still equal 006: the early rejection is not bad vision.
A public controller function being invoked is distinct from physics/motion being started; record both.

Stop on first unexpected behavior; preserve failed and skipped cases. An expected X290 rejection counts
as successful gate verification, NEVER successful manipulation. Do not run X310, add a new grasp, retune,
replace physical checks, infer robot capabilities or make a causal claim beyond exact endpoint evidence.

## Evidence and limits

Commit plan/config/pre-run record/code/tests before a clean-checkout formal run. Hash source/tests,
requirements, predecessor result/query, raw snapshots/calibration, baseline trajectory and model assets;
capture package versions at start. Null seed is the deterministic exception: no random inputs, at most
six finite endpoint queries and the existing bounded controller. Record actual spy call counts, per-case
checks and immutable result/record/run. Keep raw 006 inputs in place; no duplicate depth, images or GIFs.
Use a change manifest for the new default rejection/report behavior; human review remains pending.

Passing supports this early endpoint gate with the two recorded virtual tasks. It does not show a
collision-free whole-task plan, stable grip at other positions, automatic replanning, physical hardware
safety or a capability-version adoption. Runtime path failures retain their existing explicit reasons.
