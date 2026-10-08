# EXP-20261008-002: Known-cylinder center from the frozen contact-scene depth pair

## Question and prerequisites

Can the two fixed depth observations of the current single-arm fixture produce a nondegenerate upright-cylinder
center estimate without receiving its true position? EXP-20261008-001 passed the independent plane check,
camera/frame contracts and unchanged dynamics; 005/006 established the known-coordinate contact task.
The older 028 fitting method is a reference, not an inherited accuracy claim. The current stage stops before
any estimated position is used by control. No wrist RGB, hardware, language, obstacles or multi-robot work.

## Frozen inputs and method

Reuse 001 raw depth, compiled calibration, settled qpos/qvel and result without copying or rewriting them.
Keep config/sim_pick_place.json and config/sim_depth_observation.json unchanged, including offsamples=0.
Reconstruct the current scene at that recorded state and require its newly captured depth to equal the frozen
arrays exactly. Render an empty-reference model compiled from the same robot assets and cameras, without the
cylinder. Set only its robot state from the recorded fixture (read-only observation construction, not execution).
Require every retained geometry world pose and both camera calibrations to match the current scene exactly.

Detector input is paired metric depth plus calibration, never simulator segmentation, cylinder ID, position or
truth-derived pixel bounds. Foreground is positive reference-minus-current depth greater than the existing
numerical rule 32*float32 epsilon*max(1 m, reference depth, current depth) per pixel. This is a virtual round-off
screen, NOT an adopted physical noise/accuracy threshold. Report all 4-connected components without deleting
small ones. The single-object golden case requires one component per camera; ambiguity blocks fitting.
An empty-reference-versus-itself negative control must produce no components and no center estimate.

Unproject all foreground pixels with the validated optical-to-world contract. Under the explicit upright,
single-cylinder prior, retain points below the combined median world Z to avoid the top surface. Solve an
algebraic XY circle by least squares, rejecting fewer than three, nonfinite or rank-deficient side points and
nonpositive fitted radius. Radius is fitted and reported, not forced to the known radius. The center Z is the
PRIOR support-plane Z + known half-height, not a depth-derived height measurement. Nominal radius/half-height
come from the unchanged task configuration, and support plane Z=0 from the fixture.

## Criteria, evaluation and stop conditions

Pass requires the frozen-input replay and reference-geometry/calibration checks, one component in each of two
distinct registered cameras, a finite full-rank circle fit, exact repeated computation from identical inputs,
and the empty negative control. Analytic off-center circle and translated-point tests independently verify
that the estimator follows measured geometry rather than a hard-coded target; malformed contracts and
degenerate data must reject. A missing source, ambiguity or broken prerequisite stops this stage.

Only AFTER the estimator returns, evaluate its XYZ and XY differences against the recorded 001 cylinder
center. Record fitted-radius difference, radial RMS, singular values, component/point counts and median Z.
The compliant settled center is slightly below nominal half-height; report that Z prior discrepancy separately.
No task-ready localization tolerance is adopted here. A pass establishes this estimator's golden-case wiring
and numerical solvability, not sufficient accuracy for grasping, generic recognition or real sensing.

## Evidence and execution

Commit this plan, pre-run record, config, implementation and behavior tests before a clean-checkout formal run.
Hash all frozen inputs, relevant source/tests, requirements and model assets; capture actual package versions
at execution start. Save ONLY new reference depth frames and mask previews, plus immutable result/record/run;
reuse 001 raw input paths instead of duplicating RGB or point clouds derivable from depth/masks/calibration.
Null seed is the explicit deterministic exception: no random sampling is used. Preserve any failed development
attempt and its single-variable isolation here; do not relax criteria after inspecting measured errors.
Technical verification remains pending human review and does not adopt a robot capability.
