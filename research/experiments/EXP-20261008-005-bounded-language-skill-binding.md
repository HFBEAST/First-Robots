# EXP-20261008-005: Bounded instruction to the validated depth/contact skill

## Question and prerequisites

Can explicit, finite Chinese imperative forms bind to the validated cylinder-to-B skill, while missing,
unknown, ambiguous, negated, conditional or compound requests do not dispatch motion? 003/004 passed the
frozen dual-depth/contact chain and exact fresh-process repeat. This stage changes only instruction text;
the same depth/calibration/reference arrays, known height prior, physical task, B region, offsets, timing,
closure, safety and terminal gates remain fixed. No language model/provider/service selection is made here.

## Method and semantic boundary

Use a deliberately bounded, offline grammar, NOT an LLM or general NLU result. Supported forms are
`[请](把|将){object}(放到|搬到|移动到){destination}` and `[请]抓取{object}并放到{destination}`.
Resolve complete object/destination slots against config/sim_instruction_grounding.json. Normalize NFKC,
whitespace and at most one trailing imperative punctuation mark (。/./!/！). Do not remove question marks,
negation, conditions or compound clauses. Full-match only, never keyword/substring recognition or fallback.
The engineering input budget is 256 original Unicode characters; oversized/non-string input rejects.

Object aliases are 圆柱/圆柱体; destination aliases B区/B区域 refer to the existing REGION, not a point.
Unknown or missing slots require clarification; multiple alias matches require clarification, never first-hit
selection. Other forms reject without proposing an action. A strict five-string-field typed intent contains
schema version, action=pick_place, object ID, destination ID and scene version.
It contains NO position, joint values, force, offsets, timing or safety override. Its independent validator
rejects extra/missing fields, wrong types, unregistered IDs, unsupported action or stale scene version.
The fixed execution adapter additionally pins task_cylinder -> region_b before calling the existing skill.
This same validation boundary can later check a model proposal, but no model interface/performance is tested.

## Predeclared corpus, criteria and stop conditions

Freeze the research corpus before implementation/testing. Each text has an explicit expected resolution
status and reason, and successful resolution must equal the same independently declared typed intent.
Supported paraphrases must complete the original contact/placement criteria; ALL 10 trajectory arrays,
perception and target binding must exactly equal 004. Keep one independently generated canonical trajectory;
record per-case equality booleans instead of copying identical trajectories or replay images.
Non-ready instructions must return no intent, controller_invoked=false, completed=false and an empty trace.
Unit spy tests independently verify the motion function was never called, not merely a flag in a report.
Unit tests include alias ambiguity, registered alternate IDs, strict candidate validation, no partial parsing,
and valid language followed by invalid depth: language acceptance cannot bypass perception/safety.

Require all declared cases to meet their expected behaviors; no aggregate percentage or widened accuracy
threshold. A negative case that dispatches motion, mismatched semantic binding or nonidentical positive trace
blocks downstream expansion. Preserve that case and isolate it; do not weaken the corpus or add clauses after
seeing results. The original physical criteria are unchanged, including full cylinder containment in the
70 mm B REGION, not exact point placement. Controller invocation is not synonymous with successful motion.

## Evidence and limits

Commit plan/config/corpus/pre-run record and implementation/tests before a clean-checkout formal run.
Hash all inputs, code/tests, requirements and model assets; capture package versions at execution start.
Save corpus observations, one canonical actual trajectory, immutable result/record/run and a change record.
Reuse 003 replay only after proving trace equality. Null seed is the deterministic exception: no random sampling.
Add a stdlib-only `ground` preview command that never dispatches motion and exposes clarification/rejection.

Success supports only finite grammar, typed binding and dispatch/refusal for this fixed nominal scene.
It does not prove LLM/agent collaboration, unrestricted language understanding, live vision, semantic object
recognition, varied workspace robustness, real-camera correspondence, physical safety or robot capability adoption.
No hardware I/O, service calls, credentials or capability-version changes. Human review remains pending.
