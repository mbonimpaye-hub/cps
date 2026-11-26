# Frozen SWaT reference-coverage intervention v1

## Purpose and status
Exploratory development experiment following an inspected failure. Test whether historical single-channel controls connected to a poisoning target change acceptance differently from equally sized controls associated with a structurally disjoint predictor set. No successful defense is assumed. No reserved/original-attack data are read. This is not cross-dataset validation or an untouched confirmatory test.

## Fixed design
Two targets: FIT301 (known case) and the first other channel, in the archived six-channel scope order, that has positive training range and is used by at least one other frozen initial predictor. No target choice uses perturbation scores, poisoning outcomes or development sensitivity. If no second target qualifies, stop; do not replace the rule. The additional target is another development construction, not an independent plant or guaranteed unseen case.

For each target evaluate three candidate conditions: archived clean unfiltered refit, archived useful six-channel positive 25% shift refit, and positive 25% single-target poisoning from hours 4–8. Reuse the archived FIT301 poisoned candidate; fit exactly one additional candidate for the additional target with the same past-only, purged ablation procedure and 99th-percentile calibration. No searches, new detector, admission filter, probation or rollback.

Three reference conditions per target/candidate (18 engine promotion assessments):
1. Original broad numerical references, unchanged.
2. Target-specific controls on the poisoning channel (structurally aligned).
3. Target-specific controls on another varying numeric channel whose affected-predictor set is disjoint from the target's set (structural comparison). Among eligible channels select the closest affected-set size, then original numeric schema order. If none exists, retain the comparison condition as unavailable; do not minimize overlap or substitute another rule.

The directly affected set contains the target predictor and every predictor using the target at lag one or five. This defines structural alignment, not guaranteed dominance. Measure actual dominance and threshold activation; do not choose controls to force either outcome.

Normal references are unchanged: twelve hourly historical protected-reference windows ending at offsets 64+3600k. Reconstruct their features exactly and require equality with the archived twelve normal vectors. New controls use these same 65-row supports. Add +0.5 or -0.5 of the perturbed channel's detector-training range to the last 60 rows, leaving the first five unchanged. Two directions times twelve anchors yield 24 controls per arm. Both new arms have identical anchor, direction, duration, amplitude-fraction and channel-count budgets. The old broad controls have the same number, but a different dimensionality/amplitude construction; no perturbation-strength equivalence is claimed.

Do not tune amplitude or select reference windows after scoring. These historical feature controls are not the later evaluation-probe windows, but share the same additive intervention family. Thus evidence supports at most within-family coverage. No physical feasibility claim.

## Fixed decisions and independent evaluation
Existing threshold bounds, normal-reference allowance, control-recall allowance, minimum control response, shadow criteria and phase timing remain byte unchanged. Unconditional admission with the existing frozen checker's evidence-availability handling is used, as in prior promotion-only ablation. Original broad reference decisions must reproduce on the known candidates. Prediction at endpoint32404 precedes any promotion; deployment starts at32414.

For each control arm separately report parent *additional* control alarms relative to its matched unmodified anchors. Fewer than10 makes control coverage unassessable. This reporting threshold is not silently added to the existing engine: still report its exact decision, but do not interpret an unassessable control set as demonstrated protection. Historical normal labels are not physical-integrity proof.

Offline later probe: same target, +0.5 training range, hours11–12, evaluated on 354 full-support windows, paired with no probe. Poisoning ends at hour8; poisoned and probe-only later input features must be identical. For the useful persistent six-channel shift, compare probes on the shifted background. Never expose evaluation masks or future outcomes to training/gates. Evaluate all candidates forcibly as diagnostics, and conditional policy predictions separately.

Utility:713 complete-support windows after32404 and before39600; compare with static shifted and each arm's clean stream. Reuse the four original utility inequalities (.01 excess, .01 reduction, .01 difference-in-changes, .005 maximum clean increase). The single target probe tests only that response, not the earlier six-probe retention suite. Label any combined utility/retention outcome as *joint_on_single_assessable_probe*, not general secure utility.

Poison suppression: compare poison+probe against probe-only under the same arm; report actual suppression, background losses and added alarms separately, minimum10 baseline additional alarms, harm threshold10%. Report static and forced-candidate comparisons separately. Do not interchange initial and clean-refit baseline denominators.

Coverage: per predictor, count residual-threshold exceedance, max contribution (all ties), and alarm dependence (alarm disappears after removing that contribution). Also remove the whole target-affected set. Removal is offline score attribution, not a new detector or operational policy.

## Interpretation and stopping
Retain all six candidate/target conditions, all three arms, unavailable comparison arms, insufficient control/probe sensitivity and failed useful adaptation. Eighteen repeated engine decisions are not independent trials. New controls rejecting every candidate do not establish useful protection. If target-specific controls do not exercise affected responses, that is failed alignment under the fixed construction, not a reason to strengthen them. One frozen execution only; failed runs retain traces and cannot be silently repeated. No new conditions after results.
