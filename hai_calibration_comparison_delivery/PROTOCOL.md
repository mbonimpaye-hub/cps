# HAI channel-calibration comparison v1

## Motivation and status

The completed HAI baseline passed its clean-alarm gate and failed all 24 fixed
synthetic sensitivity conditions. Its response audit found persistent clean score
dominance by P1_PCV02Z and mostly subthreshold changed residual responses.
Those baseline/screen results remain final for that configuration. This package
is ONE separately authorized post-diagnostic correction, not a retroactive change
to the earlier stopping rule and not confirmation of a previously untested idea.

Channel-specific calibration is established methodology; it is not claimed as a
novel defense. Question: can a fixed correction recover sensitivity at controlled
clean alarm rates on a different, previously unscored normal interval? Positive
results would support calibrated sensitivity, not useful adaptation or protection.

## Exactly three rules, same frozen predictors

Let q_j be each normalized absolute ridge residual from the saved detector.
Predictors, neighbours, preprocessing and training residual scales never change.
The copied hai_ridge.py must match the original baseline source hash.

1. archived_global: score log1p(max_j q_j), original archived threshold.
2. matched_global: IDENTICAL score, but threshold q99 from calibration stage 2.
3. channel_calibrated: a_j=max(q99 of q_j on calibration stage 1,0.01);
   score log1p(max_j(q_j/a_j)); threshold q99 from calibration stage 2.

Both empirical quantiles use method=higher; alarms use strict > threshold.
Floor 0.01 is fixed in normalized residual units and prevents division by zero;
it is not selected using reserved outcomes. Every one of the 55 modeled channels
is retained. The 24 channels outside the original detector remain outside it;
there is no new state/constant-channel detector or channel pruning.

The matched global comparator controls for the changed calibration holdout.
Contrast channel_calibrated versus matched_global for the correction effect;
contrast archived_global versus matched_global for holdout-allocation effects.
Do not attribute all differences from archived_global to channel calibration.

## Disjoint calibration before any reserved scoring

Use saved calibration residual arrays and their endpoint rows, not a new model.
The original 90720-row calibration partition is split at local row 45360,
source row 136080. Stage 1 endpoints end before that boundary. Stage 2 support
starts at or after it (endpoint minus 59 >= boundary). Five crossing windows are
purged. Actual counts must be 4531 stage-1 and 4531 stage-2 windows, with no
shared raw support. Reproduce saved aggregate scores/alarms from the residual
archive and check its channel/source-row order before calibration.

Stage-2 observations cannot change per-channel scales. Neither stage uses the
reserved normal interval, development outcomes or attack labels for fitting.
All three rules are fully determined before reserved values are opened.

## Reserved-normal evaluation and known information

Use benign_test from prepared_v2: source train3 rows [287280,478801), 191521
observations, 2020-08-08 05:48:00 through 2020-08-10 11:00:00. This interval was
previously converted, scaled and descriptively audited, but NOT previously scored
by the provided baseline/screen/audit runners. Its raw values were not wholly
unseen. The revised rule was motivated by inspected development and probe results.
This is prospective scoring of a reserved normal interval, not an untouched
original-attack confirmation or a new held-out perturbation family.

The experiment consumes this reserved normal evaluation interval. After this run,
it cannot be reused as untouched confirmation for a revised detector or policy.
No original HAI attack telemetry, context or protected-reference values are read.
The script checks the original and scaled reserved Parquet provenance, one-second
grid and exact scaling correspondence; it does not refit preprocessing. Current
reserved file bytes are hashed at freeze time, because these bytes were not
uploaded to the package author. Prior calibration/baseline metadata are pinned
to received evidence hashes. Hashing in --check/--freeze does not score values.

## Fixed sensitivity conditions

Independent one-hour offsets at reserved-interval hours 8,24,40. At each location:
P1_FT01 alone +/-; P3_FIT01 alone +/-; the same fixed six-channel group +/-;
and all 55 modeled channels +/- as a broad diagnostic. Six-channel group:
P1_FT01,P1_LIT01,P1_PIT01,P2_SIT01,P3_FIT01,P4_ST_PT01.
Each offset is +/-0.5 detector_fit training range, converted with the frozen
preprocessing scale. No clipping, new amplitude or replacement target. These
are the SAME perturbation families as the known development screen, evaluated
in different normal contexts, not physically validated attacks or benign drift.

Use partition-local endpoints 59,69,79,..., stride 10. Only endpoints with full
60-row declared support inside the modified hour enter paired metrics: 355 per
real condition. The actual predictors still use only other-channel lags 1 and 5.
No windows cross a partition boundary. Clean evaluation covers all 19147 reserved
endpoints. One residual computation per modified stream is shared by all rules.
There are 24 underlying conditions and 72 rule/condition rows, not 72 independent
replications. All outcomes are saved regardless of clean-gate failure.

## Predeclared criteria and reporting

For each rule, clean stability requires <=2% alarms overall AND <=5% in every
four-hour block, including the partial last block. Blocks start at the reserved
partition's first timestamp.

Additional alarms are probe & !matched_clean. Suppressed alarms are matched_clean
& !probe, reported separately. Additional fraction denominator is all 355 pure
endpoints. A condition passes if additional fraction >=80% and count >=10.
Sensitivity requires >=2 of six limited conditions passing at EACH location, AND
at least one single target passing in BOTH directions at >=2 of three locations.
Broad conditions never count. Each rule's joint pass requires clean stability
AND sensitivity.

A calibration-recovery finding additionally requires channel_calibrated joint
pass, its overall clean alarm increase versus matched_global <=0.5 percentage
points, and its equal-weight mean additional fraction over the 18 limited
conditions exceeding matched_global by >=10 percentage points. Report all three
rules and all conditions; do not select an alternative using evaluation outcomes.
These finite criteria are design thresholds, not statistical guarantees. No
point adjustment or independent-window confidence interval. Direction/location
contexts and overlapping windows do not establish independent process replications.

If correction fails, retain it as failed and do not search configurations. A pass
only establishes recovery on these fixed numerical controls; any later adaptation,
poisoning or defense claim requires its own frozen utility/sensitivity experiment.
No actual attacks are evaluated, no policy is deployed, and no positive outcome
is guaranteed by the package.

## Execution and preservation

--check verifies pinned dependencies and current reserved bytes; no model scoring.
--freeze exclusively writes a new lock for code, inputs, criteria and environment.
--run verifies identity before an exclusive attempt marker. Failed attempts stay
and block repetition. Do not delete locks/markers or modify original packages.
Final checks verify unchanged predictor serialization, source arrays and hashes.
Commit outputs only after checks pass. Original thresholds/results remain saved.

Outputs: calibration scales/thresholds/support IDs; three-rule clean summary,
four-hour blocks and predictions; 72-row probe summary and per-window paired
scores/alarms; decision, preservation records, identities and output hashes.
No new model pickle is saved because no predictor is trained.

Tests use synthetic fixtures and do not provide actual HAI results. The author
has only received metadata and saved earlier responses, not raw HAI telemetry.
