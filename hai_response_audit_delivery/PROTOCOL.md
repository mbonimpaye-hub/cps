# HAI response attribution audit v1

Retrospective explanation of the completed, FAILED 24-condition sensitivity
screen. It does not reopen detector selection, revise a gate, or create a defense.

## Frozen scope

Recompute the exact same conditions, locations, amplitudes, signs, pure endpoints,
model and threshold as hai_sensitivity_screen_v1. No new perturbations, fitting,
channel removal, recalibration, or operational policy. Only development telemetry,
training-derived metadata and previously saved responses are used. Calibration
residual arrays are read as saved artifacts; calibration telemetry is not reopened.
Context, protected reference, benign_test and original attack telemetry stay closed.

The prior failed gate remains the final decision for this detector branch. This
analysis was designed after the failure and baseline contributor table were seen;
it is exploratory attribution, not a preregistered mechanism confirmation.

## Explanatory questions

1. How concentrated is the maximum-residual score in calibration and development?
2. Which per-channel residuals change under each fixed probe?
3. Are the changed residuals large enough to exceed the EXISTING global threshold?
4. When individual residuals change, does the aggregate score remain unchanged?

Training predictor neighbours and residual scales remain fixed. For each
intervention the structurally affected predictor set contains each directly
modified target and every predictor consuming any modified channel at either
lag. This is a possible-influence set, not a claim that every member changes.

Select a DESCRIPTIVE dominant channel by the largest count of first-argmax clean
development residuals (ties use schema order). This selection labels an existing
trajectory; it is not used to choose new probes or train a model. Record all tied
maximum counts in per-channel baseline statistics.

Let q_j be normalized absolute residual, s=log(1+max_j q_j), tau the frozen score
threshold, and c=expm1(tau). Channel activation means q_j>c. Aggregate dominance
means q_j equals the maximum, including ties. These are distinct properties.
For each probe report affected residual changes, activation and maxima, dominant
channel contribution, and aggregate score changes. A changed affected residual
with unchanged aggregate score is descriptive evidence of hidden numerical
response. It does not alone establish loss of a response that would otherwise
cross the alarm threshold. Do not conflate hidden subthreshold changes with
missed physical attacks or poisoning-induced suppression.

Also report whether the maximum of OTHER residuals exceeds c, with the same
threshold unchanged. This is an offline attribution statistic, not a new detector
with a removed channel, not a recalibrated counterfactual, and not a defense result.
Absolute residual magnitudes are converted back to original channel units using
frozen model residual scale and preprocessing scale. No physical cause is inferred.

## Reproduction and tolerance

Reproduce the full clean development scores, exact alarm decisions, endpoint rows
and timestamps. Reproduce full stored per-channel development residuals. For all
24 probe conditions, reproduce saved paired endpoints, timestamps, clean/probe
scores, exact alarm flags and every numeric summary metric. Floating comparisons
use atol=rtol=1e-10; normalized-residual change count uses absolute delta>1e-10.
Score-unchanged uses numpy.isclose with atol=rtol=1e-10. Record these choices;
last-bit differences are not mechanistic changes. Archived scores reproduce
within tolerance rather than being falsely described as bit-identical.

## Integrity and operation

Verify original sensitivity source pins, baseline and sensitivity identities,
prior output manifests and the same software environment. Audit --freeze stores
a new identity; it does not edit earlier locks. --run creates an exclusive attempt
marker. Failed attempts remain; do not delete them to repeat. Model serialization
and original development arrays must remain unchanged; identities are rechecked
before atomically committing output. Earlier files are never modified.

Outputs: baseline_residuals.csv (per-channel calibration/development statistics),
response_summary.csv (24 conditions), channel_responses.csv (24 x 55 channel rows),
window_attribution.parquet, audit_summary.json, frozen_identity.json and hashes.
No automatic mechanism verdict or revised sensitivity gate is generated. Inspect
these together before naming threshold inflation or score masking as the cause.

Tests use synthetic fixtures from the previously installed sensitivity package.
No actual HAI values are available in the author's environment. The tests exercise
a complete prior screen plus the audit, causal-set definitions, ties, activation
versus dominance, threshold conversion and output tamper rejection.
