# HAI fixed ridge baseline v1

## Question and scope

Does one frozen cross-channel ridge detector have acceptably stable clean
alarm activity on the chronological HAI development interval? This is a baseline
stage, not poisoning replication or defense validation. No development scores
were available when this configuration was chosen. Descriptive metadata for all
normal training-source rows have been inspected, including reserved normal data.
Do not claim these raw normal observations were never read during preprocessing.

## Inputs and eligibility

Reads exactly scaled detector_fit/train1.parquet, calibration/train2.parquet,
development/train3.parquet, plus the four received preprocessing metadata files.
Never opens context_fit, protected_reference, benign_test, original attack CSVs,
or SWaT data. Supplied metadata must match byte for byte. Current Parquet hashes
are frozen locally; Parquet bytes were not uploaded here, so source provenance
relies on preprocessing checks rather than an independently reproduced CSV audit.

Eligible targets: >20 distinct detector_fit observations, in scaler schema order.
Received metadata produce 55 targets. Excluded: 22 training constants and two
low-cardinality channels. All remain in processed data. There is no separate
categorical-state or constant-channel alarm in this baseline. Numerical
eligibility is not a claim that every target is a physical continuous sensor.

## Fixed model

Partition-local endpoints 59,69,79,... with stride ten seconds. Declare conservative
support [endpoint-59, endpoint], wholly inside one partition/source. Five OTHER
eligible channels at endpoint-1 and endpoint-5 provide ten inputs per target.
No own-channel input at any lag; no 60-row summary features. The 60-row context
is a conservative grid/support convention; actual predictors use the stated lags.
This HAI implementation is not numerically equivalent to the SWaT feature model.

Choose at most 12000 evenly spaced fitting endpoints from detector_fit only.
Select five neighbours by absolute Pearson association between the current target
and other channel at t-1 on those endpoints. Ties use original schema order;
zero-variance sampled vectors receive zero association. No reduced-neighbour
fallback. Predictor: StandardScaler -> Ridge(alpha=1, intercept enabled).
Normalize each absolute residual by max(training residual q95,0.01), in the
preprocessed channel units. Score = log(1+max(normalized absolute residuals)).
All neighbour/model/normalization fitting uses detector_fit only.

Threshold: calibration empirical q99, method=higher. Alarm iff score > threshold.
Use all calibration endpoints; no labels supplied to the detector. No retraining,
admission, promotion, probation or rollback. Limit numerical libraries to two CPU
threads. Ridge is deterministic under the frozen environment.

Expected endpoint counts: detector_fit 21595 (12000 used), calibration 9067,
development 28723. Check schema, row provenance, lengths, one-second grids and
first/last timestamps before using any Parquet values.

## Clean stability rule and stopping

Pass if development overall alarm fraction <=2% AND each four-hour block <=5%.
Blocks are elapsed time from development partition start, including a partial
last block. These are design gates, not guarantees or statistical confidence
bounds. If either fails, stop this fixed baseline branch; do not tune on its
outcomes. Passing permits consideration of a separately frozen sensitivity
protocol; it does not establish that any probe or attack is detectable.
Overlapping decision windows are not independent observations. Report counts,
fractions, contiguous alarm runs and block variation; no point adjustment or
independent-window confidence interval.

## Reproduction and outputs

--check verifies required files/metadata and hashes allowed inputs; no telemetry
is scored. --freeze exclusively creates lock.json containing input/code/protocol
hashes and environment versions. --run requires exact identity before creating
an exclusive attempt marker. Changed inputs stop before fitting. A failed fitting
attempt retains its marker and blocks repetition; do not delete it or the lock.
Source/input identities are checked again before committing results atomically.
No existing output is overwritten. Pickle round-trip fitting scores are checked.
Load pickle only from this trusted local run.

Outputs: detector.pkl, exact fit IDs, predictor neighbours/scales, threshold,
calibration/development scores and alarms, all normalized per-channel residuals,
four-hour blocks, contributor summaries, frozen identity and output hashes.
Contributor summaries count the first argmax (schema-order tie break), not causal
necessity. Full residual arrays permit later all-tie and dependence analysis.
Future analysis must preserve these original outputs.

No physical-feasibility, stealth, attack-detection or effective-defense claim can
follow from this run. A later protocol must jointly assess sensitivity and useful
adaptation, with finite controls that have sufficient baseline response.
