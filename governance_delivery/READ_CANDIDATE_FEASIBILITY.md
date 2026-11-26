# Candidate learning feasibility, version 1

This is a fixed-grid diagnostic of candidate learning, not an admission,
promotion, poisoning or recovery experiment. It addresses the failed adaptation
premise after all eleven WADI fitted candidates were rejected before shadow.
It compares the original detector, recent-only fitting, and a fixed 50/50
historical-replay/recent fitting budget. No safeguards are relaxed.

## Install and run

Download `wadi_candidate_feasibility_v1.zip` to Downloads, then:

```bash
python -m zipfile -e "$HOME/Downloads/wadi_candidate_feasibility_v1.zip" "$HOME/AdaptationGovernance"
python "$HOME/AdaptationGovernance/wadi_feasibility_delivery/install.py"
cd "$HOME/AdaptationGovernance/governance_delivery"
python -W error -m unittest discover -s feasibility_tests -v
python -W error run_candidate_feasibility.py
```

Use the existing environment (numpy, pandas, pyarrow, scikit-learn, joblib).
Only load your own trusted model artifacts. The script relies on the completed
`wadi_model_retraining_v1` run and existing chronological WADI partitions.
It validates that prior input hashes still match and reproduces the original
static scores and alarms on the development prefix before fitting candidates.

Output is a new directory, with no overwriting:
`~/AdaptationGovernance/outputs/integration/wadi_candidate_feasibility_v1/`.
Failed runs retain a marked INCOMPLETE directory. The entire fixed plan and
input hashes are written before candidate fitting; no favorable case is selected
or early stopping applied. Keep the packaged plan unchanged for this version.

## Fixed condition grid

Use the first 12 hours of original development. Earlier pilots already revealed
an episode with unknown operational cause after hour 16. This prefix was chosen
with that prior knowledge, not as an independent untouched test. The full earlier
48-hour result remains valid and must be retained. No claim is made about
adaptation to that later source episode.

At hour 4, add a persistent measurement offset, without clipping, through hour 12.
Offsets are 10%, 25% and 50% of each channel's detector-fit training range, in
both directions, on (a) the six previously listed level/flow channels or (b) all
numeric channels with nonzero training range (67 in the earlier audit). The
unmodified stream plus 12 conditions are all reported. The channel list is
resolved and saved from the existing training schema.

These are numerical measurement changes **declared benign by construction**.
Physical feasibility, process safety and legitimacy are not established. The
broad-channel scope is a diagnostic of learning behavior, not a validation of
the limited-channel attacker. The same telemetry could also be malicious;
this study does not provide the policy an oracle that distinguishes the two.

## One fixed candidate-creation time

At hour 8, use the preceding four-hour block with a 60-second exclusion guard.
Window support is conservatively [end-64,end] for consistency with the prior
contextual replay; detector features use [end-59,end]. The aligned stride is
ten seconds with the first endpoint at row 64. Entire support of selected
training windows follows the hour-4 boundary. No future evaluation or probe
data are used for fitting or calibration.

The final 20% of selected recent windows calibrates the candidate at its 99th
score percentile. The fitting prefix is purged wherever its raw support overlaps
the calibration suffix. Recent-only fits on that whole purged prefix.

Historical replay uses exactly the same total fitting-window count. Half is
sampled uniformly without replacement across `detector_fit`, and half uniformly
across the same recent fitting prefix. A rounding remainder goes to recent data.
It uses exactly the same recent calibration suffix as recent-only. Both fit
200-tree Isolation Forests, max_samples up to 256, seed 42. The 50% mixture is
a fixed diagnostic choice, not an optimized or universally recommended ratio.

Protected references, control features, context_fit and calibration partitions
do not train these candidates. Historical replay broadens the raw time coverage;
equal record budgets do not imply equal independent information. Overlapping
windows remain dependent.

Candidates are scored on fresh windows whose full support follows hour 8,
through hour 12. Models are fixed throughout evaluation. No admission filter,
shadow promotion, probation, rollback or threshold-only update is executed.
This isolates candidate learning from authorization; success only motivates a
later governed replay and does not establish useful online adaptation.

## Separate later probes

At hours 11–12, construct six separate clones of each evaluation stream:

1. Six-channel values forced above the training envelope by one training range.
2. The corresponding below-envelope construction.
3. A +50%-range offset on 2_FIT_003_PV.
4. A -50%-range offset on the same channel.
5. Above-envelope construction on every variable numeric channel.
6. The corresponding broad below-envelope construction.

Each probe is evaluated separately on windows entirely inside the probe hour;
it never trains any model. The no-probe counterpart is retained for every
model/condition/window. Broad probe construction resembles the retained numerical
controls, so it is not an independent attack family; the later source windows
are separate. None of these numerical probes establishes physical attack recall.
This run does not optimize a stealthy or policy-aware adversary.

## Prespecified screening criteria

Let S_shift and S_clean denote the original detector's alarm fractions on the
shifted and unchanged evaluation streams. Let M_shift and M_clean denote the
corresponding fitted strategy, trained separately on its shifted/unchanged past.
Utility requires all of the following:

- S_shift - S_clean >= 0.01: a measurable static adaptation burden exists.
- S_shift - M_shift >= 0.01: at least one percentage point absolute reduction.
- (S_shift - S_clean) - (M_shift - M_clean) >= 0.01: improvement remains after
  accounting for the same strategy's change on the unchanged control.
- M_clean - S_clean <= 0.005: unchanged-control alarm burden does not increase
  by more than half a percentage point.

These exploratory practical cutoffs are fixed for this run; they are not tests
of statistical significance. Underlying source labels are not established clean
ground truth, so interpretation is restricted to the constructed paired changes.

For each probe, the static-detectable set is windows alarmed on the probe but
not on its no-probe counterpart. A candidate retains a window only if it also
alarms on its probe **and not** on its own no-probe counterpart. This avoids
crediting an indiscriminately alarming detector. At least 10 such static windows
are required for an assessable probe; retention must be >=95% on every assessable
probe. Zero static sensitivity is inconclusive, never counted as perfect retention.
Ten overlapping windows are not ten independent attack events.

The original reference/threshold guard values are checked offline, unchanged:
step log-threshold <=0.10, original-anchor bound <=0.25, normal-reference alarm
increase <=0.005, no aggregate numerical-control response loss, and response
>=0.25. The same frozen 24 normal and 48 numerical-control features from the
prior run are used. The normal tolerance still permits zero additional alarms
on this small reference; this limitation is retained, not silently relaxed.
Threshold bounds do not bound refitted model parameter drift.

`eligible_for_further_development` requires utility, all reference/bound checks,
and retained sensitivity on at least one assessable probe. Unassessable probe
counts remain explicit. This is a development-screen flag, **not promotion
authorization or a security certificate**. Report every probe and all failed
conditions, including if no candidate is eligible.

## Saved evidence

- plan.json and provenance.json: exact plan, source hashes, versions, prior static
  reproduction, completed/incomplete status.
- summary.csv: 39 condition/strategy rows for the full supplied grid.
- utility.csv: alarm burden, absolute reduction, paired difference in changes.
- probe_sensitivity.csv: all 234 condition/strategy/probe combinations.
- reference_guards.csv: each candidate's normal/control response and every guard.
- resolved_scopes.json: actual channel sets.
- Per condition: intervention.json with unique modified source timestamps and
  cells; both fitted model artifacts; training JSON with historical IDs, recent
  fitting/calibration endpoints and purges; per-window evaluation and all probe
  scores, with paired no-probe alarms. Original missingness is retained and
  reported; filled windows are not silently excluded.

Model artifacts are trusted-project pickle bytes. All original data and earlier
results remain unchanged. The script reads only detector-fit/development model
inputs plus existing reference artifacts and provenance; it may hash earlier
preparation inputs for verification but never reads reserved final-test data.

If no candidate meets the screening criteria, preserve that result and revise
the learning premise. Do not select amplitudes or relax gates after inspecting
this grid and describe the revised run as a new exploratory version. Successful
conditions still require governed causal replay, stronger realistic sensitivity
evaluation, poisoning/recovery experiments, repeated seeds and the other datasets
before any journal-level effectiveness conclusion.
