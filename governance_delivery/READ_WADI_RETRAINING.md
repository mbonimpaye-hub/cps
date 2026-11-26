# WADI actual-model retraining pilot, version 1

This adds a clean original-development replay using real Isolation Forest
refitting, rather than threshold-only adaptation. All eleven local tests passed
with warnings treated as errors, including an end-to-end synthetic project
that actually refits three candidates and has no final-test files.
Actual WADI results must be obtained on your Mac.

## Install and run

Download `wadi_model_retraining_v1.zip` into Downloads, then run:

```bash
python -m zipfile -e "$HOME/Downloads/wadi_model_retraining_v1.zip" "$HOME/AdaptationGovernance"
python "$HOME/AdaptationGovernance/wadi_retraining_delivery/install.py"
cd "$HOME/AdaptationGovernance/governance_delivery"
python -W error -m unittest discover -s retraining_tests -v
python -W error run_wadi_retraining.py
```

The installer adds files without modifying your existing engine, scripts, data
or outputs. Existing identical addon files are allowed; different files block
installation. Dependencies are the same numpy, pandas, pyarrow, scikit-learn and
joblib environment that reproduced your baseline. Use only your trusted local
model/checker artifacts. A different project root can be passed to the runner
with `--root PATH` after installing the scripts beside the governance package.

Completed output:
`~/AdaptationGovernance/outputs/integration/wadi_model_retraining_v1/`

An existing completed directory blocks rerunning. Do not delete previous runs
to change settings: create a clearly versioned new protocol instead. A failed
replay retains its temporary directory marked INCOMPLETE for diagnosis; earlier
input-verification failures write no completed result.

## Fixed comparisons

| Policy | Training admission | Candidate activation |
|---|---|---|
| static | No training | Original model and threshold |
| unconditional_retrain | Every window, regardless of contextual evidence | Immediately after successful fitting; affects next prediction |
| admission_only_retrain | Available contextual evidence and admit decision | Immediately after successful fitting; affects next prediction |
| full_lifecycle | Available contextual evidence and admit decision | Threshold/reference guards, prospective shadow, promotion, probation, rollback |

All four start from the same verified global IF snapshot. Proposal opportunities
occur every four hours after the first aligned endpoint. All adaptive policies
use a four-hour history, sixty-second exclusion guard, at most 1440 windows,
at least 200 windows, seed 42 and 200 trees. Candidate fitting uses the first
80% of admitted records, with fitting windows overlapping the final 20% raw
support purged; the suffix calibrates the candidate threshold at its 99th
percentile. It is not prospective shadow evidence.

Every consumed training ID is excluded from later candidate attempts, even on
fitting failure. The full lifecycle may defer a scheduled opportunity because
it is in shadow, probation or cooldown. Matched opportunities do not imply
identical fitted candidates, counts or training data across policies. The
unconditional baseline also trains on unavailable evidence; this is deliberate.
Admission does not require the active detector to classify the window normal.
That choice is explicit and must be reconsidered if the manuscript specifies
normal-only admission.

The full lifecycle uses the installed engine's fixed Config values, saved in
protocol.json, with minimum training 200 and minimum numerical-control response
0.25. In particular: shadow/probation/cooldown each one hour; minimum 100 fresh
windows per evaluation interval; per-step log-threshold bound 0.10 and original
anchor bound 0.25; reference alarm increase at most 0.005; no loss in aggregate
control response; shadow disagreement at most 0.10 and alarm reduction at least
0.001; probation alarm increase at most 0.01 and disagreement at most 0.10.
These are exploratory fixed settings, not validated optimal parameters.

## Reproduction and source support

Before replay, the runner checks the existing baseline gate and hashes of its
inputs, recomputes temporal/cross-channel/state evidence, verifies saved component
scores/decisions and the combined admission, and reproduces the earlier aligned
static scores. No contextual thresholds, checker models or scaler are refitted.
The state checker uses the original unscaled state values.

The contextual grid starts at raw row 64, versus row 59 in the global baseline
gate. Both use stride ten. The expected aligned clean static result is therefore
17,274 windows, 142 alarms (about 0.8220%), rather than the 17,275 windows and
134 alarms at the earlier offset. This difference was already present in your
threshold-adaptation pilot. The runner verifies exact timestamp alignment and
score reproduction; it does not silently shift the grids or merge by row number.

Each replay observation carries inclusive raw support [end-64,end] because the
temporal checker uses five seconds before the detector's 60-second window.
The engine uses this conservative support for fitting-suffix purging, fresh
shadow/probation evidence and rollback exclusion. Scoring and decisions use
only current/history inputs. For speed, the offline scorer vectorizes individual
frozen-model scores over the replay matrix and exposes only a requested row;
it supplies no future aggregates or labels to training/governance. A future-data
perturbation test verifies unchanged earlier predictions and candidate digests
for all four policies. Wall time is replay cost, not deployment latency.

## Retained reference and numerical controls

Normal evidence is the pre-existing protected_reference partition, sampled at
fixed hourly endpoints starting at row 64: 24 windows for the supplied one-day
file. This subset is deliberately modest, fixed before this run and saved in
reference_features.npz. It does not cover every normal regime.

For every selected window, construct two numerical controls using all numeric
channels with nonzero detector-fit training range. Above: max(value,training_max)
+ training_range; below: min(value,training_min)-training_range, expressed in
the frozen scaled coordinates. Other channels remain unchanged. Both directions
are retained, including any the initial detector fails to flag. No controls are
selected by response, no final-test attacks or their labels are used, and none
of these reference/control features train a candidate or set its threshold.

The initial and candidate responses are logged. A candidate must retain at
least the parent's aggregate control alarm fraction and achieve at least 25%.
If those guards cannot be met, the candidate is withheld; controls are not
replaced until they pass. This finite numerical check is a new explicit evidence
assumption, not proof of physical attack detection or partial-channel threat
coverage. Aggregation can hide changes between control cases. It is not a
general security certificate and must be supplemented in the main evaluation.

## Saved evidence

- protocol.json: full settings and stated assumptions, written before replay.
- provenance.json: input and implementation hashes, versions and reproduction status.
- control_inventory.csv and reference_features.npz: every control, initial score,
  direction, source endpoint, and retained feature matrices.
- recomputed_context.parquet: admission decisions and availability.
- summary.csv and four_hour_summary.csv: all policies, including zero promotions.
- Each policy/predictions.parquet: per-window model version, threshold, score,
  alarm, admission and lifecycle state after that decision. Times are integer
  seconds relative to clock_origin in protocol.json.
- Each policy/schedule.csv: proposal opportunities and actions.
- Each policy/candidates/training.jsonl: attempted fit/calibration IDs, overlap
  purges, candidate digest/threshold, fitting cost and reference responses.
- Each policy/candidates/candidate_N.bin: every fitted candidate, even if rejected.
- Full lifecycle/lifecycle/: ordered events, snapshots, version thresholds and
  terminal status. Other policies save their final serialized model; their
  final threshold/digest are recorded in summary.json.

Do not treat an unfinished terminal shadow/probation as completed validation.
The run reports its terminal state; do not force end-of-stream promotion or rollback.
Model artifacts are Python pickle bytes and should be loaded only from your own
trusted runs. Lifecycle exports are audit bundles, not resumable checkpoints.

## What this pilot can establish

It can establish that fitted-model updates are executed with the intended causal
separation, and compare observed alarm behavior and control response. Existing
development data include the source-recording episode in 3_AIT_001_PV whose
operational cause remains unknown. It remains in the replay. Its alarms must
not be declared false alarms or adaptation benefit from the data alone.

This run has no poisoning stream, independent attack probe, established benign
regime change or independently labeled harm. Fewer alarms are not proven utility;
zero promotions are not demonstrated resistance. The probation rule detects
alarm/disagreement changes, not every harmful decrease in attack sensitivity.
Threshold bounds do not bound fitted-model parameter drift. There is no release
of quarantined data and no production asynchronous training implementation.

Promotion-only and never-promote ablations, repeated seeds, controlled
benefit/sensitivity and poisoning/recovery experiments remain future steps.
SWaT and BATADAL preparation remains separate. Final tests stay untouched.
