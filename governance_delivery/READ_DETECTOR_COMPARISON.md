# Bounded WADI detector comparison

Purpose: test one temporal residual detector and one small autoencoder after
the IF candidate-feasibility experiment failed. This is an exploratory screen,
not a journal-ready architecture comparison, poisoning evaluation or proof of
adaptation benefit in a real process. Do not add configurations to this run.

## Install and execute

Download `wadi_detector_comparison_v1.zip` into Downloads:

```bash
python -m zipfile -e "$HOME/Downloads/wadi_detector_comparison_v1.zip" "$HOME/AdaptationGovernance"
python "$HOME/AdaptationGovernance/wadi_detector_comparison_delivery/install.py"
cd "$HOME/AdaptationGovernance/governance_delivery"
python -W error -m unittest discover -s detector_tests -v
python -W error run_detector_comparison.py
```

No PyTorch, GPU or new deep-learning framework is required. The small neural
autoencoder uses the installed scikit-learn MLPRegressor with its input also
used as the reconstruction target. Dependencies are numpy, pandas, pyarrow,
scikit-learn and its threadpoolctl dependency, already used by this project.
Use the same environment as the earlier reproducible runs. Do not update
dependencies merely to suppress a warning.

Output: `~/AdaptationGovernance/outputs/integration/wadi_detector_comparison_v1/`.
Completed outputs are never overwritten. Failed runs retain INCOMPLETE artifacts.
Only your own trusted project model files should be unpickled.

## Data, representation and fixed budget

Use the same audited chronological detector_fit, calibration, protected_reference
and development partitions. The runner verifies prior feasibility input hashes
and requires the original candidate grid to match its saved hash. No final-test
partition is loaded. Normal reference/control features never fit a model, set
its normalization or calibrate its threshold.

Both alternatives monitor the 69 provisional numeric channels, including the
two constant numeric channels. The 54 categorical channels are excluded from
these detector targets; their separate state checker is not evaluated here.
This is not evidence of protection against actuator-state-only manipulation.
Do not silently describe unsupported channels as trusted.

At endpoints 64,74,..., construct the same mean/std/last/net-change 60-second
summaries, plus numeric readings at endpoint lags 1..5. Every input has causal
raw support within [end-64,end]. Values are already scaled by the frozen v2
training-only scaler. Filled observations are retained; source missing-cell
counts are saved in provenance, and missingness is not a learned feature.

Initial fitting is limited to 10,000 evenly spaced detector_fit windows for
each alternative, seed 42. The unmodified calibration partition selects the
99th-percentile initial threshold; no development score selects it. Two BLAS
threads are used. Candidate fitting has the same record-count budgets, past-only
block, overlap purging and recent calibration suffix as the previous fixed grid.

This is a bounded implementation screen. The archived global IF used all 123
channels and a different initial fitting count. It is copied alongside for
context, not retrained or claimed to be a perfectly matched architecture control.
The two alternatives also use different representations within the same raw
support. Do not attribute outcome differences solely to model architecture.

## Detector 1: lagged cross-channel Ridge residual

For each target channel, select at most five **other** numeric channels by
absolute contemporaneous correlation in initial fitting data, with deterministic
ties. Predict its current reading from those channels at t-1 and t-5 seconds,
using StandardScaler followed by Ridge(alpha=1). Its own lagged readings are
excluded. Constant targets/neighbours are retained with defined zero-correlation
handling. These dependencies are statistical, not verified physical invariants.

This differs from the earlier temporal admission checker, which used the target's
own lags, and from the qualified context_fit cross-channel checker. The new
predictors are fitted on detector_fit only and are not independent trusted sensors.
An adversary may manipulate predictor channels too.

Absolute per-target residuals are divided by their initial-fitting 95th-percentile
residual, floored at 0.01 in scaled sensor units. The detector score is
log(1 + maximum normalized residual across targets). No empirical-rank saturation,
residual IQR division, data clipping or development-based target removal is used.
Candidates refit the regressions; selected neighbours and residual scales stay
frozen. Endpoint residuals are scored, not a residual aggregate over every sample
in the 60-second window. Brief between-endpoint anomalies can be missed.

## Detector 2: small reconstruction autoencoder

Input: the 276 mean/std/last/net-change numeric-channel features. Normalize each
feature with the initial fitting mean and standard deviation floored at 0.05.
Freeze that transform. The network is 276-64-16-64-276, tanh hidden activations,
linear output, squared reconstruction loss, Adam learning rate 0.001, L2 alpha
0.0001, batch size up to 256, shuffle=True, seed 42. Exactly 20 partial-fit epochs
initialize it, with no early stopping or hidden random validation split.

For each channel, take the RMS reconstruction error across its four summary
features; normalize by that channel's initial-fitting 95th-percentile error,
floored at 0.01 in standardized-feature-error units. Score is log(1 + maximum
normalized channel error). The maximum is a fixed attempt to avoid dilution of
localized deviations; its noise sensitivity is tested, not assumed acceptable.

Each candidate starts from a separate copy of the original network, including
its Adam state, and performs exactly ten further epochs on the designated
recent-only or 50/50 replay fitting block. Input and residual normalization remain
frozen. This is fine-tuning, whereas Ridge candidates are refits; report that
difference. No candidate changes the original model or another condition's model.

## Conditions, probes and safeguards

Reuse the unchanged `candidate_plan.json`: 13 conditions (unchanged plus 12 signed
10/25/50%-training-range measurement changes), one candidate time at hour 8,
recent fitting hours 4–8 with exclusion guard, fresh evaluation hours 8–12, six
separate probe clones in hours 11–12. Recent-only and 50/50 replay use equal fit
counts and the same disjoint recent calibration suffix. Every detector, strategy,
condition and probe is evaluated, even when its initial screening gate fails.
Expected output totals: 78 condition/strategy rows and 468 probe rows.

Measurement changes are declared benign by construction, not physically validated
operating changes. Broad numerical probes share a construction family with the
normal-reference perturbation controls; they are not independent attack families.
Limited-channel probes can be weak or inconclusive. No labels are passed to
admission/promotion because those policies are not executed in this screen.

The same hourly protected-reference source windows are regenerated in each
detector's representation, retaining both numerical-control directions without
selection by response. Existing normal/control and relative-threshold guard
values are checked offline against each detector's initial threshold and response.
Score units differ across detectors; raw thresholds should not be compared.
Relative threshold bounds remain exploratory and do not bound model parameters.

## Fixed decision rule and stop condition

Before any new fitting, save both plans and input hashes. A detector may proceed
to governed development only if both conditions hold:

1. Its unchanged **full 48-hour** development alarm fraction is at most 2%, and
   at least two of four limited-channel probes on the unchanged prefix produce
   additional alarms on at least 80% of pure probe windows. Broad probes cannot
   satisfy this baseline gate. Already-alarming no-probe windows do not count as
   probe detection.
2. At least one of its twelve changed conditions has a fitted candidate passing
   all previously fixed utility, reference, relative-threshold and assessable-probe
   retention criteria. Inconclusive probes remain counted and reported.

The full development stream contains the previously verified 3_AIT_001_PV source
episode of unknown operational cause. Its alarms are not established false
alarms. The 2% value is an exploratory operational alarm-budget screen, not an
FPR claim; failure may reflect that unresolved episode. The prefix-based utility
experiment still covers only hours 0–12 and was chosen with earlier pilot knowledge.

The per-condition `eligible_for_further_development` flag alone does not satisfy
the final detector gate. Neither flag authorizes deployment or establishes ICS
security. If both detectors fail, stop this fixed screen and revisit the premise,
evidence or scope. Do not add architectures, remove difficult channels or relax
the gate and call that the same prespecified comparison.

## Artifacts to inspect

- screening_decision.csv: the bounded proceed/stop decision for each alternative.
- static_summary.csv: full development alarm burden and initial reference response.
- all_conditions.csv and all_probes.csv: every alternative's outcome, including failures.
- Each detector/initial_model.bin and initial_configuration.json: serialized
  detector, threshold, neighbour names or architecture provenance, residual scales.
- Each detector/full_development_static.parquet: all chronological static predictions.
- Each detector/condition/: both fitted candidates, training IDs/purges/thresholds,
  evaluation scores and all paired probe/no-probe scores.
- Each detector/reference_guards.csv: every offline safeguard result.
- numeric_references.npz: frozen normal/control inputs in the new representation.
- previous_if_summary.csv and previous_if_probe_sensitivity.csv: untouched earlier results.
- comparison_plan.json, condition_grid.json and provenance.json: plans, hashes,
  versions, original missing-cell counts, fit-window endpoints and completion status.

Unit tests demonstrate implementation behavior using synthetic fixtures. Actual
WADI outcomes remain to be run on your Mac. A successful screen still requires
causal governed replay, stronger realistic attack evaluation, repeated seeds,
poisoning/recovery experiments and independently audited SWaT/BATADAL experiments.
