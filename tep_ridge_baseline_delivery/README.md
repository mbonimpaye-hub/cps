# TEP ridge baseline and fixed sensitivity screen v1

Use the existing AdaptationGovernance virtual environment. Dependencies: numpy, pandas,
pyarrow, scikit-learn and threadpoolctl. CPU execution uses at most two numerical-library threads.
No automatic installation or network access occurs.

```
python -W error -m unittest discover -s tests -v
python -W error run_baseline.py --check
python -W error run_baseline.py --freeze
python -W error run_baseline.py --run
```

Defaults:
- Input: ~/AdaptationGovernance/data/processed/tep/prepared_v1
- Lock: ~/AdaptationGovernance/configs/tep/ridge_baseline_v1
- Output: ~/AdaptationGovernance/outputs/pilots/tep_ridge_baseline_v1

## Scope

This package checks the supplied preparation metadata byte-for-byte and opens only three
scaled telemetry files: detector_fit, calibration, development. It does not open the source ZIP,
context_fit, protected_reference, benign_test or any faulty/testing telemetry.
Preparation transformed reserved normal data earlier; this experiment does not evaluate it.

All target selection, neighbor selection, predictors and training residual scales use detector_fit only.
Targets have more than 20 distinct fitting values. Every predictor uses five OTHER eligible
channels selected by absolute training correlation to lag-one inputs, stable schema-order ties.
Each neighbor contributes lags one and five. StandardScaler + Ridge(alpha=1) is fitted on all
9000 eligible training endpoints. These are sample indices, not seconds.
Endpoints start at sample 60 and advance by 10, restarting at each run. The declared conservative
support is 60 samples; actual predictor lags reach back five samples. Metadata never enters predictors.

Normalized residuals divide absolute prediction errors by max(training residual q95, 0.01).
Primary channel calibration uses runs 276–312 (C1) to set each channel's residual q99
(floor 0.01), then runs 313–350 (C2) to set the q99 of log1p(max(channel-adjusted residual)).
Quantiles use the 'higher' rule, alarms use strict greater-than. The global comparator uses
the same fitted predictors/residuals and C2, without the additional channel calibration.
It is descriptive and cannot replace the primary rule after outcomes are known.
This choice is informed by the previous HAI analysis; it is fixed before TEP scoring.

## Prespecified gates and interventions

Primary clean gate: development overall alarms <=2%; at least 90% of development runs
have <=5% alarms. If it fails, save the baseline result and skip the sensitivity screen.

If it passes, apply each sign of a 50% detector-fit raw-range sensor offset at samples 201–400
of EACH development run. Singles: xmeas_1 and xmeas_7. Six-channel group: xmeas_1 through
xmeas_6. Broad diagnostic: all eligible target channels. No clipping or physical feasibility is claimed.
The stored scaler converts raw-range offsets into scaled units without refitting.
Only 15 endpoints per run have their full 60-sample support within the intervention.
Report added and suppressed alarms separately, matched against the unchanged run.

A condition passes with >=80% additional alarm windows and >=10 additional alarms.
Sensitivity gate: >=80% of runs pass at least two of the six limited conditions AND
one fixed single target passes both signs in >=80% of runs. Broad controls cannot satisfy it.
The 50 run groups are descriptive repetitions, not assumed statistically independent samples.
No uncertainty interval treating overlapping windows as independent is produced.

The protocol is in protocol.json. No automatic search, replacement targets, offset increases,
or threshold changes follow a failure. Passing authorizes only design of the next protocol;
it is not adaptation utility, poisoning defense, or real process-fault detection evidence.

## Reproduction and failure handling

Freeze hashes code, protocol, permitted inputs, metadata and environment. --run verifies them,
creates an exclusive attempt marker before fitting, and checks the identities again before committing.
Existing locks/results are not overwritten. A failed attempt blocks repetition; retain the error
and report it rather than deleting the marker. Temporary incomplete output alone is removed.

Results include model, fit identifiers, per-channel predictor specifications, calibration support,
residual arrays, clean predictions, per-run summaries, paired probe predictions (if executed),
decision.json, source lock and output hashes. Do not unpickle models from untrusted sources.

Synthetic tests cover run boundaries, causal inputs, source preservation, serialization,
calibration separation, paired metrics, complete execution without reserved files, tamper
rejection and attempt guards. They are software validation, not actual TEP findings.
