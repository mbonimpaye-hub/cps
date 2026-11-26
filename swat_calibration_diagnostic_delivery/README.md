# SWaT calibration-selection diagnostic v1

This package investigates the zero-deployment result of the completed admission/promotion ablation. It performs a mechanism diagnostic on already inspected development data. It is not a new validated defense and does not change the original experiment or the existing promotion bounds.

## Fixed question and design

Does selecting calibration observations using contextual admission change a candidate's threshold and alarm burden, independently of its fitted coefficients?

Use the exact20 existing development streams. Select valid past windows with full support beginning>=14400 and endpoint<=28740, subject to the original four-hour horizon/60-second guard/max1440 window cap. Before applying admission filters, establish a common chronological80/20 fit/holdout split; purge fitting supports overlapping the holdout. Then cross:

| Fitting data | Threshold holdout |
|---|---|
| Unfiltered valid fitting observations | Unfiltered valid holdout |
| Same fitted model as above | Admitted subset of the same holdout |
| Admitted fitting observations | Unfiltered valid holdout |
| Same fitted model as above | Admitted subset of the same holdout |

This yields80 diagnostic cells. The minimum fitting/holdout counts are100/30, with at least200 eligible snapshot observations. No fallback, history expansion, additional probe or threshold search is allowed. Every missing cell remains reported. Each fitting condition's model artifact is identical across its two calibration cells; only the higher99th-percentile threshold changes. Neighbour sets, residual scales, scaler and contextual checker stay frozen.

The common split intentionally differs from splitting a filtered sequence in the earlier admitted-data construction. Do not describe the new admitted/admitted cell as exact reproduction of that earlier candidate. The unfiltered/unfiltered cell must reproduce the completed ablation's candidate digest and threshold exactly. Training counts may differ across fitting conditions; the fitting contrast includes selection and sample-size effects. The within-model calibration contrast does not change fitting data or weights.

## Evaluation

1. Record common fitting/holdout boundaries, purged IDs, admitted subsets and threshold changes. Save continuous common-holdout scores and admission indicators.
2. Apply the existing historical and shadow checks unchanged to each diagnostic candidate. Report would-pass/first-failed criterion and all available event metrics. These are hypothetical gate assessments; this package deploys no policy.
3. Counterfactually apply each candidate after the same endpoint32404 and score full supports strictly after that endpoint and before39600. Label these forced-candidate outcomes. Report shifted alarm reduction, clean alarm increase and difference-in-changes, without declaring secure utility.
4. Assess the existing later FIT301 probe using matched no-probe data; separate actual suppression, background loss and new alarms. Retain baseline<10 cases as unassessable. These are synthetic sensitivity diagnostics, not physical attack recall.

The unfiltered recent holdout is not assumed trustworthy: in poison streams it can contain manipulated observations. A higher threshold can reduce background alarms while concealing anomalies. Neither calibration population is declared secure by construction.

No original attack data, reserved telemetry, new datasets, checker refitting, probation or rollback is used. Model-specific scores and hypothetical acceptance are measurements, not integrity guarantees. More favorable thresholds do not automatically mean improved security.

## How to run

Keep the previous swat_ablation_delivery folder unchanged. Save swat_calibration_selection_diagnostic_v1.zip in Downloads, then paste:

```bash
cd "$HOME/AdaptationGovernance" &&
python -m zipfile -e "$HOME/Downloads/swat_calibration_selection_diagnostic_v1.zip" "$HOME/AdaptationGovernance" &&
cd swat_calibration_diagnostic_delivery &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error -m unittest discover -s tests -v &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error run_calibration.py --check &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error run_calibration.py --freeze &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error run_calibration.py --run
```

Tests use generated fixtures and real ridge fitting. The complete integration test executes both a fixture version of the preceding100-trajectory ablation and this80-cell diagnostic. No actual SWaT effectiveness result is produced by tests. Existing NumPy/pandas/scikit-learn/pyarrow/threadpoolctl are reused; no package installation or upgrade is part of the procedure.

--check verifies the new dependencies and exact identity of current inputs/environment with the completed ablation. --freeze writes a separate diagnostic lock. --run verifies it and uses a single attempt marker. Changed inputs, a previous attempt or an existing diagnostic output block repetition. Preserve any error and the original attempt rather than deleting files to force a rerun.

## Outputs and interpretation

New results are saved exclusively to outputs/diagnostics/swat_calibration_selection_v1:

- calibration_summary.csv:80 cells with counts, thresholds, model hashes, forced alarm fractions, reference responses and hypothetical gate decisions.
- within_model_calibration_changes.csv:40 fixed-weight contrasts, including unassessable pairs.
- forced_utility.csv:48 shift/cell rows; this does not assess all six shift sensitivity controls and is not a secure-utility pass table.
- forced_poisoning_effects.csv:24 poison/cell comparisons with policy-specific forced probe-only baselines, not the original18-alarm baseline.
- Per-cell training records, hypothetical gate logs, candidate binaries and forced predictions; per-fitting-condition common-holdout scores.
- decision.json, status.json, input_lock.json and runtime.json.

If admitted calibration lowers the threshold and increases alarms with exactly fixed weights, that isolates a calibration-selection effect for the measured conditions. It does not prove calibration is the sole cause of earlier fitted-model degradation. If the contrast is small or absent, report that result rather than widen the diagnostic grid. All20 conditions are retained, and none is selected as the preferred configuration after scoring.

This diagnostic supports explanation, not a final policy choice. Any revised acceptance rule or claimed defense would require a new protocol, simultaneous sensitivity/utility assessment, policy-aware attackers and separately designated confirmation data. Overlapping windows and variants of one recording are not independent replications.
