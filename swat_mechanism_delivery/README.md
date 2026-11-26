# SWaT response-mechanism analysis v1 — Part A

This package explains existing development candidates. It does not train a detector, deploy a candidate, modify an admission/promotion rule, or evaluate a new defense. Actual SWaT results must be obtained by running on the original project. Synthetic fixture tests verify software behavior only.

## Run on the original Mac project

Keep swat_ablation_delivery and its completed outputs byte unchanged. The previous model binaries must still be present; an evidence ZIP that excluded binaries is insufficient. Use the same virtual environment as the completed ablation.

```bash
cd "$HOME/AdaptationGovernance" &&
python -m zipfile -e "$HOME/Downloads/swat_response_mechanism_v1.zip" "$HOME/AdaptationGovernance" &&
cd swat_mechanism_delivery &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error -m unittest discover -s tests -v &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error run_mechanism.py --check &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error run_mechanism.py --freeze &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error run_mechanism.py --run
```

Tests generate a temporary project and run the previous 100-cell ablation on synthetic observations; they never run or overwrite the actual ablation. The complete test can take a minute or more. The analysis uses two numerical threads. Model decomposition adds computation and logging; runtime is not streaming latency.

The --check step verifies source identity, the original completed ablation identity/environment, and required input presence without model fitting or telemetry scoring. --freeze records exact inputs, current package files, and environment. --run is exclusive: an existing output/attempt prevents repetition. A failed attempt retains its traceback; do not delete its markers to retry. Stop and share the error. Earlier experiment files are read-only to this package.

## Fixed explanatory question

Do changes in thresholds, the manipulated channel's predictor, or its dependent predictors account for the lost later probe response? Do numerical controls remain detectable because of responses in other channels? These are hypotheses, not conclusions preassigned by the script.

## Models and comparison scope

- Frozen initial ridge detector.
- Archived unfiltered clean recent refit.
- Archived unfiltered six-channel positive 25% shift refit.
- Archived unfiltered FIT301 positive 25% poisoned refit.

All candidates come from swat_admission_promotion_ablation_v1, not an interchangeably pooled earlier lifecycle run. Their stored artifact/threshold digests and archived trajectories must reproduce. No replacement refitting is allowed if a binary is missing.

Every model is evaluated on the same eight contexts: clean and shifted shadow, clean and shifted utility, matched later probe/no-probe, twelve normal reference vectors, and twenty-four numerical reference vectors. Shadow and later probe contain 354 windows each; utility contains 713. The saved reference feature vectors are reused exactly; they are not newly designed controls. Reference row IDs are positional indices, not timestamps.

Only the existing development source partition is loaded; its first twelve hours are used. No reserved or original-attack files are read. The analysis is retrospective, on previously inspected conditions, with no independent confirmation claim.

## Nine offline interventions per model

1. Original model/threshold.
2. Original model with initial threshold.
3. Original model with clean-refit threshold.
4–5. Restore target or all affected predictor pipelines from initial model, keeping the evaluated threshold.
6. Restore all affected initial pipelines and use initial threshold.
7–8. Restore target or all affected predictor pipelines from clean refit, keeping the evaluated threshold.
9. Restore all affected clean-refit pipelines and use clean-refit threshold.

Affected means FIT301 itself plus every predictor whose fixed lag-one/lag-five input set includes FIT301. The archived neighbor sets and residual scales must be identical across models. Restoration replaces a whole fitted predictor pipeline (including its input standardization), in a deep copy. It is an offline software intervention, not physical causal identification or an operational recovery rule. Other predictors can change through ordinary refitting, so restoring this set is not assumed to explain all losses.

## Outputs

Saved exclusively under outputs/diagnostics/swat_response_mechanism_v1.

- reproduction.csv: four archived trajectory checks and configuration identities.
- response_summary.csv: 288 model/intervention/context rows; alarm counts, scores, thresholds, restored channels.
- channel_contributors.csv: original-model contributions for every context/channel; ties included, so fractions can sum above one.
- paired_attribution.csv: 72 model/intervention/baseline rows. Initial and clean-refit baseline cohorts are kept separate. Reports actual suppression, background losses, newly added alarms, restored original suppressions, and newly caused suppressions.
- coefficient_changes.csv: effective coefficients/intercepts in fixed scaled-telemetry coordinates, undoing each pipeline's internal StandardScaler. Changes are descriptive, not a new theorem.
- Per-model/context channel parquet: observed and predicted scaled values, signed and absolute residuals, normalized residuals, maximum ties.
- Per-model/intervention response and paired-probe parquet, input lock, decision/status/runtime.

Original suppressed alarms restored counts the probe response only; it can coexist with new background alarms. Interpret it together with the complete paired-loss decomposition and clean-utility alarm fractions. Largest-channel identities use first-index tie-breaking; the channel parquet and contributor table retain all exact ties. No independent-window confidence intervals or binary mechanism verdict is generated.

A clean-refit forced baseline may have many more detectable probe windows than the actual promotion-policy baseline. Never substitute its denominator for the prior 18-window policy cohort. Forced hybrid configurations were never promoted and do not establish a defense.

## Archive to share after success

```bash
"$HOME/AdaptationGovernance/.venv/bin/python" - <<'PY'
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
folder = Path.home() / 'AdaptationGovernance/outputs/diagnostics/swat_response_mechanism_v1'
with ZipFile(folder.with_suffix('.zip'), 'x', ZIP_DEFLATED) as z:
    for p in sorted(folder.rglob('*')):
        if p.is_file():
            z.write(p, p.relative_to(folder.parent))
print(folder.with_suffix('.zip'))
PY
```

This output contains no model binaries or original telemetry workbook. Channel response tables contain derived telemetry values; share only where dataset terms permit. The output archive is an evidence bundle, not a full project backup.
