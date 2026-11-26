# SWaT candidate-response diagnostic v1

This is executable diagnostic code for the existing AdaptationGovernance project. Extract the ZIP into the project root. It runs in its own folder; there is no installer and no modification of governance_delivery. Use the same Python virtual environment used to create the original model files. Only load your own trusted local pickle artifacts.

## Run on macOS

Download swat_response_diagnostic_v1.zip into Downloads, then paste:

```bash
cd "$HOME/AdaptationGovernance" &&
python -m zipfile -e "$HOME/Downloads/swat_response_diagnostic_v1.zip" "$HOME/AdaptationGovernance" &&
cd swat_response_diagnostic_delivery &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error -m unittest discover -s tests -v &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error run_diagnostic.py --check &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error run_diagnostic.py
```

If a step fails, the chain stops. Send the error; do not bypass reproduction or dependency warnings. The unit tests use generated fixtures, not real SWaT telemetry. Passing them is software evidence only. The --check mode checks presence and archived detector-code hashes, not full score equivalence; the run performs the latter before response analysis.

For a different project location pass --root /absolute/project/path to both diagnostic commands. The package contains no raw telemetry or initial production model. Dependencies: NumPy, pandas, scikit-learn, pyarrow and threadpoolctl from the existing project environment. Exact package versions are recorded by the run rather than upgraded automatically.

## What it does

1. Loads the original frozen ridge model from outputs/integration/swat_detector_comparison_v1/lagged_cross_ridge.
2. Reconstructs five development candidates using the original past-only fit/holdout split: unmodified data; six-channel +25% persistent shift; and FIT301 +10%, +25%, +50% poisoning during hours4-8. No initial detector fitting, model deployment or governance decisions occur.
3. Checks training membership, thresholds and predictions against saved development artifacts. It checks that initial neighbours/residual scales and source files remain unchanged. Refitting may differ across software environments: fail rather than silently accept a changed archived result.
4. Builds24 single-channel controls per anchor: six channels, two signs, two amplitudes(10%,25% training range). There are12 anchors in each of historical reference, clean development shadow and shifted development shadow contexts. Each control changes only the last60 samples of a complete65-s raw support, then regenerates features.
5. Scores all six snapshots on exactly the same control inputs, saving binary decisions, margins, contrasts, residual contributors and effective regression coefficients. Control scoring is offline: no test label feeds a policy, and no claim of novelty or defense effectiveness follows.

The initial snapshot is compared on clean and shifted contexts as well as the candidates. We do not evaluate each candidate solely on a favorable context. Controls and contexts are already exposed development constructions, not held-out attack families.

## Outputs

Each run creates a new outputs/diagnostics/swat_response_diagnostic_v1_TIMESTAMP folder. Earlier datasets, model files and experimental results are read-only inputs. A failed run retains status.json with its error; it is not silently replaced by a successful retry.

- reproduction.csv: five candidate reconstruction checks.
- response_pairs.csv:5,184 candidate/parent anchor-control comparisons(6 snapshots x3 contexts x12 anchors x24 controls). These are NOT independent trials.
- response_summary.csv:432 per-snapshot/context/channel/sign/amplitude summaries.
- control_coverage.csv: coverage and the Stage A draft's simple finite-probe retention gate, shown as a comparator only. Unassessable controls never count as passed evidence. With12 anchors the 95% retention cutoff can effectively require no losses.
- coefficient_changes.csv: effective weights/intercepts in scaled sensor coordinates, after undoing each predictor's internal StandardScaler. These remain numerical relationships, not physical causal coefficients.
- *_training.json and *_model.bin: reconstructed development candidates stored only in the new output directory.
- input_lock.json, provenance.json, status.json: input/implementation hashes, environment and completion status.

An alarm means score>threshold. Margin=score-threshold. Contrast=control_score-base_score. A positive contrast alone does not establish detection: the control margin must also be positive. Loss of parent additional alarms is decomposed into actual control-alarm suppression and elevated candidate background alarms. Response traces identify scoring contributors but do not establish physical attack causation.

## How we will use the results

Send the REPRODUCTION CHECKS and CONTROL COVERAGE tables first. For full analysis, ZIP only the new diagnostic output folder and share it. We will check whether the same evidence flags known harmful candidates while retaining the known useful candidate, and whether margins add information beyond the ordinary finite-probe gate. This is development mechanism analysis, not a search for favorable thresholds. The runner selects no new thresholds and changes no defense settings.

If the controls cannot distinguish useful and harmful candidates, that is the diagnostic result. Do not increase amplitudes or add conditions until it looks successful. A revised method must state what evidence/assumptions distinguish accommodation from manipulation, then receive a separate fixed evaluation.

The runner reads only development.parquet and protected_reference.parquet source telemetry plus their metadata/scaler and saved development artifacts. It never opens benign_test, original attack workbooks or reserved replay sources. Development may be reconstructed; completed final evaluations are not rerun. No quarantine release, new regime modelling, rollback or repeated-update defense is implemented here.
