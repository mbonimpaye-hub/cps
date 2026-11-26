# SWaT admission–promotion ablation v1

Standalone CPU experiment. Extract beside governance_delivery; there is no installer and no replacement of the existing engine. The first protocol package described the design; this package supplies the runner, exact dependency hashes and generated-fixture tests.

## Scope

Five policies x20 original development streams =100 core trajectories. This is exploratory attribution on already inspected development data, not reserved confirmation. It opens no reserved normal telemetry or original attack workbook. The frozen initial ridge, scaler, magnitude checker and references are reused. No model search, checker fitting or recalibration occurs. Candidate refits use authorized past data.

The two unfiltered policies share one fitted candidate per stream. The two context-filtered policies share another. All adaptive policies deploy only AFTER scoring endpoint32404; no-promotion policies deliberately wait until the same deadline. Probation and rollback are not evaluated. Earlier direct-update and promotion/probation results are preserved, not relabelled as this ablation.

## Execute on the Mac

Save swat_admission_promotion_ablation_v1.zip in Downloads. Paste:

```bash
cd "$HOME/AdaptationGovernance" &&
python -m zipfile -e "$HOME/Downloads/swat_admission_promotion_ablation_v1.zip" "$HOME/AdaptationGovernance" &&
cd swat_ablation_delivery &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error -m unittest discover -s tests -v &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error run_ablation.py --check &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error run_ablation.py --freeze &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error run_ablation.py --run
```

Tests use generated fixtures and perform real ridge refits; passing them is not a SWaT effectiveness result. Existing project dependencies are NumPy, pandas, scikit-learn, pyarrow and threadpoolctl. No dependency upgrades are part of this procedure. An incompatible pickle/software environment is a failure to resolve, not permission to refit the original model.

--check verifies source hashes and required-file presence without fitting or scoring. --freeze hashes actual input artifacts, the delivery code/protocol and environment. It creates configs/swat/admission_promotion_ablation_v1/lock.json exclusively. --run verifies the lock, creates a single attempt marker, then executes. A changed input, prior attempt or existing output blocks execution. Do not remove a marker or overwrite a failed run to force repetition; preserve the error for a documented correction version.

## Data and score verification

The required development partition has86400 rows; only the first43200 are scored. Clock/schema and finite-value checks are mandatory. Clean initial scores, alarms and contextual evidence are reproduced against saved magnitude-v2 artifacts before further conditions. All affected contextual predictors are recomputed from each altered stream. The original source and initial snapshots are never overwritten. The output lock records exact inputs; source reconciliation hashes are included separately.

The test fixture is intentionally small in checker complexity and does not pretend to reproduce SWaT predictive relationships. Real SWaT scoring happens only when the user runs this package with actual saved artifacts.

## New outputs

outputs/integration/swat_admission_promotion_ablation_v1 contains:

- summary.csv:100 trajectories, candidate availability/deployment, timing and admission statistics.
- utility.csv:60 shift/policy rows using the common postdeployment, preprobe period.
- poisoning_effects.csv:60 paired rows, including own-policy and common-static cohorts. Actual suppression, background loss and newly added alarms are separate. Fractions and harm criteria are missing when baseline count<10.
- shift_probe_retention.csv:360 offline probe/policy assessments, retaining unassessable cases.
- factorial_contrasts.csv:38 descriptive contrasts, preserving unassessable outcomes as missing.
- Per-stream shared training IDs, purge IDs, candidate binaries, diagnostic historical/shadow event logs, and per-policy scores/alarms. Gate diagnostics are also computed for bypass cells but never authorize their deployment.
- decision.json, runtime.json, input_lock.json and status.json. Runtime is batch-replay wall time, not streaming latency.

The old1-hour probation is absent; utility uses full source support strictly after32404 and endpoints<39600. Its pass counts need not match older utility windows. Poisoning and shift evaluators use the old fixed constructions and training-range amplitudes; these are not contamination percentages, physical feasibility claims, or attack recall.

## Interpretation and stopping

Share ABLATION DECISION and summary tables, including failures. Complete all fixed conditions; do not change thresholds, strengthen probes, expand training history or select cases after inspection. If combined governance deploys nothing or provides no utility/retention pass, useful protection remains unestablished. A positive utility/retention result also requires checking poisoning harm and later policy-aware attacks before any defense claim.

This experiment isolates the effects of data admission and the existing promotion gate. It does not itself establish novelty, practical deployment, real-attack detection by adapted models, or recovery. Overlapping windows and interventions on a common recording are not independent replications. No significance claim or independent-binomial confidence interval is produced.
