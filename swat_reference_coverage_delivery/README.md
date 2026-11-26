# SWaT reference-coverage experiment v1

Read PROTOCOL.md before running. This is a fixed exploratory test of historical reference coverage. It is not a deployment or a claim that aligned controls will succeed.

## Requirements

Use the existing AdaptationGovernance Mac project and the same virtual environment as the completed ablation. Keep swat_ablation_delivery, swat_mechanism_delivery, governance_delivery, their saved model binaries, and earlier outputs unchanged. This package imports the exact pinned implementations rather than overwriting them. The processed protected_reference.parquet is required in addition to the previous development inputs. Original-attack and reserved-test files are not required or read.

## Run

```bash
cd "$HOME/AdaptationGovernance" &&
python -m zipfile -e "$HOME/Downloads/swat_reference_coverage_v1.zip" "$HOME/AdaptationGovernance" &&
cd swat_reference_coverage_delivery &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error -m unittest discover -s tests -v &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error run_coverage.py --check &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error run_coverage.py --freeze &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error run_coverage.py --run
```

--check verifies required files and prior identities without scoring controls or fitting models. --freeze prints and locks the historical-only target/comparison selection, protocol files, input identities and environment. --run executes once. Existing output or attempt records block repetitions. Failed attempts retain their traceback. Do not delete markers, weaken a check, edit the lock, or change perturbations to get a pass; share the error instead.

Tests use a temporary generated project, execute the prior ablation on synthetic observations, and exercise this runner. They do not overwrite or rerun the real prior experiment. A fixture success is not an empirical SWaT result. Production uses two numerical threads; runtime is not a streaming latency measurement.

## Conditions

Two targets, three candidate conditions (clean, six-channel useful-shift construction, poisoning), and three reference arms produce eighteen planned cells. A missing structurally disjoint comparison arm is retained as unavailable. The actual number of engine assessments can therefore be smaller.

Three candidates are reused from the prior ablation. Exactly one new unfiltered candidate is attempted for the additional poisoning target, then reused across its reference arms. Repeated use of the clean and six-channel shift candidates across targets is not independent fitting or replication. Conditional activation occurs in recorded-data replay only, after endpoint32404; no actual plant or persistent production detector is changed. The experiment stops promotion evaluation before probation.

Historical aligned and comparison controls use ±0.5 training range on one channel for the last60 rows of each65-row historical reference support. No search ensures that the affected predictors dominate; actual dominance and alarm dependence are outcomes. The earlier rank/magnitude admission experiments are unchanged.

## Outputs

outputs/diagnostics/swat_reference_coverage_v1 contains:

- summary.csv: all planned cells, candidate availability/digest, comparison availability, parent additional-control count, assessability, real engine decision and reason, policy utility/probe/background counts.
- coverage.csv: each predictor and the whole affected set; threshold activation, maximum contribution with ties, alarm dependence after removal.
- original_gate_reproduction.csv: exact accepted/rejected outcomes and first-failure reasons for the three known FIT301 broad-control cases.
- poisoning_effects.csv: same-arm policy contrasts, forced-candidate and static comparisons, separate actual suppression/background losses/new alarms. Forced-candidate results are not deployed-policy results.
- utility.csv: four matched-clean utility criteria, one target-probe retention result, and a joint outcome labelled for this single probe only. Check control/comparison availability separately before interpreting it.
- Per-target historical control vectors; per-candidate training record/model artifact; per-arm control response tables, events and conditional policy predictions; separate forced and static pairs.
- Frozen input identity, decision, status, runtime.

The new reference set can pass the existing engine despite fewer than ten parent additional-control alarms. Such cases remain explicitly unassessable for coverage; the reporting criterion does not secretly change the old engine. Absence of suppression under an unassessable control set does not establish protection.

Read result tables together: rejecting a harmful candidate matters only alongside useful candidate retention, background burden and assessability. Numerical-reference preservation is finite response evidence, not integrity proof. Control and probe constructions share an additive family; this is not held-out attack-family robustness.

## Share results

After completion, create an evidence ZIP excluding candidate model binaries:

```bash
"$HOME/AdaptationGovernance/.venv/bin/python" - <<'PY'
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
folder = Path.home() / 'AdaptationGovernance/outputs/diagnostics/swat_reference_coverage_v1'
archive = folder.with_suffix('.zip')
with ZipFile(archive, 'x', ZIP_DEFLATED) as z:
    for p in sorted(folder.rglob('*')):
        if p.is_file() and p.suffix != '.bin':
            z.write(p, p.relative_to(folder.parent))
print(archive)
PY
```

This is an evidence bundle, not a full project backup. Keep original outputs and model artifacts locally.
