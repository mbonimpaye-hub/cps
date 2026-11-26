# SWaT disjoint-witness qualification v1

Executable CPU feasibility test, separate from the existing detector/governance implementations. There is no installer. This does not run poisoning, candidate retraining, promotion or rollback. It tests whether the proposed corroboration rule has enough historical predictive redundancy to justify further work. No successful defense or novelty claim follows.

## Run

Save swat_witness_qualification_v1.zip in Downloads, then paste:

```bash
cd "$HOME/AdaptationGovernance" &&
python -m zipfile -e "$HOME/Downloads/swat_witness_qualification_v1.zip" "$HOME/AdaptationGovernance" &&
cd swat_witness_qualification_delivery &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error -m unittest discover -s tests -v &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error run_qualification.py
```

Unit tests use generated fixtures; their success is not a SWaT result. Use the existing project environment with NumPy, pandas, scikit-learn, pyarrow and threadpoolctl. The runner limits numerical thread pools to two and records package versions. It does not upgrade dependencies. A different project path can be supplied with --root /absolute/path.

## Fixed construction

- 25 numeric targets from the existing comparison's stored schema; all51 source process channels retained.
- For each target, rank other varying channels by absolute correlation in the first70% of context_fit. Three groups take ranks1-5,6-10,11-15, ties by stored schema order. Groups are disjoint and exclude the target at every lag.
- Each group predicts the target from current and previous neighbour readings using StandardScaler+Ridge(alpha=1).
- Each witness must have positive MSE skill over a first-block target-median baseline in BOTH later15% qualification blocks. Lag history resets at each block boundary. No replacement groups, parameter search or target removal.
- Only targets with all three successful witnesses have those models refitted on the full context_fit partition.
- First12h calibration supplies per-witness higher99.5th-percentile60-s maximum-residual envelopes, with the specified numerical floor. Second12h reports frozen-envelope support. Each half resets history; endpoints begin at64 with10-s stride.
- All25 targets must qualify before development is opened. If they do, evaluate unmodified development eligibility using two-of-three numeric support plus historical observed state/transition support. The fixed recent candidate interval is full raw support beginning at/after14400 and endpoint<=28740; capacity1440; at least200 eligible windows required. No detector candidate is fitted even if this passes.

Source telemetry read: context_fit and calibration, plus development ONLY on the all-target qualification success branch. Metadata/scaler and existing comparison provenance are read for schema/provenance. Historical input hashes from that provenance are checked where recorded. No raw workbooks, original attacks, benign_test or reserved replay source is opened. Protected_reference is not needed by this test.

## Outputs and interpretation

A new outputs/diagnostics/swat_witness_qualification_v1_TIMESTAMP folder contains:

- witness_qualification.csv: all75 attempted witness qualifications with exact channel sets, skill values and failure reasons.
- target_qualification.csv: all25 targets and count of successful witnesses.
- calibration_witness_coverage.csv and calibration_target_coverage.csv: envelopes and frozen second-half coverage for fully qualified targets only. Empty tables are valid when none qualify.
- qualified_witnesses.bin: new witness artifacts only; original detector files are never changed.
- clean_development_availability.csv: produced only if all25 targets qualify.
- plan.json, input_lock.json, summary.json, status.json: protocol, provenance and decision. Failures preserve an error record rather than rewriting earlier runs.

If some targets fail, the all-target admission policy has no complete evidence. all_target_calibration2_support_fraction=0 then reflects unavailable full-policy evidence, not that every individually qualified predictor necessarily fails. Consult all_target_calibration2_evidence_available and the target-level tables together.

Send TARGET QUALIFICATION and QUALIFICATION DECISION output, including failures. A normal completion with branch_closed=true is an experimental result, not a software error. Stop this fixed branch: do not widen thresholds, replace failed groups or choose another period until it passes. all_three_qualified_targets=25 and enough clean eligibility establish feasibility only; they do not demonstrate useful secure adaptation.

## Limits

Input disjointness is structural redundancy, not statistical independence. The assumption is at most one compromised numeric channel over a decision window and bounded errors of healthy witnesses on supported operating conditions. Historical MSE skill and empirical residual quantiles do not prove future error bounds. Corroboration cannot identify malicious intent or authorize arbitrary legitimate changes outside learned relationships. State values are received telemetry, not authenticated actuator truth. Majority voting and sparse-attack estimation principles are established prior work; this package does not claim them as novel.

This is one fixed feasibility test, not the full Stage A grid, and no final-test outcome is used for selecting its parameters.
