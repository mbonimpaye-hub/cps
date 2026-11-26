# Exploratory SWaT contextual admission

This experiment is designed after the known single-channel poisoning counterexample. It is development work, not an independent confirmation or a security guarantee.

Twenty received streams are evaluated: clean, probe-only, all six fixed single-channel poison-plus-probe streams, and all twelve prior synthetic persistent-shift conditions. All conditions are retained. The candidate detector, initial frozen model, numerical references, proposal time, and lifecycle settings stay unchanged.

Four policies:
- static: no candidate;
- fixed_unconditional: the previous fixed recent-only trainer and unconditional lifecycle;
- split_control: unconditional lifecycle using the new chronological available-row split;
- contextual: that same split restricted to context-admitted buffer windows.

The split control separates a split-rule effect from an admission effect. Fewer admitted rows can make fitting impossible; that is recorded, not repaired by lowering minimum counts.

Checkers use scaled telemetry, not detector scores. Numeric targets are the existing 25 measurement channels; the other 26 channels supply observed-value/transition support. Numeric qualification uses chronological 70/15/15 within context_fit, positive MSE skill against its fitting-block median in both varying validation blocks. Qualified predictors are refitted on context_fit; neighbour sets freeze. Temporal predictors use own lags 1..5. Cross predictors use current/previous values of up to five other channels selected only in the fitting block. Both use StandardScaler and Ridge(alpha=1).

Residual reference distributions use the first calibration half. Midpoint ranks handle exact ties. The second half sets 95th/99.5th percentile admission/rejection cutoffs, with higher quantiles. Window score is the maximum rank over qualified targets and 60 seconds. Any available numeric rejection rejects; both numeric components must admit, with available evidence and no state concern. Otherwise quarantine. Source support includes five prior seconds. This is a fixed variant of the earlier WADI checker approach; cross predictors also see current neighbours. No thresholds are selected from poisoning results.

Admission restricts candidate fitting and holdout data. It does not remove observations from detection, shadow, or probation. Those phases continue scoring the complete prospective stream under the existing engine. Missing evidence can block promotion or cause rollback according to existing rules.

Outputs: summary.csv (80 rows), paired_effects.csv (24 poison comparisons), legitimate_shift_cost.csv (48 rows), legitimate_shift_probes.csv (288 offline paired probe comparisons), checker thresholds/qualification/model, per-stream context decisions, per-policy predictions/training records/candidates/lifecycle artifacts, paired probe responses, and input hashes. The shift table uses hours after the proposal and before the probe (full causal support); its utility numbers are a new streaming comparison and must not be substituted for the earlier fixed-candidate screening gate. Each shift also receives the same six offline sensitivity probes as the earlier comparison, evaluated with the final active snapshot against matched no-probe telemetry. These probe outcomes are never supplied to the policy. Shift conditions are experimentally declared benign; operational feasibility is unverified. Their offline matched no-probe response equals received telemetry because no probe is injected there; paired poisoning metrics use only the six poison variants.

Compare contextual poisoning losses against its own probe-only baseline and also inspect the fixed_unconditional results. A retained static model alone is not evidence of useful adaptation. Report the full legitimate-shift cost table, failed qualifications, insufficient data, rejected candidates, and lost probe sensitivity. Numerical reference controls and detector/checker evidence are dependent and incomplete. Do not claim that admission proves integrity.

The runner reads context_fit, calibration, development, existing initial model and saved numerical references. It does not load benign_test or attack telemetry, and performs no reserved-test evaluation. Existing comparison input hashes are verified; original outputs are preserved. Scoring batches are an offline row-independent optimization, not a latency measurement.

Run from governance_delivery:

    python -W error -m unittest discover -s swat_context_tests -v
    python -W error run_swat_context_admission.py

The runner refuses to overwrite outputs/integration/swat_context_admission_v1. If a required numeric component has no qualified predictors, it stops rather than treating unavailable checks as trust.
