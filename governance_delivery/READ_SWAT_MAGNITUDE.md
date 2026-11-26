# Single fixed SWaT magnitude revision

This is the one agreed scoring revision after the rank-saturation audit. It is exploratory development after a known poisoning counterexample. It does not establish an independent security result. Close this scoring-development branch after the complete run regardless of outcome; do not add configurations to obtain a favorable result. BATADAL inventory is next, while reserved-test evaluation remains pending a frozen final protocol.

For each qualified saved predictor, use absolute residual divided by:

    scale = max(first-calibration-half residual q95,
                0.001 * first-calibration-half target range,
                1e-12)

Residual q95 uses the exact first-half reference samples already saved by v1; the runner verifies those samples against the saved predictor and current calibration data. The floor is one fixed numerical convention, not an estimated physical sensor-noise bound. All scales and floor flags are saved in normalization.csv. No channel is removed. Predictors, neighbour sets, and qualifications are loaded from v1 checker.bin and never refitted.

The component score is log1p of the maximum normalized absolute residual across its predictors and 60 seconds. Unlike empirical ranks, it has no fixed rank ceiling. Maximum aggregation can still be dominated by a single predictor. The log is a monotone numerical transform; it supplies no new evidence.

Second-calibration-half 95th/99.5th higher quantiles supply admission/rejection thresholds. State support, missingness, combination rules, admitted-only candidate trainer, and lifecycle settings are unchanged. No development labels, intervention flags, or probe outcomes are supplied to the policy. Checker qualification was fitted on context_fit in v1; the revision reuses those frozen artifacts. Calibration changes neither detector weights nor its initial threshold. Candidate detector refitting remains part of the unchanged adaptation experiment.

Twenty streams, four policies: 80 runs, 24 paired poisoning comparisons, 48 legitimate-shift utility rows, 288 offline paired shift-probe comparisons. All conditions are reported. Static, fixed_unconditional, and split_control predictions must reproduce saved v1 outputs exactly across all twenty streams. The contextual policy alone receives magnitude-based admission evidence.

Evaluate both costs and benefits: same-policy poison-plus-probe vs probe-only loss, actual probe alarm suppression vs elevated matched no-probe alarms, clean admission, failed training, promotions, and legitimate-shift utility plus sensitivity. Rejecting every update is not sufficient for a successful defense claim. Shift 'benign' status is by experimental construction; physical feasibility is unverified. Evidence is dependent and overlapping windows are not independent samples.

The runner writes a new outputs/integration/swat_context_magnitude_v2 directory. It also saves rank_vs_magnitude.csv, unchanged_control_reproduction.csv, full model/training/lifecycle records, and branch_status.md. All v1 results remain untouched. Existing saved numerical reference controls are reused. No benign_test or original attack telemetry is loaded for evaluation. A file hash may be checked for prior experiment inputs according to the unchanged provenance gate.

Install using install.py, then from governance_delivery:

    python -W error -m unittest discover -s swat_magnitude_tests -v
    python -W error run_swat_magnitude_admission.py

Requires all previous SWaT context and lifecycle packages. Installation refuses conflicting files or changed dependency hashes. Do not overwrite old scripts to bypass these checks. Output existence also blocks accidental reruns.
