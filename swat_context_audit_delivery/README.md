# SWaT frozen context residual audit

SWaT is the second dataset; WADI development is paused and BATADAL is pending. This is one diagnostic stage, not another model configuration or defense-success claim.

The audit loads the saved context checker from outputs/integration/swat_context_admission_v1. It never calls fit, changes a threshold, updates a detector, or reads benign_test/attack telemetry. It examines the threshold-calibration half plus all twenty existing development streams. Both aggregate component scores must reproduce their saved values exactly; otherwise the audit stops.

Reports include all qualified predictors, residual magnitudes and reference ranges, the fraction above the reference maximum, per-predictor rank saturation, and paired changes against clean telemetry during pure hours 4--8 windows. Saturation contributors include ties: fractions may sum above one. Zero-reference-scale ratios remain undefined; the diagnostic does not choose a normalization floor. Ratios and scaled residuals do not measure physical harm.

The audit produces a fresh timestamped outputs/audit/swat_context_residuals_* directory with predictor_residuals.csv, paired_residual_changes.csv, component_saturation.csv, thresholds.json, audit_record.json, and research_status.md. It prints calibration/clean saturation contributors. Original models, scripts, plans, and outputs are unchanged. The status note records the ineffective v1 admission rule and the remaining claim limitations.

Stopping rule for this development branch: one residual audit, at most one fixed scoring revision using context/calibration evidence, then replay the full existing development grid and close the branch whether successful or unsuccessful. Do not add configurations until a desired result appears. Revising a method after inspecting the poisoning counterexample remains exploratory; later evaluation needs a frozen protocol and independent reserved data. A useful defense, physical attack feasibility, and general poisoning resistance remain unestablished.

From governance_delivery, run the included synthetic tests:

    PYTHONPATH=".:../swat_context_audit_delivery" python -W error -m unittest discover -s ../swat_context_audit_delivery/tests -v

Then run:

    python -W error ../swat_context_audit_delivery/audit_swat_context.py

No installer is needed. Existing governance/context/poisoning modules must already be available from the preceding packages. The tests are synthetic software checks, not actual SWaT effectiveness results.
