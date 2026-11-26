# SWaT promotion and probation integration replay

This package tests how the existing governance engine handles the fixed recent-only ridge candidates from all 13 SWaT comparison conditions. It does not select only the previously eligible case, change detector hyperparameters, or tune governance tolerances. The candidate screen and these replay intervals were already examined; this is exploratory integration evidence, not independent confirmation.

## Scope

Four policies are replayed in each condition, producing 52 summary rows:

1. Static parent throughout.
2. Direct update: deploy the fixed recent-only candidate immediately after its scheduled creation.
3. Promotion/probation: apply historical reference and threshold guards, then one hour of prospective shadow evidence followed by one hour of probation.
4. Separate recovery control: same lifecycle, but mark evidence unavailable during probation if a candidate naturally promotes. There is no forced promotion. If it does not promote, the recovery control is unexercised.

Admission is unconditional and available except during the explicit evidence-loss control. No contextual checker is applied. This stage cannot validate admission governance, poisoning resistance, physical damage prevention, or recovery from actual malicious retraining. The recovery control tests response to loss of evaluation-evidence availability, not telemetry poisoning or harmful-model detection.

## Candidate reproduction and causality

The ridge initial model, source scaling, channels, candidate split and thresholds are inherited from the completed comparison. Each condition refits the candidate through a trainer callback that receives only past admitted observations. Recent fitting and chronological calibration use the same original split: raw support begins at or after hour 4; endpoints no later than nominal hour 8 minus 60 seconds. Overlapping fitting/calibration raw support is purged.

The endpoint grid is offset 64 seconds, stride ten seconds. Nominal hour 8 (second 28800) is not on this grid. The proposal runs after scoring the first endpoint at or after hour 8: second 28804. The actual engine buffer is formed at that watermark; the trainer selects only the predeclared original fitting/calibration rows, so its last eligible endpoint remains the prior fixed-grid cutoff (<=28740). Any extra engine buffer rows are not used to fit/calibrate this candidate. Consuming the entire passed buffer does not create a second proposal; one attempt is allowed per condition.

The parent remains active for the prediction at the proposal and promotion decision times. Updates affect the next observation. Shadow observations require conservative inclusive raw support [endpoint-64, endpoint] strictly after creation and endpoint at or before the one-hour deadline. Probation uses the same rule after promotion. Deadline samples are predicted before transitions. Samples overlapping phase boundaries cannot supply phase evidence.

Candidate threshold and saved candidate predictions are checked AFTER replay as an offline reproduction gate. Saved future evaluation scores never enter the trainer or policy. A mismatch invalidates the experiment rather than selecting a different candidate. Initial saved scores are also reproduced before integration.

The score cache batches row-independent scoring for efficiency. Only the current observation's score is exposed to the engine. Future aggregates, labels, probe flags, and future training data are never supplied. This optimization is not a wall-clock latency measurement.

## Fixed configuration

Existing engine unchanged: four-hour history, 60-second training guard, minimum 200 and maximum 1440 buffered windows, one-hour shadow, one-hour probation, minimum 100 fresh windows each, one-hour cooldown. Log threshold bounds 0.1 versus parent and 0.25 versus anchor. Historical normal-alarm increase <=0.005; numerical-control response >=0.25 and no loss versus parent. Shadow candidate-alarm increase <=0.005, disagreement <=0.10, and minimum reduction 0.001. Probation candidate-alarm increase <=0.01 and disagreement <=0.10. Sparse historical reference comprises 12 normal windows and 24 broad numerical controls; these do not certify physical safety or all attack sensitivity.

All streams cover the first 12 development hours. All 13 synthetic shift conditions are retained. Offsets begin at hour 4. These shifts are benign by experimental construction only; physical realizability is unverified. The remaining development hours and reserved tests are not detector-evaluated by this runner, though full static development scores were previously inspected.

## Probe evaluation

Six probes are evaluated OFFLINE at hours 11–12 using the final active snapshot for each policy. The one allowed proposal's shadow and probation have ended by then. Probe telemetry is never injected into lifecycle decisions. Thus this measures post-lifecycle sensitivity on held-out-from-training probe intervals, not the lifecycle response while attacked. Paired additional alarms exclude windows already alarming on the same unprobed stream. Unassessable probes remain reported.

The evidence-loss recovery control sets evidence_available=False only while the engine is in probation, causing quarantine and invalidating probation evidence. The existing engine decides rollback at its original deadline, restores the parent for subsequent predictions, clears the buffer and blocks raw overlap. Report this control separately from any future attack or poisoning experiment. No model or telemetry values are changed by that control.

## Saved outputs

outputs/integration/swat_promotion_probation_v1 contains summary.csv (52 rows), period_summary.csv, probe_results.csv (312 rows), transitions.jsonl, plan and provenance. Each condition/policy includes prediction Parquet, all six offline probe Parquets, fitted candidate and training-support record when fitted. Lifecycle policies also include engine events, versions and snapshots. The export is an audit bundle, not a resumable service checkpoint.

Input/code hashes and software versions are retained. Existing comparison inputs must match their recorded hashes. Installer checks dependencies against the uploaded reviewed implementation and refuses conflicting files. Existing experiments are not replaced. Failed runs retain an INCOMPLETE marker; do not report them as completed evidence.

## Run

Save swat_lifecycle_integration_v1.zip to Downloads, extract into ~/AdaptationGovernance, then:

    python ~/AdaptationGovernance/swat_lifecycle_delivery/install.py
    cd ~/AdaptationGovernance/governance_delivery
    python -W error -m unittest discover -s swat_lifecycle_tests -v
    python -W error run_swat_lifecycle.py

The test suite includes actual ridge candidate fitting and a complete 13-condition synthetic project, plus prediction/transition order, raw-support purge, immutable parent scoring, duplicate cache vectors, rejection without forced promotion, and rollback after evidence loss. Synthetic fixtures validate implementation, not SWaT effectiveness. Actual SWaT telemetry is available only on the user's Mac.
