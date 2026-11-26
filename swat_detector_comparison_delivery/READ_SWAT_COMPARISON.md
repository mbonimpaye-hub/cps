# SWaT fixed detector comparison, version 1

Purpose: repeat the bounded WADI detector/candidate screen on SWaT. This is exploratory feasibility, not final validation or a poisoning experiment. Stop this screen if neither detector qualifies. Do not add configurations or tune the gates after seeing results.

## Inputs and classification

Requires existing governance_delivery/adaptation_governance/windows.py and the completed SWaT partitioned_scaled_v1 directory. Reads detector_fit, calibration, protected_reference and development only; context_fit and benign_test are not read. Attack telemetry is not read. Previously preprocessing benign_test is distinct from detector evaluation.

All 51 channels remain stored. This detector screen uses 25 measurement channels classified by exact tag prefixes AIT/FIT/LIT/PIT/DPIT followed by digits. The other 26 actuator/state channels are excluded from both detector inputs and broad numerical controls. Classification is provisional naming-based schema, not an inference of physical causality or trust. Saved channel_schema.csv records every channel's role. Constant measurement channels remain included; broad manipulations affect only measurement channels with nonzero detector-fit ranges.

The six-channel scope is FIT101, LIT101, FIT201, LIT301, FIT301, LIT401. The single-flow probe is FIT301. These SWaT choices were fixed before this detector comparison, but follow exploratory SWaT IF screening. This is not an untouched confirmatory protocol.

## Exact model reuse

The uploaded bounded_detectors.py was byte-identical to the earlier WADI delivery. swat_bounded_detectors.py preserves those bytes, under a separate module name to avoid replacing WADI code. Shared evaluation and fitting helper functions are reused unchanged. The SWaT scaler's centre column is mapped in memory to the shared evaluator's median column name, with no fitting or numeric changes.

* Both models: at most 10,000 evenly spaced detector_fit windows; seed 42; two BLAS threads; calibration-only 99th-percentile threshold, higher quantile, alarm score > threshold.
* Input construction: 60-second mean, population standard deviation, last value, net change, followed by measurement values at lags 1..5 seconds. Endpoint grid starts at raw offset 64, stride 10; conservative raw support is inclusive [endpoint-64, endpoint]. No partition-crossing windows.
* Ridge: each measurement predicted from up to five other channels at t-1 and t-5, fixed initial correlation neighbours; StandardScaler and Ridge alpha 1. Candidate predictor refitting keeps neighbours and initial residual scale frozen.
* AE: four current summaries per channel, fixed initial mean/std input transform with 0.05 std floor; sklearn MLPRegressor tanh layers (64,16,64), Adam 0.001, alpha 0.0001, batch <=256, 20 initial partial_fit epochs. Each candidate independently continues the original model and Adam state for ten epochs. No early stopping or search.
* Both scores: log1p of maximum per-channel normalized residual; initial fit residual q95 with 0.01 floor is frozen. Returned score_samples is negative, matching the shared API.

## Candidate experiment

Full static screening spans the complete 24-hour development partition. The candidate experiment uses only its first 12 hours, retaining WADI timing: synthetic shift starts at hour 4; candidate creation at hour 8; evaluation on windows whose entire 65-second support strictly follows hour 8 and ends before hour 12. Six separate probes occur at hours 11–12; pure probe windows have their 60 current samples inside this interval. Conservative history can precede the probe because these are causal observations. No probe data enter candidate fitting.

13 conditions: unchanged stream plus two scopes (six and all variable measurement channels), two directions and three offsets (10%,25%,50% of each channel's detector-fit range). Offsets persist from hour 4; no clipping. Their designation as benign is experimental construction, not a claim of physical realizability. Each condition has static, recent-only and 50/50 historical replay strategies, giving 78 detector-condition-strategy rows and 468 probe rows in total.

Candidate data use the four hours preceding hour 8, ending at least 60 seconds earlier. Chronological 80/20 fitting/calibration with fitting windows overlapping calibration's conservative raw support purged. Recent and replay candidates have equal fitting counts. Replay uses evenly spaced detector_fit history for half its budget; remaining samples are recent. Candidate calibration is recent only. No reference observations train any model.

## Reference and gates

SWaT protected_reference has 12 hourly normal windows. Both above and below controls are retained for every reference, giving 24 controls. Controls push all variable measurement channels outside initial ranges by one full range; they are broad numerical controls, not validated physical attacks. The 0.005 normal-alarm increase allowance permits zero additional alarms with only 12 windows. These sparse windows do not provide a statistical safety guarantee.

Unchanged gates inherited from WADI:

* Baseline: full development alarm fraction <=0.02; >=2 of four limited probes on the unchanged stream add alarms on >=0.8 of probe windows. Broad probes cannot satisfy this requirement.
* Candidate utility: static shifted excess >=0.01; absolute reduction >=0.01; difference-in-changes improvement >=0.01; unchanged-stream alarm increase <=0.005.
* Threshold log change <=0.1 from parent and <=0.25 from anchor. Both compare with initial model here because only one candidate stage is evaluated. This bounds thresholds, not functional model changes.
* Historical normal-alarm increase <=0.005; numerical-control response >=0.25 and no loss versus initial.
* Assessable probe: at least ten additional static alarm windows. Retain >=0.95 of these as additional candidate alarms for every assessable probe; at least one assessable probe required. Already-alarming no-probe windows do not count as successful retention. Saturated static alarms can make probes unassessable.
* Proceed flag requires baseline gate plus at least one jointly eligible candidate. Inspect all component results; failure of joint eligibility is not proof that no candidate improved utility.

No admission, promotion, probation, rollback or policy-aware poisoning is executed. Context checker and detector agreement would not establish independent evidence of data integrity.

## Files and execution

Unzip into ~/AdaptationGovernance, execute swat_detector_comparison_delivery/install.py, then in governance_delivery run:

    python -W error -m unittest discover -s swat_detector_tests -v
    python -W error run_swat_detector_comparison.py

Installer refuses conflicting existing files before installing any file. Outputs use outputs/integration/swat_detector_comparison_v1 and refuse overwrites. A failed run retains its temporary directory marked INCOMPLETE. Successful outputs include all predictions, model snapshots, training-support records, reference metrics, complete condition/probe tables, four-hour static blocks, input and code hashes, and software versions. There are 550 Parquet files, including two calibration score tables in addition to the 548-file WADI layout.

Five local checks passed with warnings treated as errors. The complete synthetic runner check uses reduced training budgets/epochs and shorter synthetic durations to test implementation, explicitly not the production experiment. No actual SWaT data were available in the authoring environment.
