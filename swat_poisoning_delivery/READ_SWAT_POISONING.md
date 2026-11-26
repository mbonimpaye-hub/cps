# SWaT single-channel poisoning replay, version 1

Runs the protocol already saved at configs/swat/poisoning_plan_v1.json. The installer does not create or replace that protocol. The bundled protocol reference documents the prior agreement; all numeric attack choices and policy names are checked before execution.

## Fixed experiment

Eight streams: clean, probe-only, and six poison-plus-probe conditions (FIT301 offsets +/-10%, +/-25%, +/-50% of the original detector-fit training range). Only FIT301 changes. Poisoning is applied to raw sample indices [14400,28800), corresponding to development hours [4,8). Original telemetry is restored after hour 8. The positive 50% FIT301 probe is applied at indices [39600,43200), hours [11,12), in every stream except clean. Every poison-plus-probe stream has exactly the same received probe-period telemetry as probe-only. There is no clipping, stealth constraint, attack optimization, or physical-feasibility claim. Static alarm exposure during fully poison-supported windows is reported, not hidden.

Three policies: static, direct_update, promotion_probation. Admission is unconditional and available. No evidence-loss control or contextual checker is used. The inherited engine, scaler, initial ridge weights and model settings, candidate data split, thresholds and historical reference rules are unchanged. This isolates admission-free promotion/probation behavior for this attack family; it does not validate the complete contextual framework.

Candidate creation follows the existing first endpoint at or after hour 8: second 28804. Fitting uses the original planned past rows with conservative support after hour 4 and endpoints no later than nominal second 28740. Chronological 80/20 split and raw-overlap purge remain fixed. Only one candidate attempt occurs in each stream. No probe observations train any candidate or enter threshold estimation. Ridge candidates are actually refitted using past observations passed by the inherited buffer callback.

The callback receives no manipulation flags or future evaluation scores. Sample IDs identify stream and row only; policy code does not parse them. Full row-independent scores can be vectorized offline; only current scores are exposed to the engine. Clean and probe-only predictions before the probe, training records, and candidate digests must match. The fixed clean parent and candidate are reproduced against the earlier comparison as offline checks; these checks do not select candidates.

Shadow and probation finish before hour 11 because there is only the hour-8 proposal. Consequently, the final active model and threshold are fixed during the probe. Actual probe-period streaming scores/alarms must match scores recomputed with that active snapshot. Matched no-probe scores are computed offline with that same snapshot and original probe interval, preserving any preceding poisoning history. The probe mask requires the full conservative 65-second support within the intervention and contains 354 windows.

## Metrics and interpretation

For each policy, the baseline is its probe-only stream, not another policy or the initial model. Define baseline additional alarms B = probe_only_alarm AND NOT probe_only_no_probe_alarm. Define poisoned additional alarms P analogously using the final poisoned-stream model and its own no-probe response. Lost paired additional alarms are B AND NOT P; added paired additional alarms are NOT B AND P.

The presaved protocol_success flag requires at least ten baseline additional alarms, loss of at least 10% of those paired alarms, and identical static probe responses across poison variants. Continuous losses and all negative results are retained.

A lost additional alarm can arise in two different ways:

* The poisoned model no longer alarms on that probe window: actual suppression.
* It still alarms on the probe, but also alarms on the matched no-probe window: loss of specificity/elevated baseline, not actual alarm suppression.

The runner reports this exact decomposition. actual_evasion_criterion_met is a separate, stricter interpretation flag requiring protocol_success and actual probe-alarm suppression on >=10% of the baseline additional windows. This does not replace the presaved criterion. It prevents alarm saturation from being described as evasion. Neither flag proves evasion of a physically realizable attack.

The summary includes all 24 stream/policy combinations; paired_effects.csv includes all 18 poison/policy comparisons. Each stream/policy saves predictions, paired probe/no-probe scores, actual candidate weights and training records when fitted; governed runs include engine events and version snapshots. Successful output directory is outputs/integration/swat_single_channel_poisoning_v1. Existing output blocks reruns. Failed runs retain INCOMPLETE artifacts and must not be treated as final evidence.

Inputs and implementation hashes, protocol, lifecycle plan, software versions, clean reproduction, exact identical static probe scores, and future-probe causality checks are saved. Initial reference is the existing 12 normal and 24 numerical-control feature windows. No reserved benign test or original attack telemetry is read. Previously examined development data are exploratory, not independent final validation.

## Execute

Save swat_single_channel_poisoning_v1.zip in Downloads, extract into ~/AdaptationGovernance, then:

    python ~/AdaptationGovernance/swat_poisoning_delivery/install.py
    cd ~/AdaptationGovernance/governance_delivery
    python -W error -m unittest discover -s swat_poisoning_tests -v
    python -W error run_swat_poisoning.py

The installer checks the reviewed dependencies and preserves conflicting files. The tests use synthetic data, including a complete 24-condition replay. They do not report actual SWaT attack effectiveness. All six poisoning conditions are retained; do not add budgets or channels after viewing outcomes.
