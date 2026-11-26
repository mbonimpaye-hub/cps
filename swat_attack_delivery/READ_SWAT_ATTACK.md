# Frozen SWaT recorded-attack evaluation

This package evaluates the saved **initial** lagged cross-channel ridge detector
at its existing threshold. It does not fit, recalibrate, adapt, select a model,
or assess a poisoned candidate on physical attacks. Earlier synthetic experiments
remain closed. Original SWaT telemetry and model binaries are not bundled.

Install from the AdaptationGovernance directory, then run from governance_delivery:

    python ../swat_attack_delivery/install.py
    python -W error -m unittest discover -s swat_attack_tests -v
    python -W error run_swat_attack_evaluation.py --freeze
    python -W error run_swat_attack_evaluation.py --run

Use `&&` between commands to stop at the first failure. Freeze hashes the raw
attack workbook, attack list, saved scaler, channel order, numeric channel order,
model, threshold configuration, protocol and relevant implementation files.
It does not deserialize a model or calculate detector scores.
Run verifies the inputs before creating an exclusive attempt marker. A started,
failed or completed attempt blocks repetition. Do not delete this marker to tune
or rerun the evaluation. Unexpected source/schema changes stop the evaluation.

The candidate prediction grid is timestamp-based: source first timestamp plus
64+10k seconds, throughout the file. There is no grid reset or clock compression
after the gap. Missing endpoints and endpoints whose conservative 65-second
input support crosses the gap are logged and excluded. No interpolation, filling,
clipping, startup deletion, or external partition history is used. The 65-second
support is the conservative support convention used in the preceding replays.

Primary window labels are any normalized workbook attack label in the complete
support. Only audited literal labels Normal, Attack and A ttack are allowed.
This labels some windows after an episode ends as positive; event detection is
stricter and requires the alarm endpoint inside the episode itself. Detection
delay is missing for misses, never zero. No point adjustment is applied.
Overlapping windows are not independent samples; these counts are descriptive.

All 35 workbook episodes are reported, including the unmatched December29
06:30 episode. The attack-list analysis separately uses 36 timed entries.
The only date corrections are start years for IDs37..41 (2015 to2016), supported
by matching workbook dates and times. Both original and interpreted fields are
saved. IDs5,9,12,15,18 have no end and are not included in timed denominators.
The ID41 endpoint discrepancy remains: list13:40:56, workbook13:41:11.
Secondary attack-list negatives include unresolved entries and must not be
called established benign observations. Adjacent IDs10/11 and27/28 remain
separate list events even though workbook episode labels merge them.
The supplied attack-list note describes interpolated recorded values; detection
of this recording cannot establish detectability of the original physical signal.

Outputs: outputs/integration/swat_original_attack_evaluation_v1
- predictions.parquet: scores, fixed threshold, alarms, both label definitions,
  timestamps, support starts and source row provenance
- original_labels.parquet and excluded_endpoints.csv
- labelled_episode_results.csv and attack_list_event_results.csv
- annotation_register.csv and annotation_reconciliation.csv
- metrics.json (precision/recall/F1/confusion counts/ROC-AUC/average precision)
- frozen_lock.json and provenance.json

ROC-AUC and average precision use saved continuous scores; operational metrics
use the fixed threshold and strict score>threshold comparison. This is recorded
attack sensitivity, not poisoning resistance or a physically realizable attack
validation. Do not retune after inspecting the results.
