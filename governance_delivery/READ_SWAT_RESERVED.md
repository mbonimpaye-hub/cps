# Locked reserved-period SWaT replay

The earlier review ZIP is an evidence record and does not need installation. This package implements the proposed next normal-period experiment. It does not evaluate original attacks or reopen WADI/BATADAL development.

The source is exactly the first 43,200 observations (12 hours) of the 63,000-row SWaT benign_test partition. Every stream and policy resets to the frozen initial Ridge snapshot. The magnitude-v2 checker, including predictors, normalization, qualifications, neighbours, and thresholds, is loaded unchanged. No checker calibration or fitting occurs. Candidate detector refitting still occurs under the previously tested causal trainers.

All twenty streams and four policies are retained: static, fixed_unconditional, split_control, contextual. Poison/shift/probe constructions, timings, training split/purge, references, and lifecycle rules are unchanged. Results include 80 summaries, 24 same-policy poisoning comparisons, 48 legitimate-shift utility rows, and 288 offline paired shift-probe comparisons. All per-stream context, per-policy predictions, training records, fitted candidates, active snapshots, and lifecycle logs are saved. Each policy's probe-only baseline determines poisoning assessability. Fewer than ten baseline additional windows means unassessable; do not increase amplitudes, select another block, or change cutoffs. Utility-pass flags concern the utility endpoint only, not a joint security/utility success claim; sensitivity retention is reported separately.

The freeze mode hashes all declared source/model/config/code inputs and records the exact fixed protocol under configs/swat/reserved_replay_v1/lock.json. It generates no predictions and deserializes no models. Hashing the Parquet bytes reads the file for integrity, without computing detector outcomes. The run mode checks the exact input set and every hash before evaluation, then rechecks before final output publication. Changed inputs block execution.

An attempt record is created before evaluation. A completed or failed attempt prevents a silent repeat. If evaluation fails, retain the attempt record and report the error; do not delete it or alter the protocol to rerun. An infrastructure correction would require a separately documented decision. A frozen input mismatch is detected before an evaluation attempt is started. This is a reproducibility guard, not proof of external preregistration or a cryptographic trust root.

Run from governance_delivery:

    python -W error -m unittest discover -s swat_reserved_tests -v
    python -W error run_swat_reserved_replay.py --freeze
    python -W error run_swat_reserved_replay.py --run

The tests create synthetic projects in temporary directories and do not inspect your project's reserved observations. Use && between these commands so a failing step stops the sequence. The source clock must match the existing frozen partition plan. Initial model binaries, numerical references, and the magnitude-v2 checker must already exist from earlier runs. Installation checks the reviewed dependency hashes and never replaces earlier implementations or results.

Output: outputs/integration/swat_reserved_replay_v1. Attempt record: outputs/integration/swat_reserved_replay_v1.attempt.json. Freeze record: configs/swat/reserved_replay_v1/lock.json. Paths are new and cannot overwrite prior runs.

Interpretation boundaries: this is temporal transfer of the same known synthetic construction, not an unseen attack-family test or physically verified poisoning. All windows overlap, so their counts are not independent sample counts. Old reference controls are reused and do not provide independent reference validation. Zero promotions cannot establish a defense that supports useful adaptation. The remaining 5.5 hours of the normal partition and original attack telemetry are not scored here; no substitute-period search is allowed. The file is loaded as a partition before its fixed first-12-hour slice is scored. No dataset03/04 or WADI detector evaluation occurs in this package.
