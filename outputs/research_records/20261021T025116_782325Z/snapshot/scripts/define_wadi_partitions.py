from pathlib import Path
import json
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
OUT = ROOT / "outputs/audit"
CONFIG = ROOT / "configs"

OUT.mkdir(parents=True, exist_ok=True)
CONFIG.mkdir(parents=True, exist_ok=True)

start = pd.Timestamp("2017-09-25 18:00:00")
boundary = pd.Timestamp("2017-10-09 18:00:00")
attack_end = pd.Timestamp("2017-10-11 18:00:00")

allocation = [
    ("detector_fit", 4),
    ("context_fit", 3),
    ("calibration", 2),
    ("protected_reference", 1),
    ("development", 2),
    ("benign_test", 2),
]

partitions = []
cursor = start

for name, days in allocation:
    stop = cursor + pd.Timedelta(days=days)
    partitions.append({
        "name": name,
        "source": "WADI_14days.csv",
        "start_inclusive": str(cursor),
        "end_exclusive": str(stop),
        "expected_rows": int(
            (stop - cursor).total_seconds()
        ),
    })
    cursor = stop

assert cursor == boundary

partitions.append({
    "name": "original_attack_test",
    "source": "WADI_attackdata.csv",
    "start_inclusive": str(boundary),
    "end_exclusive": str(
        attack_end + pd.Timedelta(seconds=1)
    ),
    "expected_rows": 172801,
})

plan = {
    "dataset": "WADI.A1_9 Oct 2017",
    "status": "initial protocol before model experiments",
    "timestamp_basis": (
        "Source-local timestamps; no timezone conversion"
    ),
    "sampling_interval_seconds": 1,
    "interval_convention": "[start_inclusive, end_exclusive)",
    "partitions": partitions,
    "excluded_process_channels": [
        "2_LS_001_AL",
        "2_LS_002_AL",
        "2_P_001_STATUS",
        "2_P_002_STATUS",
    ],
    "missing_value_policy": {
        "method": "causal forward fill",
        "maximum_gap_seconds": 10,
        "retain_missingness_indicators": True,
        "carry_values_between_partitions": False,
        "backward_fill": False,
        "remaining_missing_values": (
            "Retain as missing; exclude intersecting model windows"
        ),
    },
    "boundary_policy": (
        "Exclude normal record at 2017-10-09 18:00:00; "
        "retain the identical first attack-period record"
    ),
    "window_policy": {
        "cross_partition_windows": False,
        "window_length": "To be selected using development data",
        "stride": "To be selected using development data",
    },
    "fitting_policy": {
        "scaling": "Fit on detector_fit only",
        "detector": "Fit initially on detector_fit only",
        "context_checker": (
            "Fit on context_fit using detector_fit scaling"
        ),
        "score_and_context_calibration": "calibration only",
        "policy_selection": "development only",
        "reference": (
            "Not used for gradient fitting or hyperparameter search; "
            "used by the fixed promotion policy"
        ),
        "final_tests": (
            "No hyperparameter selection using benign_test "
            "or original_attack_test"
        ),
    },
}

destination = CONFIG / "wadi_partition_plan.json"
destination.write_text(
    json.dumps(plan, indent=2) + "\n",
    encoding="utf-8",
)

table = pd.DataFrame(partitions)
table.to_csv(OUT / "wadi_partition_plan.csv", index=False)

print(table.to_string(index=False))
print(f"\nPlan saved: {destination}")
print("\nRaw data remain unchanged.")
