from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
FOLDER = ROOT / "outputs/pilots/wadi_temporal_checker_v1"
SOURCE = ROOT / "data/processed/wadi/partitioned_scaled_v2"

config = json.loads(
    (FOLDER / "configuration.json").read_text()
)
saved = joblib.load(FOLDER / "checker.joblib")
models = saved["models"]
references = saved["residual_references"]
lags = config["lags_seconds"]
stride = config["score_stride_seconds"]

channels = list(models)
columns = channels + [f"missing__{c}" for c in channels]
records = []

for partition in ("calibration", "development"):
    frame = pd.read_parquet(
        SOURCE / f"{partition}.parquet",
        columns=columns,
    )
    if partition == "calibration":
        frame = frame.iloc[len(frame) // 2:].reset_index(drop=True)

    endpoints = np.arange(lags, len(frame), stride)

    for channel in channels:
        values = frame[channel].to_numpy(dtype=float)
        missing = frame[
            f"missing__{channel}"
        ].to_numpy(dtype=bool)

        valid = ~np.column_stack([
            missing[endpoints - lag]
            for lag in range(lags + 1)
        ]).any(axis=1)

        selected = endpoints[valid]
        x = np.column_stack([
            values[selected - lag]
            for lag in range(1, lags + 1)
        ])

        residual = np.abs(
            values[selected] - models[channel].predict(x)
        )
        reference = references[channel]
        percentiles = np.searchsorted(
            reference, residual, side="right"
        ) / len(reference)

        records.append({
            "partition": partition,
            "channel": channel,
            "eligible_samples": len(selected),
            "median_percentile": float(np.median(percentiles)),
            "fraction_above_p99": float(
                (percentiles > 0.99).mean()
            ),
            "fraction_above_reference_max": float(
                (residual > reference[-1]).mean()
            ),
            "reference_residual_p95": float(
                np.quantile(reference, 0.95)
            ),
            "current_residual_p95": float(
                np.quantile(residual, 0.95)
            ),
        })

    del frame

report = pd.DataFrame(records)
destination = ROOT / "outputs/audit/wadi_temporal_residual_diagnostics.csv"
report.to_csv(destination, index=False)

for partition in ("calibration", "development"):
    subset = report[report["partition"].eq(partition)]
    print(f"\n{partition}: highest persistent residual percentiles")
    print(
        subset.sort_values(
            ["median_percentile", "fraction_above_p99"],
            ascending=False,
        ).head(15).to_string(index=False)
    )
    print(
        "Channels with median percentile above 0.99:",
        int(subset["median_percentile"].gt(0.99).sum()),
    )

print(f"\nSaved: {destination}")
print("No models, thresholds, or input data changed.")
