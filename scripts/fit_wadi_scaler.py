from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
SOURCE = ROOT / "data/processed/wadi/partitioned_filled"
OUT = ROOT / "configs/wadi"
OUT.mkdir(parents=True, exist_ok=True)

destination = OUT / "scaler_parameters.csv"
if destination.exists():
    raise SystemExit(
        f"Already exists: {destination}\n"
        "Stopping to preserve the earlier scaler."
    )

frame = pd.read_parquet(SOURCE / "detector_fit.parquet")

channels = [
    c for c in frame.columns
    if c != "timestamp" and not c.startswith("missing__")
]
values = frame[channels]

assert len(channels) == 123
assert np.isfinite(values.to_numpy(dtype=float)).all()

median = values.median()
q25 = values.quantile(0.25)
q75 = values.quantile(0.75)
iqr = q75 - q25
minimum = values.min()
maximum = values.max()
span = maximum - minimum

scale = iqr.copy()
method = pd.Series("IQR", index=channels)

zero_iqr = iqr.eq(0)
range_fallback = zero_iqr & span.gt(0)
constant = span.eq(0)

scale.loc[range_fallback] = span.loc[range_fallback]
method.loc[range_fallback] = "training_range"

scale.loc[constant] = 1.0
method.loc[constant] = "constant_scale_1"

assert np.isfinite(scale.to_numpy()).all()
assert scale.gt(0).all()

parameters = pd.DataFrame({
    "channel": channels,
    "median": median.reindex(channels).to_numpy(),
    "q25": q25.reindex(channels).to_numpy(),
    "q75": q75.reindex(channels).to_numpy(),
    "training_min": minimum.reindex(channels).to_numpy(),
    "training_max": maximum.reindex(channels).to_numpy(),
    "scale": scale.reindex(channels).to_numpy(),
    "scale_method": method.reindex(channels).to_numpy(),
    "unique_training_values": [
        int(values[c].nunique()) for c in channels
    ],
})

parameters.to_csv(destination, index=False)

policy = {
    "fit_partition": "detector_fit",
    "fit_rows": len(frame),
    "process_channels": len(channels),
    "transformation": "(value - training_median) / scale",
    "primary_scale": "training interquartile range",
    "zero_IQR_fallback": "training maximum minus minimum",
    "constant_channel_scale": 1.0,
    "clipping": False,
    "missingness_indicators_scaled": False,
    "timestamps_used_as_features": False,
    "other_partitions_used_for_fitting": False,
}

(OUT / "scaling_policy.json").write_text(
    json.dumps(policy, indent=2) + "\n",
    encoding="utf-8",
)

print("\nSCALER FIT SUMMARY")
print(f"Training rows: {len(frame):,}")
print(f"Channels: {len(channels)}")
print(method.value_counts().to_string())

print("\nCONSTANT TRAINING CHANNELS")
for channel in parameters.loc[
    parameters["scale_method"].eq("constant_scale_1"),
    "channel",
]:
    print(channel)

print(f"\nParameters saved: {destination}")
print("No other partitions were read or transformed.")
