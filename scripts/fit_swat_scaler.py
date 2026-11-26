from pathlib import Path
import json
import shutil
import tempfile

import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
SOURCE = ROOT / "data/processed/swat/partitioned_original"
FINAL = ROOT / "configs/swat/scaling_v1"

if FINAL.exists():
    raise SystemExit(f"Existing scaler preserved: {FINAL}")

metadata = json.loads((SOURCE / "metadata.json").read_text())
channels = metadata["process_channels"]

frame = pd.read_parquet(
    SOURCE / "detector_fit.parquet",
    columns=channels,
)
assert len(frame) == 129600
assert len(channels) == 51

values = frame.to_numpy(dtype=np.float64)
assert np.isfinite(values).all()

minimum = values.min(axis=0)
maximum = values.max(axis=0)
span = maximum - minimum
q25, centre, q75 = np.quantile(
    values, [0.25, 0.50, 0.75], axis=0, method="linear"
)
iqr = q75 - q25

# Training-only numerical guard; not selected from detector performance.
relative_tolerance = 1e-8
absolute_tolerance = 1e-12
tolerance = np.maximum(
    absolute_tolerance,
    relative_tolerance * span,
)

constant = span == 0
use_iqr = (~constant) & (iqr > tolerance)
use_range = (~constant) & ~use_iqr

scale = np.ones(len(channels), dtype=np.float64)
scale[use_iqr] = iqr[use_iqr]
scale[use_range] = span[use_range]

method = np.full(len(channels), "constant_scale_1", dtype=object)
method[use_iqr] = "IQR"
method[use_range] = "training_range"

assert np.isfinite(scale).all()
assert (scale > 0).all()

scaled = (values - centre) / scale
assert np.isfinite(scaled).all()
assert np.abs(scaled).max() < np.finfo(np.float32).max

restored = scaled * scale + centre
np.testing.assert_allclose(
    restored, values, rtol=1e-12, atol=1e-12
)

parameters = pd.DataFrame({
    "channel": channels,
    "centre": centre,
    "scale": scale,
    "scale_method": method,
    "training_min": minimum,
    "training_max": maximum,
    "training_range": span,
    "training_q25": q25,
    "training_q75": q75,
    "training_iqr": iqr,
    "iqr_tolerance": tolerance,
    "max_abs_scaled_training": np.abs(scaled).max(axis=0),
})

policy = {
    "version": 1,
    "fit_partition": "detector_fit",
    "training_rows": len(frame),
    "channel_order": channels,
    "transformation": "(value - training_median) / scale",
    "quantile_method": "linear",
    "iqr_relative_tolerance": relative_tolerance,
    "iqr_absolute_tolerance": absolute_tolerance,
    "scale_selection": (
        "IQR if greater than max(1e-12, 1e-8 * training_range); "
        "otherwise training_range for nonconstant channels; "
        "otherwise 1"
    ),
    "clipping": False,
    "constant_training_channels_retained": True,
    "provenance_columns_used_as_features": False,
    "other_partitions_read_for_fitting": False,
    "partitions_transformed": False,
}

FINAL.parent.mkdir(parents=True, exist_ok=True)
work = Path(tempfile.mkdtemp(prefix=".scaling_", dir=FINAL.parent))

try:
    parameters.to_csv(
        work / "scaler_parameters.csv",
        index=False,
        float_format="%.17g",
    )
    (work / "scaling_policy.json").write_text(
        json.dumps(policy, indent=2) + "\n",
        encoding="utf-8",
    )

    # Verify the persisted parameters, not only in-memory values.
    saved = pd.read_csv(
        work / "scaler_parameters.csv",
        float_precision="round_trip",
    )
    assert saved["channel"].tolist() == channels
    np.testing.assert_array_equal(saved["centre"].to_numpy(), centre)
    np.testing.assert_array_equal(saved["scale"].to_numpy(), scale)

    if FINAL.exists():
        raise FileExistsError(FINAL)
    work.rename(FINAL)

except Exception:
    shutil.rmtree(work, ignore_errors=True)
    raise

print("\nSCALER FIT SUMMARY")
print(f"Training rows: {len(frame):,}")
print(f"Channels: {len(channels)}")
print(parameters["scale_method"].value_counts().to_string())

print("\nRANGE-FALLBACK AND CONSTANT CHANNELS")
print(parameters.loc[
    parameters["scale_method"].ne("IQR"),
    ["channel", "scale_method", "scale", "training_min", "training_max"],
].to_string(index=False))

print(
    "\nLargest absolute scaled training value:",
    float(np.abs(scaled).max()),
)
print(f"\nSaved: {FINAL}")
print("Only detector_fit telemetry read. No other partitions transformed.")
