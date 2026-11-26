from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
SOURCE = ROOT / "data/processed/wadi/partitioned_scaled"
PARAMETERS = ROOT / "configs/wadi/scaler_parameters.csv"
OUT = ROOT / "outputs/audit"

parameters = pd.read_csv(PARAMETERS).set_index("channel")
channels = parameters.index.tolist()
float32_limit = np.finfo(np.float32).max
records = []

for partition in ("detector_fit", "calibration", "development"):
    frame = pd.read_parquet(
        SOURCE / f"{partition}.parquet",
        columns=channels,
    )

    maximum = frame.abs().max()

    print(f"\n{partition}: largest scaled magnitudes")
    print(maximum.nlargest(10).to_string())

    for channel, magnitude in maximum.items():
        records.append({
            "partition": partition,
            "channel": channel,
            "max_abs_scaled": magnitude,
            "exceeds_float32": magnitude > float32_limit,
            "scale": parameters.loc[channel, "scale"],
            "scale_method": parameters.loc[
                channel, "scale_method"
            ],
            "training_min": parameters.loc[
                channel, "training_min"
            ],
            "training_max": parameters.loc[
                channel, "training_max"
            ],
        })

report = pd.DataFrame(records)
report.to_csv(OUT / "wadi_numeric_range.csv", index=False)

print("\nCHANNELS EXCEEDING FLOAT32 RANGE")
affected = report[report["exceeds_float32"]]
if affected.empty:
    print(
        "None at observation level. "
        "Next check: derived window features."
    )
else:
    print(affected.to_string(index=False))

print("\nSMALLEST SAVED SCALES")
print(
    parameters[
        ["scale", "scale_method", "training_min", "training_max"]
    ].sort_values("scale").head(10).to_string()
)

print(f"\nSaved: {OUT / 'wadi_numeric_range.csv'}")
print("No files modified except the diagnostic report.")
