from pathlib import Path
import hashlib
import json
import shutil
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest

ROOT = Path.home() / "AdaptationGovernance"
SOURCE = ROOT / "data/processed/swat/partitioned_scaled_v1"
FINAL = ROOT / "outputs/pilots/swat_static_iforest_v1"

WINDOW = 60
STRIDE = 10
SEED = 42

if FINAL.exists():
    raise SystemExit(f"Existing experiment preserved: {FINAL}")

metadata = json.loads((SOURCE / "metadata.json").read_text())
channels = metadata["process_channels"]
assert len(channels) == 51

feature_names = [
    f"{statistic}__{channel}"
    for statistic in ("mean", "std", "last", "net_change")
    for channel in channels
]

def build_features(partition):
    print(f"Building features: {partition}", flush=True)
    frame = pd.read_parquet(SOURCE / f"{partition}.parquet")
    timestamps = frame["timestamp"]

    assert timestamps.is_unique
    assert timestamps.diff().iloc[1:].eq(
        pd.Timedelta(seconds=1)
    ).all()

    values = frame[channels].to_numpy(dtype=np.float64)
    assert np.isfinite(values).all()
    starts = np.arange(0, len(values) - WINDOW + 1, STRIDE)
    features = np.empty(
        (len(starts), len(feature_names)), dtype=np.float64
    )

    for index, start in enumerate(starts):
        window = values[start:start + WINDOW]
        features[index] = np.concatenate([
            window.mean(axis=0),
            window.std(axis=0, ddof=0),
            window[-1],
            window[-1] - window[0],
        ])

    assert np.isfinite(features).all()
    # sklearn's trees use float32 internally.
    assert np.isfinite(features.astype(np.float32)).all()

    support = pd.DataFrame({
        "window_start": timestamps.iloc[starts].to_numpy(),
        "timestamp": timestamps.iloc[starts + WINDOW - 1].to_numpy(),
        "source_start_excel_row": frame["source_excel_row"]
            .iloc[starts].to_numpy(),
        "source_end_excel_row": frame["source_excel_row"]
            .iloc[starts + WINDOW - 1].to_numpy(),
    })
    return features, support

started = time.perf_counter()
train, _ = build_features("detector_fit")
model = IsolationForest(
    n_estimators=200,
    max_samples=256,
    contamination="auto",
    random_state=SEED,
    n_jobs=2,
)

fit_started = time.perf_counter()
model.fit(train)
fit_seconds = time.perf_counter() - fit_started
del train

calibration, calibration_support = build_features("calibration")
calibration_scores = -model.score_samples(calibration)
assert np.isfinite(calibration_scores).all()

threshold = float(np.quantile(
    calibration_scores, 0.99, method="higher"
))
del calibration

FINAL.parent.mkdir(parents=True, exist_ok=True)
WORK = Path(tempfile.mkdtemp(prefix=".swat_iforest_", dir=FINAL.parent))

summaries = []
blocks = []

try:
    for partition in ("calibration", "development"):
        if partition == "calibration":
            scores = calibration_scores
            support = calibration_support.copy()
        else:
            features, support = build_features(partition)
            scores = -model.score_samples(features)
            del features

        assert np.isfinite(scores).all()
        alarms = scores > threshold

        support["anomaly_score"] = scores
        support["threshold"] = threshold
        support["alarm"] = alarms
        support.to_parquet(
            WORK / f"{partition}_scores.parquet", index=False
        )

        alarm_runs = int(
            (alarms & ~np.r_[False, alarms[:-1]]).sum()
        )
        summaries.append({
            "partition": partition,
            "windows": len(scores),
            "alarm_windows": int(alarms.sum()),
            "alarm_fraction": float(alarms.mean()),
            "consecutive_alarm_runs": alarm_runs,
        })

        # Blocks anchored at each partition's first raw observation.
        block_ids = (
            (support["timestamp"] - support["window_start"].iloc[0])
            .dt.total_seconds() // (4 * 3600)
        ).astype(int)

        for block, group in support.groupby(block_ids):
            blocks.append({
                "partition": partition,
                "four_hour_block": int(block),
                "windows": len(group),
                "alarm_windows": int(group["alarm"].sum()),
                "alarm_fraction": float(group["alarm"].mean()),
            })

    joblib.dump(model, WORK / "model.joblib")
    pd.DataFrame(summaries).to_csv(WORK / "summary.csv", index=False)
    pd.DataFrame(blocks).to_csv(
        WORK / "four_hour_summary.csv", index=False
    )

    configuration = {
        "status": "Fixed static feasibility baseline",
        "source": str(SOURCE.relative_to(ROOT)),
        "scaler_parameters_sha256": hashlib.sha256(
            (SOURCE / "scaler_parameters.csv").read_bytes()
        ).hexdigest(),
        "training_partition": "detector_fit",
        "threshold_partition": "calibration",
        "scored_partitions": ["calibration", "development"],
        "window_samples": WINDOW,
        "stride_samples": STRIDE,
        "first_window_endpoint_offset_seconds": WINDOW - 1,
        "windows_cross_partition_boundaries": False,
        "feature_order": feature_names,
        "standard_deviation_ddof": 0,
        "score": "negative sklearn score_samples; larger is anomalous",
        "threshold": threshold,
        "threshold_quantile": 0.99,
        "quantile_method": "higher",
        "alarm_rule": "score > threshold",
        "n_estimators": 200,
        "max_samples": 256,
        "seed": SEED,
        "n_jobs": 2,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
        "fit_seconds": fit_seconds,
        "total_seconds": time.perf_counter() - started,
        "protected_reference_read": False,
        "reserved_test_partitions_read": False,
        "adaptation_performed": False,
        "note": (
            "Overlapping windows are dependent. "
            "Development alarm fractions do not measure attack recall."
        ),
    }
    (WORK / "configuration.json").write_text(
        json.dumps(configuration, indent=2) + "\n",
        encoding="utf-8",
    )

    if FINAL.exists():
        raise FileExistsError(FINAL)
    WORK.rename(FINAL)

    print("\nSTATIC BASELINE SUMMARY")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"\nFeatures: {len(feature_names)}")
    print(f"Threshold: {threshold:.8f}")
    print(f"Model fitting time: {fit_seconds:.2f} seconds")

    print("\nFOUR-HOUR ALARM SUMMARY")
    print(pd.DataFrame(blocks).to_string(index=False))
    print(f"\nSaved: {FINAL}")
    print("No adaptation. Protected reference and reserved tests not read.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
