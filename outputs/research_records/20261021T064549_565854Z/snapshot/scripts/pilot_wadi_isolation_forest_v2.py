from pathlib import Path
import json
import tempfile
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ROOT = Path.home() / "AdaptationGovernance"
BASE = ROOT / "data/processed/wadi"
SOURCE = BASE / "partitioned_scaled_v2"
INDICES = BASE / "pilot_window_indices"
PARENT = ROOT / "outputs/pilots"
FINAL = PARENT / "wadi_static_iforest_v2"

PARENT.mkdir(parents=True, exist_ok=True)
if FINAL.exists():
    raise SystemExit(f"Output already exists: {FINAL}")

WORK = Path(tempfile.mkdtemp(prefix="iforest_", dir=PARENT))
SEED = 42
ALPHA = 0.01

channels = pd.read_csv(
    ROOT / "configs/wadi/scaling_v2/scaler_parameters.csv"
)["channel"].tolist()

def features(partition):
    print(f"Building features: {partition}", flush=True)

    frame = pd.read_parquet(
        SOURCE / f"{partition}.parquet",
        columns=channels,
    )
    windows = pd.read_parquet(
        INDICES / f"{partition}.parquet"
    )

    values = frame.to_numpy(dtype=np.float64)
    result = np.empty(
        (len(windows), 4 * len(channels)),
        dtype=np.float64,
    )

    for i, (start, stop) in enumerate(zip(
        windows["start_row_inclusive"],
        windows["stop_row_exclusive"],
    )):
        block = values[start:stop]
        result[i] = np.concatenate([
            block.mean(axis=0),
            block.std(axis=0, ddof=0),
            block[-1],
            block[-1] - block[0],
        ])

    assert np.isfinite(result).all()
    return result, windows

try:
    started = time.perf_counter()
    train, train_windows = features("detector_fit")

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

    # Higher scores mean more anomalous.
    # We do not use IsolationForest's built-in decision threshold.
    calibration, calibration_windows = features("calibration")
    calibration_scores = -model.score_samples(calibration)

    threshold = float(np.quantile(
        calibration_scores,
        1 - ALPHA,
        method="higher",
    ))

    development, development_windows = features("development")
    development_scores = -model.score_samples(development)

    summary = []
    for name, scores, windows in [
        ("calibration", calibration_scores, calibration_windows),
        ("development", development_scores, development_windows),
    ]:
        alarms = scores > threshold

        pd.DataFrame({
            "window_id": windows["window_id"],
            "timestamp": windows["end_timestamp"],
            "anomaly_score": scores,
            "alarm": alarms,
            "has_original_missing": windows[
                "has_original_missing"
            ],
        }).to_parquet(
            WORK / f"{name}_scores.parquet",
            index=False,
            compression="zstd",
        )

        # Runs are consecutive positive window decisions,
        # not independently verified attack events.
        alarm_runs = int((
            alarms & ~np.r_[False, alarms[:-1]]
        ).sum())

        summary.append({
            "partition": name,
            "windows": len(scores),
            "alarm_windows": int(alarms.sum()),
            "alarm_fraction": float(alarms.mean()),
            "consecutive_alarm_runs": alarm_runs,
        })

    feature_names = [
        f"{stat}__{channel}"
        for stat in ("mean", "std", "last", "net_change")
        for channel in channels
    ]

    config = {
        "purpose": "static normal-data feasibility baseline",
        "model": "IsolationForest",
        "seed": SEED,
        "n_estimators": 200,
        "max_samples": 256,
        "training_partition": "detector_fit",
        "training_windows": len(train),
        "feature_count": train.shape[1],
        "feature_names": feature_names,
        "calibration_partition": "calibration",
        "target_calibration_alarm_fraction": ALPHA,
        "threshold": threshold,
        "alarm_rule": "anomaly_score > threshold",
        "fit_seconds": fit_seconds,
        "total_seconds": time.perf_counter() - started,
        "adaptation_enabled": False,
        "final_tests_read": False,
        "missingness_used_as_detector_feature": False,
    }

    joblib.dump(model, WORK / "model.joblib")
    (WORK / "configuration.json").write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(summary).to_csv(
        WORK / "summary.csv", index=False
    )

    WORK.rename(FINAL)

    print("\nSTATIC BASELINE SUMMARY")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nFeatures: {train.shape[1]}")
    print(f"Threshold: {threshold:.8f}")
    print(f"Model fitting time: {fit_seconds:.2f} seconds")
    print(f"Total time: {config['total_seconds']:.2f} seconds")
    print(f"Saved to: {FINAL}")
    print("Final tests and protected reference were not read.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
