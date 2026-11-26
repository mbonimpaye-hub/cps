from pathlib import Path
import json
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
PILOTS = ROOT / "outputs/pilots"
FINAL = PILOTS / "wadi_threshold_adaptation_v2"

WINDOW = 60
BUFFER_SIZE = 1440
MINIMUM_SAMPLES = 100
UPDATE_EVERY = 1440  # Four hours at a ten-second scoring stride.
TARGET_QUANTILE = 0.99

if FINAL.exists():
    raise SystemExit(f"Already exists: {FINAL}")

WORK = Path(tempfile.mkdtemp(prefix="threshold_", dir=PILOTS))

try:
    baseline = PILOTS / "wadi_static_iforest_v2"
    model = joblib.load(baseline / "model.joblib")
    baseline_config = json.loads(
        (baseline / "configuration.json").read_text()
    )
    initial_threshold = float(baseline_config["threshold"])

    channels = pd.read_csv(
        ROOT / "configs/wadi/scaling_v2/scaler_parameters.csv"
    )["channel"].tolist()

    frame = pd.read_parquet(
        ROOT / "data/processed/wadi/partitioned_scaled_v2/development.parquet",
        columns=["timestamp"] + channels,
    )
    decisions = pd.read_parquet(
        PILOTS / "wadi_combined_context_v1/development_decisions.parquet"
    )

    times = pd.DatetimeIndex(frame["timestamp"])
    positions = times.get_indexer(decisions["timestamp"])

    assert (positions >= WINDOW - 1).all()
    assert np.diff(positions).min() == 10
    assert np.diff(positions).max() == 10

    values = frame[channels].to_numpy(dtype=float)
    features = np.empty(
        (len(positions), 4 * len(channels)),
        dtype=float,
    )

    print("Scoring aligned development windows ...", flush=True)
    for i, end in enumerate(positions):
        block = values[end - WINDOW + 1:end + 1]
        features[i] = np.concatenate([
            block.mean(axis=0),
            block.std(axis=0, ddof=0),
            block[-1],
            block[-1] - block[0],
        ])

    assert np.isfinite(features).all()
    scores = -model.score_samples(features)
    assert np.isfinite(scores).all()
    del features, values, frame

    timestamps = pd.DatetimeIndex(decisions["timestamp"])
    admitted = decisions["combined_decision"].eq(
        "admit"
    ).to_numpy()

    records = []
    updates = []
    summaries = []

    for policy in ("static", "always_adapt", "admission_only"):
        threshold = initial_threshold
        eligible_history = []
        alarms = []
        thresholds = []
        update_count = 0

        for i, score in enumerate(scores):
            # Predict first, using the threshold already in force.
            alarm = bool(score > threshold)
            alarms.append(alarm)
            thresholds.append(threshold)

            records.append({
                "policy": policy,
                "timestamp": timestamps[i],
                "score": float(score),
                "threshold_used": float(threshold),
                "alarm": alarm,
                "context_decision": decisions[
                    "combined_decision"
                ].iloc[i],
            })

            if policy == "static":
                continue

            if policy == "always_adapt" or admitted[i]:
                eligible_history.append(i)

            # Updates affect only subsequent predictions.
            if (
                (i + 1) % UPDATE_EVERY == 0
                and i + 1 < len(scores)
            ):
                cutoff = timestamps[i] - pd.Timedelta(
                    seconds=WINDOW
                )

                # Exclude recent windows that overlap the current window.
                candidates = [
                    j for j in eligible_history
                    if cutoff - pd.Timedelta(hours=4) < timestamps[j] <= cutoff
                ][-BUFFER_SIZE:]

                if len(candidates) < MINIMUM_SAMPLES:
                    continue

                new_threshold = float(np.quantile(
                    scores[candidates],
                    TARGET_QUANTILE,
                    method="higher",
                ))

                updates.append({
                    "policy": policy,
                    "decision_timestamp": str(timestamps[i]),
                    "effective_from": str(timestamps[i + 1]),
                    "buffer_windows": len(candidates),
                    "buffer_first_timestamp": str(
                        timestamps[candidates[0]]
                    ),
                    "buffer_last_timestamp": str(
                        timestamps[candidates[-1]]
                    ),
                    "old_threshold": threshold,
                    "new_threshold": new_threshold,
                })
                threshold = new_threshold
                update_count += 1

        alarms = np.asarray(alarms)
        summaries.append({
            "policy": policy,
            "windows": len(scores),
            "alarm_fraction": float(alarms.mean()),
            "alarm_runs": int((
                alarms & ~np.r_[False, alarms[:-1]]
            ).sum()),
            "updates": update_count,
            "initial_threshold": initial_threshold,
            "final_threshold": float(threshold),
            "mean_threshold_used": float(np.mean(thresholds)),
        })

    pd.DataFrame(records).to_parquet(
        WORK / "predictions.parquet",
        index=False, compression="zstd",
    )
    pd.DataFrame(updates).to_csv(
        WORK / "updates.csv", index=False
    )
    pd.DataFrame(summaries).to_csv(
        WORK / "summary.csv", index=False
    )

    config = {
        "purpose": "normal-history threshold-adaptation pilot",
        "detector": "fixed wadi_static_iforest_v2",
        "partition": "development",
        "window_samples": WINDOW,
        "score_stride_seconds": 10,
        "update_every_windows": UPDATE_EVERY,
        "maximum_buffer_windows": BUFFER_SIZE,
        "historical_horizon_hours": 4,
        "history_interval": "(cutoff - 4 hours, cutoff]",
        "matched_historical_horizon": True,
        "minimum_buffer_windows": MINIMUM_SAMPLES,
        "target_quantile": TARGET_QUANTILE,
        "predict_before_update": True,
        "recent_window_exclusion_seconds": WINDOW,
        "threshold_change_bounds": None,
        "quarantine_release": False,
        "model_retraining": False,
        "promotion_tests": False,
        "rollback": False,
        "final_tests_read": False,
        "note": (
            "Buffer windows overlap each other; "
            "counts do not represent independent samples."
        ),
    }
    (WORK / "configuration.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )

    WORK.rename(FINAL)
    print("\nTHRESHOLD ADAPTATION SUMMARY")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"\nSaved to: {FINAL}")
    print("Final tests remain untouched.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
