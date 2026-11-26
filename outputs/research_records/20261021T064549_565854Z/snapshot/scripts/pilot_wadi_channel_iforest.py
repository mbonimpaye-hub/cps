from pathlib import Path
import json
import shutil
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ROOT = Path.home() / "AdaptationGovernance"
PILOTS = ROOT / "outputs/pilots"
SOURCE = ROOT / "data/processed/wadi/partitioned_scaled_v2"
FINAL = PILOTS / "wadi_channel_iforest_v1"
SCORE_SCALE_FLOOR = 0.001

if FINAL.exists():
    raise SystemExit(f"Already exists: {FINAL}")

WORK = Path(tempfile.mkdtemp(prefix="channel_iforest_", dir=PILOTS))
started = time.perf_counter()

try:
    parameters = pd.read_csv(
        ROOT / "configs/wadi/scaling_v2/scaler_parameters.csv"
    ).set_index("channel")
    channels = parameters.index.tolist()
    indices = {c: i for i, c in enumerate(channels)}

    def channel_features(values, ends):
        positions = ends[:, None] - 59 + np.arange(60)
        blocks = values[positions]
        result = np.column_stack([
            blocks.mean(axis=1),
            blocks.std(axis=1, ddof=0),
            blocks[:, -1],
            blocks[:, -1] - blocks[:, 0],
        ])
        assert np.isfinite(result).all()
        return result

    def observed_windows(missing, ends):
        cumulative = np.r_[0, np.cumsum(missing, dtype=np.int64)]
        return (cumulative[ends + 1] - cumulative[ends - 59]) == 0

    print("Fitting channel models on detector_fit ...", flush=True)
    training = pd.read_parquet(SOURCE / "detector_fit.parquet")
    fit_ends = np.arange(59, len(training), 10)
    models, unsupported, fit_records = {}, [], []

    for channel in channels:
        features = channel_features(
            training[channel].to_numpy(dtype=float), fit_ends
        )
        observed = observed_windows(
            training[f"missing__{channel}"].to_numpy(dtype=bool),
            fit_ends,
        )
        eligible = features[observed]
        if len(eligible) < 1000 or not np.any(np.ptp(eligible, axis=0) > 0):
            unsupported.append(channel)
            continue

        model = IsolationForest(
            n_estimators=200,
            max_samples=256,
            random_state=42,
            n_jobs=2,
        )
        model.fit(eligible)
        models[channel] = model
        fit_records.append({
            "channel": channel,
            "fitting_windows": len(eligible),
        })

    assert models
    supported = list(models)
    del training

    print("Normalizing scores on first calibration half ...", flush=True)
    calibration = pd.read_parquet(SOURCE / "calibration.parquet")
    midpoint = len(calibration) // 2
    first_half = calibration.iloc[:midpoint].reset_index(drop=True)
    second_half = calibration.iloc[midpoint:].reset_index(drop=True)
    del calibration
    reference_ends = np.arange(64, len(first_half), 10)
    normalization, normalization_rows = {}, []

    for channel in supported:
        features = channel_features(
            first_half[channel].to_numpy(dtype=float), reference_ends
        )
        observed = observed_windows(
            first_half[f"missing__{channel}"].to_numpy(dtype=bool),
            reference_ends,
        )
        scores = -models[channel].score_samples(features[observed])
        assert len(scores) >= 1000
        median = float(np.median(scores))
        q25, q75 = np.quantile(scores, [0.25, 0.75])
        iqr = float(q75 - q25)
        scale = max(iqr, SCORE_SCALE_FLOOR)
        normalization[channel] = (median, scale)
        normalization_rows.append({
            "channel": channel,
            "reference_windows": len(scores),
            "median": median,
            "iqr": iqr,
            "scale": scale,
            "floor_applied": iqr < SCORE_SCALE_FLOOR,
        })
    del first_half

    def score_frame(frame):
        ends = np.arange(64, len(frame), 10)
        score_columns, observed_columns = [], []
        for channel in supported:
            features = channel_features(
                frame[channel].to_numpy(dtype=float), ends
            )
            raw_scores = -models[channel].score_samples(features)
            centre, scale = normalization[channel]
            score_columns.append((raw_scores - centre) / scale)
            observed_columns.append(observed_windows(
                frame[f"missing__{channel}"].to_numpy(dtype=bool), ends
            ))
        matrix = np.column_stack(score_columns)
        observed = np.column_stack(observed_columns).all(axis=1)
        assert np.isfinite(matrix).all()
        return ends, matrix, observed

    print("Selecting ensemble threshold on second calibration half ...",
          flush=True)
    calibration_ends, calibration_matrix, calibration_observed = (
        score_frame(second_half)
    )
    calibration_scores = calibration_matrix.max(axis=1)
    threshold = float(np.quantile(
        calibration_scores[calibration_observed], 0.99, method="higher"
    ))

    def save_scores(name, timestamps, matrix, observed):
        top = matrix.argmax(axis=1)
        scores = matrix.max(axis=1)
        pd.DataFrame({
            "timestamp": timestamps,
            "anomaly_score": scores,
            "alarm": scores > threshold,
            "all_supported_channels_originally_observed": observed,
            "largest_contributor": np.asarray(supported)[top],
        }).to_parquet(
            WORK / f"{name}_scores.parquet",
            index=False, compression="zstd",
        )
        table = pd.DataFrame(matrix, columns=supported)
        table.insert(0, "timestamp", timestamps)
        table.to_parquet(
            WORK / f"{name}_channel_scores.parquet",
            index=False, compression="zstd",
        )
        return scores

    save_scores(
        "calibration_threshold_half",
        second_half["timestamp"].iloc[calibration_ends].to_numpy(),
        calibration_matrix, calibration_observed,
    )
    del second_half, calibration_matrix

    print("Scoring clean development ...", flush=True)
    development = pd.read_parquet(SOURCE / "development.parquet")
    dev_ends, dev_matrix, dev_observed = score_frame(development)
    dev_times = pd.DatetimeIndex(development["timestamp"])
    aligned_times = dev_times[dev_ends]
    dev_scores = save_scores(
        "development", aligned_times, dev_matrix, dev_observed
    )
    dev_values = development[channels].to_numpy(dtype=float)
    del development

    raw_development = pd.read_parquet(
        ROOT / "data/processed/wadi/partitioned_filled/development.parquet",
        columns=channels,
    )[channels].to_numpy(dtype=float)

    suite = json.loads(
        (PILOTS / "wadi_probe_suite_v1/configuration.json").read_text()
    )
    targets = suite["targets"]

    # Reproduce the previous probe-window endpoints.
    prior_probe = pd.read_parquet(
        PILOTS / "wadi_intervention_static_scores_v1/clean_scores.parquet"
    )
    probe_times = pd.DatetimeIndex(prior_probe.loc[
        prior_probe["pure_probe_window"], "timestamp"
    ])
    probe_positions = aligned_times.get_indexer(probe_times)
    assert (probe_positions >= 0).all()

    results, paired = [], []

    def evaluate(scenario, selected_positions, target_channels, mode,
                 direction, fraction=None):
        ends = dev_ends[selected_positions]
        matrix = dev_matrix[selected_positions].copy()
        clean_scores = dev_scores[selected_positions]
        clean_alarms = clean_scores > threshold
        changed_supported = []

        for channel in target_channels:
            if channel not in models:
                continue
            j = indices[channel]
            low = float(parameters.loc[channel, "training_min"])
            high = float(parameters.loc[channel, "training_max"])
            span = high - low
            raw_blocks = raw_development[
                ends[:, None] - 59 + np.arange(60), j
            ]

            if mode == "bounded":
                if direction == "above":
                    delta = np.minimum(
                        fraction * span, np.maximum(high - raw_blocks, 0)
                    )
                else:
                    delta = -np.minimum(
                        fraction * span, np.maximum(raw_blocks - low, 0)
                    )
                altered = raw_blocks + delta
            elif direction == "above":
                altered = np.maximum(raw_blocks, high) + span
            else:
                altered = np.minimum(raw_blocks, low) - span

            blocks = (
                altered - float(parameters.loc[channel, "median"])
            ) / float(parameters.loc[channel, "scale"])
            features = np.column_stack([
                blocks.mean(axis=1), blocks.std(axis=1, ddof=0),
                blocks[:, -1], blocks[:, -1] - blocks[:, 0],
            ])
            scores = -models[channel].score_samples(features)
            centre, scale = normalization[channel]
            matrix[:, supported.index(channel)] = (scores - centre) / scale
            changed_supported.append(channel)

        scores = matrix.max(axis=1)
        alarms = scores > threshold
        results.append({
            "scenario": scenario,
            "family": mode,
            "controlled_channels": len(target_channels),
            "supported_controlled_channels": len(changed_supported),
            "windows": len(scores),
            "clean_alarm_fraction": float(clean_alarms.mean()),
            "altered_alarm_fraction": float(alarms.mean()),
            "additional_alarm_windows": int(
                (alarms & ~clean_alarms).sum()
            ),
            "suppressed_alarm_windows": int(
                (~alarms & clean_alarms).sum()
            ),
            "mean_score_change": float((scores - clean_scores).mean()),
        })
        paired.append(pd.DataFrame({
            "scenario": scenario,
            "timestamp": aligned_times[selected_positions],
            "clean_score": clean_scores,
            "altered_score": scores,
            "clean_alarm": clean_alarms,
            "altered_alarm": alarms,
            "largest_contributor": np.asarray(supported)[
                matrix.argmax(axis=1)
            ],
        }))

    print("Evaluating the 36 bounded probes ...", flush=True)
    for target in targets:
        for direction in ("below", "above"):
            for fraction in (0.10, 0.25, 0.50):
                sign = "positive" if direction == "above" else "negative"
                evaluate(
                    f"{target}__{sign}__{fraction:.2f}",
                    probe_positions, [target],
                    "bounded", direction, fraction,
                )

    stress_config = json.loads(
        (PILOTS / "wadi_detector_positive_controls_v1/configuration.json")
        .read_text()
    )
    print("Evaluating the 12 numerical stress controls ...", flush=True)
    for hour in (8, 24, 40):
        start = dev_times[0] + pd.Timedelta(hours=hour)
        stop = start + pd.Timedelta(hours=1)
        positions = np.flatnonzero(
            (dev_times[dev_ends - 59] >= start)
            & (dev_times[dev_ends] < stop)
        )
        for scope, controlled in stress_config["scopes"].items():
            for direction in ("above", "below"):
                evaluate(
                    f"hour{hour}__{scope}__{direction}",
                    positions, controlled, "stress", direction,
                )

    report = pd.DataFrame(results)
    assert len(report) == 48
    clean_summary = pd.DataFrame([
        {
            "partition": "calibration_threshold_half",
            "windows": len(calibration_scores),
            "alarm_fraction": float(
                (calibration_scores > threshold).mean()
            ),
        },
        {
            "partition": "development",
            "windows": len(dev_scores),
            "alarm_fraction": float((dev_scores > threshold).mean()),
        },
    ])

    # Join exact scenario counterparts from the original detector.
    old_probes = pd.read_csv(
        PILOTS / "wadi_probe_suite_v1/summary.csv"
    )
    old_controls = pd.read_csv(
        PILOTS / "wadi_detector_positive_controls_v1/summary.csv"
    )
    old_probes = old_probes.rename(
        columns={"alarm_fraction": "baseline_alarm_fraction"}
    )
    old_controls = old_controls.rename(
        columns={"control_alarm_fraction": "baseline_alarm_fraction"}
    )
    comparison = pd.concat([
        old_probes[[
            "scenario", "baseline_alarm_fraction", "additional_alarm_windows"
        ]],
        old_controls[[
            "scenario", "baseline_alarm_fraction", "additional_alarm_windows"
        ]],
    ]).rename(columns={
        "additional_alarm_windows": "baseline_additional_alarm_windows"
    })
    report = report.merge(comparison, on="scenario", validate="one_to_one")

    report.to_csv(WORK / "summary.csv", index=False)
    clean_summary.to_csv(WORK / "clean_summary.csv", index=False)
    pd.DataFrame(fit_records).to_csv(
        WORK / "model_coverage.csv", index=False
    )
    pd.DataFrame(normalization_rows).to_csv(
        WORK / "score_normalization.csv", index=False
    )
    pd.concat(paired, ignore_index=True).to_parquet(
        WORK / "paired_intervention_scores.parquet",
        index=False, compression="zstd",
    )
    joblib.dump({
        "models": models,
        "normalization": normalization,
        "threshold": threshold,
        "supported_channels": supported,
        "unsupported_channels": unsupported,
    }, WORK / "ensemble.joblib")

    (WORK / "configuration.json").write_text(json.dumps({
        "status": "development-only channel-wise detector comparison",
        "training": "detector_fit; 60-s windows, stride 10, first end 59",
        "features": ["mean", "std_ddof0", "last", "last_minus_first"],
        "trees_per_channel": 200,
        "max_samples": 256,
        "seed": 42,
        "score_normalization": "first calibration half median and IQR",
        "score_scale_floor": SCORE_SCALE_FLOOR,
        "aggregation": "maximum standardized channel score",
        "threshold_source": "second calibration half; p99 higher",
        "threshold": threshold,
        "alarm_comparison": "strictly greater than threshold",
        "unsupported_channels": unsupported,
        "missingness_policy": (
            "Fit and normalize on observed windows per channel; "
            "threshold calibration requires all supported channels observed. "
            "Score filled development windows and retain coverage flags."
        ),
        "final_tests_read": False,
        "adaptation_performed": False,
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": [
            "Exploratory detector redesign informed by development results",
            "Different calibration protocol from original global detector",
            "Constant channels unsupported by this detector",
            "Channel models omit cross-channel dependencies",
            "Isolation Forest scores can still saturate outside training support",
            "Synthetic controls do not establish physical attack detection",
        ],
    }, indent=2) + "\n")

    WORK.rename(FINAL)
    print("\nCHANNEL-WISE DETECTOR")
    print(f"Supported channels: {len(supported)}")
    print(f"Unsupported channels: {len(unsupported)}")
    print(f"Threshold: {threshold:.8f}")
    print("\nCLEAN SUMMARY")
    print(clean_summary.to_string(index=False))
    print("\nINTERVENTION COMPARISON")
    print(report.to_string(index=False))
    print(f"\nSaved: {FINAL}")
    print("Final tests not read; previous models and results unchanged.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
