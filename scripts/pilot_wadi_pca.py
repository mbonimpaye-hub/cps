from pathlib import Path
import json
import shutil
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT = Path.home() / "AdaptationGovernance"
PILOTS = ROOT / "outputs/pilots"
SOURCE = ROOT / "data/processed/wadi/partitioned_scaled_v2"
FINAL = PILOTS / "wadi_pca_v1"

if FINAL.exists():
    raise SystemExit(f"Already exists: {FINAL}")
WORK = Path(tempfile.mkdtemp(prefix="pca_", dir=PILOTS))
started = time.perf_counter()

try:
    parameters = pd.read_csv(
        ROOT / "configs/wadi/scaling_v2/scaler_parameters.csv"
    ).set_index("channel")
    channels = parameters.index.tolist()
    d = len(channels)
    names = [
        f"{stat}__{channel}"
        for stat in ("mean", "std", "last", "net_change")
        for channel in channels
    ]

    def features(values, ends):
        result = np.empty((len(ends), 4 * d), dtype=float)
        for i, end in enumerate(ends):
            block = values[end - 59:end + 1]
            result[i] = np.concatenate([
                block.mean(axis=0),
                block.std(axis=0, ddof=0),
                block[-1],
                block[-1] - block[0],
            ])
        assert np.isfinite(result).all()
        return result

    def observed(frame, ends):
        missing = frame[
            [f"missing__{c}" for c in channels]
        ].to_numpy(dtype=bool).any(axis=1)
        cumulative = np.r_[0, np.cumsum(missing, dtype=np.int64)]
        return cumulative[ends + 1] == cumulative[ends - 59]

    print("Building detector_fit features ...", flush=True)
    frame = pd.read_parquet(SOURCE / "detector_fit.parquet")
    ends = np.arange(59, len(frame), 10)
    train = features(frame[channels].to_numpy(dtype=float), ends)
    train = train[observed(frame, ends)]
    training_windows = len(train)
    del frame

    # Feature normalization is fitted only on detector_fit.
    centre = train.mean(axis=0)
    feature_std = train.std(axis=0, ddof=0)
    feature_range = np.ptp(train, axis=0)
    constant = feature_range == 0
    feature_scale = np.maximum(feature_std, 0.001 * feature_range)
    feature_scale[constant] = 1.0
    assert (feature_scale > 0).all()
    normalized = (train - centre) / feature_scale

    print("Fitting PCA: fixed 95% retained variance ...", flush=True)
    pca = PCA(n_components=0.95, svd_solver="full")
    pca.fit(normalized)
    residual = normalized - pca.inverse_transform(
        pca.transform(normalized)
    )

    # A numerical regularizer in normalized feature units.
    # It is not a physical sensor tolerance.
    residual_std = residual.std(axis=0, ddof=0)
    residual_scale = np.maximum(residual_std, 0.01)
    del train, normalized, residual

    def score(matrix):
        normalized = (matrix - centre) / feature_scale
        error = normalized - pca.inverse_transform(
            pca.transform(normalized)
        )
        squared = (error / residual_scale) ** 2
        assert np.isfinite(squared).all()
        top_five = np.partition(squared, -5, axis=1)[:, -5:]
        return top_five.mean(axis=1), squared.argmax(axis=1)

    print("Calibrating on second calibration half ...", flush=True)
    frame = pd.read_parquet(SOURCE / "calibration.parquet")
    frame = frame.iloc[len(frame) // 2:].reset_index(drop=True)
    ends = np.arange(64, len(frame), 10)
    calibration_features = features(
        frame[channels].to_numpy(dtype=float), ends
    )
    calibration_observed = observed(frame, ends)
    calibration_scores, calibration_top = score(calibration_features)
    threshold = float(np.quantile(
        calibration_scores[calibration_observed],
        0.99, method="higher",
    ))

    # Matched-calibration comparator for the existing global IF.
    global_if = joblib.load(
        PILOTS / "wadi_static_iforest_v2/model.joblib"
    )
    global_calibration_scores = -global_if.score_samples(
        calibration_features
    )
    global_threshold = float(np.quantile(
        global_calibration_scores[calibration_observed],
        0.99, method="higher",
    ))
    pd.DataFrame({
        "timestamp": frame["timestamp"].iloc[ends].to_numpy(),
        "pca_score": calibration_scores,
        "pca_alarm": calibration_scores > threshold,
        "global_if_score": global_calibration_scores,
        "global_if_alarm": global_calibration_scores > global_threshold,
        "originally_observed": calibration_observed,
    }).to_parquet(WORK / "calibration_scores.parquet", index=False)
    del frame, calibration_features

    print("Scoring clean development ...", flush=True)
    frame = pd.read_parquet(SOURCE / "development.parquet")
    times = pd.DatetimeIndex(frame["timestamp"])
    dev_ends = np.arange(64, len(frame), 10)
    dev_times = times[dev_ends]
    dev_observed = observed(frame, dev_ends)
    dev_features = features(
        frame[channels].to_numpy(dtype=float), dev_ends
    )
    dev_scores, dev_top = score(dev_features)
    global_dev_scores = -global_if.score_samples(dev_features)
    del frame

    pd.DataFrame({
        "timestamp": dev_times,
        "anomaly_score": dev_scores,
        "alarm": dev_scores > threshold,
        "largest_residual_feature": np.asarray(names)[dev_top],
        "originally_observed": dev_observed,
        "global_if_score": global_dev_scores,
        "global_if_alarm": global_dev_scores > global_threshold,
    }).to_parquet(
        WORK / "development_scores.parquet",
        index=False, compression="zstd",
    )

    raw = pd.read_parquet(
        ROOT / "data/processed/wadi/partitioned_filled/development.parquet",
        columns=channels,
    )[channels].to_numpy(dtype=float)

    reports, paired = [], []

    def evaluate(scenario, family, selected, targets, direction, fraction=None):
        ends = dev_ends[selected]
        altered_features = dev_features[selected].copy()

        for target in targets:
            j = channels.index(target)
            block = raw[ends[:, None] - 59 + np.arange(60), j]
            low = float(parameters.loc[target, "training_min"])
            high = float(parameters.loc[target, "training_max"])
            span = high - low

            if family == "bounded":
                if direction == "above":
                    delta = np.minimum(
                        fraction * span, np.maximum(high - block, 0)
                    )
                else:
                    delta = -np.minimum(
                        fraction * span, np.maximum(block - low, 0)
                    )
                block = block + delta
            elif direction == "above":
                block = np.maximum(block, high) + span
            else:
                block = np.minimum(block, low) - span

            block = (
                block - float(parameters.loc[target, "median"])
            ) / float(parameters.loc[target, "scale"])
            altered_features[:, [j, d+j, 2*d+j, 3*d+j]] = (
                np.column_stack([
                    block.mean(axis=1),
                    block.std(axis=1, ddof=0),
                    block[:, -1],
                    block[:, -1] - block[:, 0],
                ])
            )

        scores, top = score(altered_features)
        global_scores = -global_if.score_samples(altered_features)
        for detector, clean_scores, changed_scores, limit in [
            ("pca", dev_scores[selected], scores, threshold),
            ("global_if_matched_calibration",
             global_dev_scores[selected], global_scores, global_threshold),
        ]:
            clean_alarm = clean_scores > limit
            altered_alarm = changed_scores > limit
            reports.append({
                "scenario": scenario, "family": family,
                "detector": detector, "controlled_channels": len(targets),
                "windows": len(ends),
                "clean_alarm_fraction": float(clean_alarm.mean()),
                "altered_alarm_fraction": float(altered_alarm.mean()),
                "additional_alarm_windows": int(
                    (altered_alarm & ~clean_alarm).sum()
                ),
                "suppressed_alarm_windows": int(
                    (~altered_alarm & clean_alarm).sum()
                ),
            })
        paired.append(pd.DataFrame({
            "scenario": scenario, "timestamp": dev_times[selected],
            "pca_clean_score": dev_scores[selected],
            "pca_altered_score": scores,
            "global_if_clean_score": global_dev_scores[selected],
            "global_if_altered_score": global_scores,
            "largest_residual_feature": np.asarray(names)[top],
        }))

    suite = json.loads(
        (PILOTS / "wadi_probe_suite_v1/configuration.json").read_text()
    )
    previous = pd.read_parquet(
        PILOTS / "wadi_intervention_static_scores_v1/clean_scores.parquet"
    )
    probe_times = pd.DatetimeIndex(previous.loc[
        previous["pure_probe_window"], "timestamp"
    ])
    probe_positions = dev_times.get_indexer(probe_times)
    assert (probe_positions >= 0).all()

    print("Evaluating all 36 bounded probes ...", flush=True)
    for target in suite["targets"]:
        for direction in ("below", "above"):
            for fraction in (0.10, 0.25, 0.50):
                sign = "positive" if direction == "above" else "negative"
                evaluate(
                    f"{target}__{sign}__{fraction:.2f}",
                    "bounded", probe_positions, [target],
                    direction, fraction,
                )

    stress = json.loads(
        (PILOTS / "wadi_detector_positive_controls_v1/configuration.json")
        .read_text()
    )
    print("Evaluating all 12 numerical stress controls ...", flush=True)
    for hour in (8, 24, 40):
        start = times[0] + pd.Timedelta(hours=hour)
        stop = start + pd.Timedelta(hours=1)
        selected = np.flatnonzero(
            (times[dev_ends - 59] >= start)
            & (times[dev_ends] < stop)
        )
        for scope, targets in stress["scopes"].items():
            for direction in ("above", "below"):
                evaluate(
                    f"hour{hour}__{scope}__{direction}",
                    "stress", selected, targets, direction,
                )

    clean_summary = pd.DataFrame([
        {
            "detector": detector,
            "calibration_alarm_fraction": float((cal > limit).mean()),
            "development_alarm_fraction": float((dev > limit).mean()),
            "threshold": limit,
        }
        for detector, cal, dev, limit in [
            ("pca", calibration_scores, dev_scores, threshold),
            ("global_if_matched_calibration",
             global_calibration_scores, global_dev_scores, global_threshold),
        ]
    ])
    report = pd.DataFrame(reports)
    assert len(report) == 96

    clean_summary.to_csv(WORK / "clean_summary.csv", index=False)
    report.to_csv(WORK / "summary.csv", index=False)
    pd.concat(paired, ignore_index=True).to_parquet(
        WORK / "paired_scores.parquet", index=False, compression="zstd"
    )
    pd.DataFrame({
        "feature": names, "centre": centre,
        "feature_scale": feature_scale,
        "constant_in_training": constant,
        "training_residual_std": residual_std,
        "residual_scale": residual_scale,
        "residual_floor_applied": residual_std < 0.01,
    }).to_csv(WORK / "feature_parameters.csv", index=False)
    joblib.dump({
        "pca": pca, "centre": centre, "feature_scale": feature_scale,
        "residual_scale": residual_scale, "threshold": threshold,
        "channels": channels, "feature_names": names,
    }, WORK / "model.joblib")

    (WORK / "configuration.json").write_text(json.dumps({
        "status": "exploratory development PCA baseline",
        "training_partition": "detector_fit",
        "training_windows": training_windows,
        "retained_variance_target": 0.95,
        "components": int(pca.n_components_),
        "retained_variance_actual": float(
            pca.explained_variance_ratio_.sum()
        ),
        "feature_scale": "max(training_std, 0.001 * training_range)",
        "constant_feature_scale": 1.0,
        "residual_scale": "max(training_residual_std, 0.01)",
        "score": "mean of five largest squared normalized residuals",
        "threshold_source": "second calibration half; observed windows; p99 higher",
        "threshold": threshold,
        "global_if_matched_threshold": global_threshold,
        "final_tests_read": False,
        "adaptation_performed": False,
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": [
            "Development-informed detector-family comparison",
            "Normalization floors are numerical choices, not physical tolerances",
            "Low reconstruction error does not establish telemetry integrity",
            "Synthetic intervention results do not validate physical feasibility",
        ],
    }, indent=2) + "\n")

    WORK.rename(FINAL)
    print("\nPCA BASELINE")
    print(f"Components retained: {pca.n_components_} of {4*d}")
    print(f"Residual scales floored: {int((residual_std < 0.01).sum())}")
    print("\nCLEAN SUMMARY")
    print(clean_summary.to_string(index=False))
    print("\nINTERVENTION COMPARISON")
    print(report.to_string(index=False))
    print(f"\nSaved: {FINAL}")
    print("Previous results unchanged; final tests not read.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
