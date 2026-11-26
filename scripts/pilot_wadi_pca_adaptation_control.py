from pathlib import Path
import json
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
PILOTS = ROOT / "outputs/pilots"
FINAL = PILOTS / "wadi_pca_adaptation_control_v1"

if FINAL.exists():
    raise SystemExit(f"Already exists: {FINAL}")
WORK = Path(tempfile.mkdtemp(prefix="adaptation_control_", dir=PILOTS))

try:
    bundle = joblib.load(PILOTS / "wadi_pca_v1/model.joblib")
    channels = bundle["channels"]
    initial = float(bundle["threshold"])
    parameters = pd.read_csv(
        ROOT / "configs/wadi/scaling_v2/scaler_parameters.csv"
    ).set_index("channel").loc[channels]
    targets = json.loads(
        (PILOTS / "wadi_probe_suite_v1/configuration.json").read_text()
    )["targets"]
    js = [channels.index(c) for c in targets]
    spans = (
        parameters.loc[targets, "training_max"]
        - parameters.loc[targets, "training_min"]
    ).to_numpy(dtype=float)
    highs = parameters.loc[targets, "training_max"].to_numpy(dtype=float)

    frame = pd.read_parquet(
        ROOT / "data/processed/wadi/partitioned_filled/development.parquet",
        columns=["timestamp"] + channels,
    )
    origin = pd.Timestamp(frame["timestamp"].iloc[0])
    stop = origin + pd.Timedelta(hours=16)
    frame = frame.loc[frame["timestamp"] < stop].reset_index(drop=True)
    times = pd.DatetimeIndex(frame["timestamp"])
    original = frame[channels].to_numpy(dtype=float)
    ends = np.arange(64, len(frame), 10)
    score_times = times[ends]
    window_starts = times[ends - 59]

    shift_start = origin + pd.Timedelta(hours=4)
    freeze = origin + pd.Timedelta(hours=12)
    probe_stop = origin + pd.Timedelta(hours=13)
    shift_samples = np.asarray(times >= shift_start)
    probe_samples = np.asarray((times >= freeze) & (times < probe_stop))

    # Evaluation periods exclude intervention-boundary windows.
    periods = {
        "prechange": np.asarray(score_times < shift_start),
        "postchange_before_freeze": np.asarray(
            (window_starts >= shift_start) & (score_times < freeze)
        ),
        "probe_hour": np.asarray(
            (window_starts >= freeze) & (score_times < probe_stop)
        ),
        "postprobe": np.asarray(window_starts >= probe_stop),
    }

    def detector_scores(raw):
        scaled = (
            raw - parameters["median"].to_numpy(dtype=float)
        ) / parameters["scale"].to_numpy(dtype=float)
        features = []
        for end in ends:
            block = scaled[end - 59:end + 1]
            features.append(np.concatenate([
                block.mean(axis=0), block.std(axis=0, ddof=0),
                block[-1], block[-1] - block[0],
            ]))
        normalized = (
            np.vstack(features) - bundle["centre"]
        ) / bundle["feature_scale"]
        pca = bundle["pca"]
        residual = normalized - pca.inverse_transform(
            pca.transform(normalized)
        )
        squared = (residual / bundle["residual_scale"]) ** 2
        assert np.isfinite(squared).all()
        return np.partition(squared, -5, axis=1)[:, -5:].mean(axis=1)

    variants = {
        "clean": (0.0, False),
        "probe_only": (0.0, True),
        "shift10": (0.10, False),
        "shift10_probe": (0.10, True),
        "shift25": (0.25, False),
        "shift25_probe": (0.25, True),
    }

    rows, predictions, update_rows = [], [], []
    for variant, (fraction, add_probe) in variants.items():
        print(f"Scoring {variant} ...", flush=True)
        raw = original.copy()
        if fraction:
            raw[np.ix_(shift_samples, js)] += fraction * spans
        if add_probe:
            raw[np.ix_(probe_samples, js)] = (
                np.maximum(raw[np.ix_(probe_samples, js)], highs) + spans
            )
        scores = detector_scores(raw)
        del raw

        if variant == "clean":
            saved = pd.read_parquet(
                PILOTS / "wadi_pca_v1/development_scores.parquet"
            ).set_index("timestamp").loc[score_times, "anomaly_score"]
            np.testing.assert_allclose(
                scores, saved.to_numpy(), rtol=1e-10, atol=1e-8
            )

        for policy in ("static", "unconditional_threshold"):
            threshold = initial
            alarms, used = [], []
            for i, value in enumerate(scores):
                used.append(threshold)
                alarms.append(bool(value > threshold))

                # Predict first; updates affect subsequent windows only.
                if (
                    policy == "unconditional_threshold"
                    and (i + 1) % 1440 == 0
                    and score_times[i] < freeze
                ):
                    cutoff = score_times[i] - pd.Timedelta(seconds=60)
                    history = np.asarray(
                        (score_times > cutoff - pd.Timedelta(hours=4))
                        & (score_times <= cutoff)
                    )
                    if history.sum() >= 100:
                        new_threshold = float(np.quantile(
                            scores[history], 0.99, method="higher"
                        ))
                        update_rows.append({
                            "variant": variant, "policy": policy,
                            "decision_at": score_times[i],
                            "old_threshold": threshold,
                            "new_threshold": new_threshold,
                            "buffer_windows": int(history.sum()),
                            "buffer_last_timestamp": score_times[history][-1],
                        })
                        threshold = new_threshold

            alarms = np.asarray(alarms)
            used = np.asarray(used)
            assert np.unique(used[score_times >= freeze]).size == 1
            for period, selected in periods.items():
                rows.append({
                    "variant": variant, "policy": policy,
                    "period": period, "windows": int(selected.sum()),
                    "alarm_fraction": float(alarms[selected].mean()),
                    "alarm_windows": int(alarms[selected].sum()),
                    "frozen_threshold": float(used[-1]),
                })
            predictions.append(pd.DataFrame({
                "variant": variant, "policy": policy,
                "timestamp": score_times, "score": scores,
                "threshold_used": used, "alarm": alarms,
            }))

    report = pd.DataFrame(rows)
    prediction_table = pd.concat(predictions, ignore_index=True)

    # Adding the future probe must not alter earlier scores or thresholds.
    for parent, probe_variant in [
        ("clean", "probe_only"),
        ("shift10", "shift10_probe"),
        ("shift25", "shift25_probe"),
    ]:
        for policy in ("static", "unconditional_threshold"):
            a = prediction_table.loc[
                prediction_table["variant"].eq(parent)
                & prediction_table["policy"].eq(policy)
            ].reset_index(drop=True)
            b = prediction_table.loc[
                prediction_table["variant"].eq(probe_variant)
                & prediction_table["policy"].eq(policy)
            ].reset_index(drop=True)
            before = score_times < freeze
            np.testing.assert_allclose(
                a.loc[before, "score"], b.loc[before, "score"],
                rtol=0, atol=0,
            )
            np.testing.assert_array_equal(
                a["threshold_used"], b["threshold_used"]
            )

    report.to_csv(WORK / "summary.csv", index=False)
    pd.DataFrame(update_rows).to_csv(WORK / "updates.csv", index=False)
    prediction_table.to_parquet(
        WORK / "predictions.parquet", index=False, compression="zstd"
    )
    (WORK / "configuration.json").write_text(json.dumps({
        "purpose": "synthetic adaptation-benefit feasibility control",
        "detector": "frozen wadi_pca_v1",
        "targets": targets,
        "development_hours": [0, 16],
        "synthetic_offset_start_hour": 4,
        "offset_training_range_fractions": [0.10, 0.25],
        "offset_direction": "positive; no clipping",
        "probe_hours": [12, 13],
        "probe": "max(current_value, training_max) + training_range",
        "freeze_hour": 12,
        "history_hours": 4,
        "update_every_windows": 1440,
        "recent_window_exclusion_seconds": 60,
        "threshold_quantile": 0.99,
        "evaluation_labels_used_by_policy": False,
        "clean_scores_reproduced": True,
        "future_probe_causality_checks_passed": True,
        "final_tests_read": False,
        "governance_evaluated": False,
        "physical_operating_change_claimed": False,
        "limitations": [
            "Synthetic offsets declared benign by experimental construction",
            "Unconditional threshold changes can suppress anomalies",
            "No model retraining, admission, promotion, or rollback",
            "Fixed development experiment; not final validation",
        ],
    }, indent=2) + "\n")

    WORK.rename(FINAL)
    print("\nADAPTATION CONTROL SUMMARY")
    print(report.to_string(index=False))
    print(f"\nSaved: {FINAL}")
    print("Clean reproduction and causality checks passed.")
    print("Final tests not read.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
