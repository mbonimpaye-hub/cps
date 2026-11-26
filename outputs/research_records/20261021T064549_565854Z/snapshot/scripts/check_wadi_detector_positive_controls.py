from pathlib import Path
import json
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
PILOTS = ROOT / "outputs/pilots"
FINAL = PILOTS / "wadi_detector_positive_controls_v1"

if FINAL.exists():
    raise SystemExit(f"Already exists: {FINAL}")

WORK = Path(tempfile.mkdtemp(prefix="positive_controls_", dir=PILOTS))

try:
    parameters = pd.read_csv(
        ROOT / "configs/wadi/scaling_v2/scaler_parameters.csv"
    ).set_index("channel")
    channels = parameters.index.tolist()
    schema = pd.read_csv(
        ROOT / "configs/wadi/channel_types_provisional.csv"
    )
    numeric = set(schema.loc[
        schema["provisional_role"].eq("numeric_candidate"), "channel"
    ])
    variable_numeric = [
        c for c in channels
        if c in numeric
        and parameters.loc[c, "training_max"]
            > parameters.loc[c, "training_min"]
    ]
    original_targets = json.loads(
        (PILOTS / "wadi_probe_suite_v1/configuration.json").read_text()
    )["targets"]
    scopes = {
        "six_channels": original_targets,
        "variable_numeric_channels": variable_numeric,
    }

    baseline = PILOTS / "wadi_static_iforest_v2"
    model = joblib.load(baseline / "model.joblib")
    threshold = float(json.loads(
        (baseline / "configuration.json").read_text()
    )["threshold"])

    frame = pd.read_parquet(
        ROOT / "data/processed/wadi/partitioned_filled/development.parquet",
        columns=["timestamp"] + channels,
    )
    times = pd.DatetimeIndex(frame["timestamp"])
    raw = frame[channels].to_numpy(dtype=float)
    centres = parameters["median"].to_numpy(dtype=float)
    scales = parameters["scale"].to_numpy(dtype=float)

    saved = pd.read_parquet(
        PILOTS / "wadi_threshold_adaptation_v2/predictions.parquet"
    )
    saved = saved.loc[saved["policy"].eq("static")].set_index("timestamp")
    ends_all = times.get_indexer(pd.DatetimeIndex(saved.index))
    assert (ends_all >= 59).all()
    assert (np.diff(ends_all) == 10).all()

    def features(block):
        return np.concatenate([
            block.mean(axis=0),
            block.std(axis=0, ddof=0),
            block[-1],
            block[-1] - block[0],
        ])

    rows, paired = [], []
    for hour in (8, 24, 40):
        start_time = times[0] + pd.Timedelta(hours=hour)
        stop_time = start_time + pd.Timedelta(hours=1)
        eligible = (
            (times[ends_all - 59] >= start_time)
            & (times[ends_all] < stop_time)
        )
        ends = ends_all[eligible]
        timestamps = times[ends]
        assert len(ends) > 0

        clean_features = np.vstack([
            features((raw[end - 59:end + 1] - centres) / scales)
            for end in ends
        ])
        clean_scores = -model.score_samples(clean_features)
        np.testing.assert_allclose(
            clean_scores,
            saved.loc[timestamps, "score"].to_numpy(),
            rtol=0, atol=1e-12,
        )
        clean_alarms = clean_scores > threshold

        for scope, targets in scopes.items():
            js = [channels.index(c) for c in targets]
            low = parameters.loc[targets, "training_min"].to_numpy()
            high = parameters.loc[targets, "training_max"].to_numpy()
            span = high - low

            for direction in ("above", "below"):
                scenario = f"hour{hour}__{scope}__{direction}"
                print(f"Scoring {scenario}", flush=True)
                altered_features = []
                for end in ends:
                    block = raw[end - 59:end + 1].copy()
                    original = block[:, js]

                    # Shift every targeted value by one training range
                    # or farther, ensuring it lies outside that envelope.
                    if direction == "above":
                        block[:, js] = np.maximum(original, high) + span
                    else:
                        block[:, js] = np.minimum(original, low) - span

                    altered_features.append(
                        features((block - centres) / scales)
                    )

                matrix = np.vstack(altered_features)
                assert np.isfinite(matrix).all()
                scores = -model.score_samples(matrix)
                alarms = scores > threshold
                additional = alarms & ~clean_alarms

                rows.append({
                    "scenario": scenario,
                    "controlled_channels": len(targets),
                    "windows": len(ends),
                    "clean_alarm_fraction": float(clean_alarms.mean()),
                    "control_alarm_fraction": float(alarms.mean()),
                    "additional_alarm_windows": int(additional.sum()),
                    "suppressed_alarm_windows": int(
                        (clean_alarms & ~alarms).sum()
                    ),
                    "mean_score_change": float(
                        (scores - clean_scores).mean()
                    ),
                })
                paired.append(pd.DataFrame({
                    "scenario": scenario,
                    "timestamp": timestamps,
                    "clean_score": clean_scores,
                    "control_score": scores,
                    "clean_alarm": clean_alarms,
                    "control_alarm": alarms,
                }))

    report = pd.DataFrame(rows)
    assert len(report) == 12
    report.to_csv(WORK / "summary.csv", index=False)
    pd.concat(paired, ignore_index=True).to_parquet(
        WORK / "paired_scores.parquet", index=False, compression="zstd"
    )
    (WORK / "configuration.json").write_text(json.dumps({
        "purpose": "fixed-detector numerical positive controls",
        "development_hours": [8, 24, 40],
        "duration_hours": 1,
        "scopes": scopes,
        "directions": ["above", "below"],
        "construction": (
            "Above: max(original, training_max) + training_range; "
            "below: min(original, training_min) - training_range"
        ),
        "threshold": threshold,
        "clean_scores_reproduced": True,
        "model_or_threshold_changed": False,
        "physical_feasibility_claimed": False,
        "stealth_constraints_claimed": False,
        "benign_operational_change_claimed": False,
        "final_tests_read": False,
        "limitations": (
            "Strong numerical controls only; broad manipulation scope "
            "is a diagnostic and does not validate the threat model."
        ),
    }, indent=2) + "\n")

    WORK.rename(FINAL)
    print("\nDETECTOR POSITIVE-CONTROL SUMMARY")
    print(report.to_string(index=False))
    print(f"\nSaved: {FINAL}")
    print("Detector and threshold unchanged; final tests not read.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
