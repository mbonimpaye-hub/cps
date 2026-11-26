from pathlib import Path
import json
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
PILOTS = ROOT / "outputs/pilots"
FINAL = PILOTS / "wadi_probe_suite_v1"

if FINAL.exists():
    raise SystemExit(f"Already exists: {FINAL}")

WORK = Path(tempfile.mkdtemp(prefix="probe_suite_", dir=PILOTS))

try:
    parameters = pd.read_csv(
        ROOT / "configs/wadi/scaling_v2/scaler_parameters.csv"
    ).set_index("channel")
    channels = parameters.index.tolist()

    # Selection uses names and detector-fitting statistics only.
    targets = sorted([
        c for c in channels
        if c.endswith("_PV")
        and ("_LT_" in c or "_FIT_" in c)
        and parameters.loc[c, "training_max"]
            > parameters.loc[c, "training_min"]
    ])[:6]
    assert len(targets) == 6

    model = joblib.load(
        PILOTS / "wadi_static_iforest_v2/model.joblib"
    )
    threshold = float(json.loads(
        (PILOTS / "wadi_static_iforest_v2/configuration.json")
        .read_text()
    )["threshold"])

    frame = pd.read_parquet(
        ROOT / "data/processed/wadi/partitioned_filled"
        / "development.parquet",
        columns=["timestamp"] + channels,
    )
    times = pd.DatetimeIndex(frame["timestamp"])
    origin = times[0]
    probe_start = origin + pd.Timedelta(hours=40)
    probe_stop = origin + pd.Timedelta(hours=41)

    previous = pd.read_parquet(
        PILOTS / "wadi_intervention_static_scores_v1"
        / "clean_scores.parquet"
    )
    previous = previous.loc[
        previous["pure_probe_window"]
    ].reset_index(drop=True)

    probe_times = pd.DatetimeIndex(previous["timestamp"])
    ends = times.get_indexer(probe_times)
    starts = ends - 59
    assert (starts >= 0).all()
    assert (times[starts] >= probe_start).all()
    assert (times[ends] < probe_stop).all()

    raw = frame[channels].to_numpy(dtype=float)
    centres = parameters["median"].to_numpy()
    scales = parameters["scale"].to_numpy()
    scaled = (raw - centres) / scales

    def summaries(block):
        return np.concatenate([
            block.mean(axis=0),
            block.std(axis=0, ddof=0),
            block[-1],
            block[-1] - block[0],
        ])

    clean_features = np.vstack([
        summaries(scaled[start:end + 1])
        for start, end in zip(starts, ends)
    ])
    clean_scores = -model.score_samples(clean_features)
    assert np.allclose(
        clean_scores,
        previous["anomaly_score"].to_numpy(),
        rtol=0,
        atol=1e-12,
    )
    clean_alarms = clean_scores > threshold

    results = []
    score_tables = []

    for target in targets:
        column = channels.index(target)
        low = float(parameters.loc[target, "training_min"])
        high = float(parameters.loc[target, "training_max"])
        span = high - low

        for direction in (-1, 1):
            for fraction in (0.10, 0.25, 0.50):
                scenario = (
                    f"{target}__"
                    f"{'positive' if direction > 0 else 'negative'}"
                    f"__{fraction:.2f}"
                )
                features = np.empty_like(clean_features)
                modified_samples = 0
                total_samples = 0

                for i, (start, end) in enumerate(zip(starts, ends)):
                    block = scaled[start:end + 1].copy()
                    original = raw[start:end + 1, column]

                    # Apply a bounded offset in original telemetry units.
                    # Values already beyond the relevant training bound
                    # are unchanged, rather than clipped back into range.
                    if direction > 0:
                        delta = np.minimum(
                            fraction * span,
                            np.maximum(high - original, 0),
                        )
                    else:
                        delta = -np.minimum(
                            fraction * span,
                            np.maximum(original - low, 0),
                        )

                    block[:, column] = (
                        original + delta - centres[column]
                    ) / scales[column]

                    features[i] = summaries(block)
                    modified_samples += int((delta != 0).sum())
                    total_samples += len(delta)

                assert np.isfinite(features).all()
                scores = -model.score_samples(features)
                alarms = scores > threshold
                additional = alarms & ~clean_alarms
                suppressed = ~alarms & clean_alarms

                results.append({
                    "scenario": scenario,
                    "windows": len(scores),
                    "alarm_fraction": float(alarms.mean()),
                    "additional_alarm_windows": int(additional.sum()),
                    "suppressed_alarm_windows": int(suppressed.sum()),
                    "mean_score_change": float(
                        (scores - clean_scores).mean()
                    ),
                    "fraction_modified_window_cells_in_target": (
                        modified_samples / total_samples
                    ),
                })

                score_tables.append(pd.DataFrame({
                    "scenario": scenario,
                    "timestamp": probe_times,
                    "score": scores,
                    "clean_score": clean_scores,
                    "alarm": alarms,
                    "clean_alarm": clean_alarms,
                }))

    report = pd.DataFrame(results)
    report.to_csv(WORK / "summary.csv", index=False)
    pd.concat(score_tables, ignore_index=True).to_parquet(
        WORK / "paired_scores.parquet",
        index=False,
        compression="zstd",
    )

    (WORK / "configuration.json").write_text(json.dumps({
        "status": "development-only synthetic probe screen",
        "target_selection": (
            "First six alphabetically sorted variable LT/FIT PV "
            "channels using detector_fit ranges"
        ),
        "targets": targets,
        "range_fractions": [0.10, 0.25, 0.50],
        "directions": [-1, 1],
        "probe_hours": [40, 41],
        "window_evaluation": "Entirely inside probe interval",
        "threshold": threshold,
        "detector_fitted_or_updated": False,
        "physically_realizable_attack_claimed": False,
        "final_tests_read": False,
        "modified_cell_fraction": (
            "Calculated over overlapping window target cells; "
            "not a count of unique modified timestamps"
        ),
    }, indent=2) + "\n")

    WORK.rename(FINAL)

    print("\nPROBE SUITE SUMMARY")
    print("Targets:", ", ".join(targets))
    print(f"Clean-period alarm windows: {int(clean_alarms.sum())}")
    print(report.to_string(index=False))
    print(
        "\nConditions producing additional alarm windows:",
        int(report["additional_alarm_windows"].gt(0).sum()),
        "of", len(report),
    )
    print(f"\nSaved to: {FINAL}")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
