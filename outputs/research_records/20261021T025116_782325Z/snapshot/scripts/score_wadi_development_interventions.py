from pathlib import Path
import json
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
INPUT = ROOT / "data/processed/wadi/development_interventions_v1"
PILOTS = ROOT / "outputs/pilots"
FINAL = PILOTS / "wadi_intervention_static_scores_v1"

if FINAL.exists():
    raise SystemExit(f"Already exists: {FINAL}")

WORK = Path(tempfile.mkdtemp(prefix="probe_scoring_", dir=PILOTS))

try:
    model = joblib.load(
        PILOTS / "wadi_static_iforest_v2/model.joblib"
    )
    baseline_config = json.loads(
        (PILOTS / "wadi_static_iforest_v2/configuration.json")
        .read_text()
    )
    threshold = float(baseline_config["threshold"])

    parameters = pd.read_csv(
        ROOT / "configs/wadi/scaling_v2/scaler_parameters.csv"
    ).set_index("channel")

    channels = parameters.index.tolist()
    centres = parameters["median"].to_numpy()
    scales = parameters["scale"].to_numpy()

    window_times = pd.DatetimeIndex(pd.read_parquet(
        PILOTS / "wadi_combined_context_v1"
        / "development_decisions.parquet",
        columns=["timestamp"],
    )["timestamp"])

    summaries = []
    probe_scores = {}
    clean_probe_scores = None

    variants = [
        "clean",
        "probe_only",
        "poison_10_probe",
        "poison_25_probe",
    ]

    for variant in variants:
        print(f"Scoring {variant} ...", flush=True)

        frame = pd.read_parquet(
            INPUT / variant / "telemetry_unscaled.parquet",
            columns=["timestamp"] + channels,
        )
        times = pd.DatetimeIndex(frame["timestamp"])
        assert times.is_unique
        assert times.is_monotonic_increasing

        ends = times.get_indexer(window_times)
        assert (ends >= 59).all()
        starts = ends - 59

        values = frame[channels].to_numpy(dtype=float)
        values = (values - centres) / scales
        assert np.isfinite(values).all()

        features = np.empty(
            (len(ends), 4 * len(channels)),
            dtype=float,
        )
        for i, end in enumerate(ends):
            block = values[end - 59:end + 1]
            features[i] = np.concatenate([
                block.mean(axis=0),
                block.std(axis=0, ddof=0),
                block[-1],
                block[-1] - block[0],
            ])

        assert np.isfinite(features).all()
        scores = -model.score_samples(features)
        assert np.isfinite(scores).all()

        origin = times[0]
        probe_start = origin + pd.Timedelta(hours=40)
        probe_stop = origin + pd.Timedelta(hours=41)

        # Only windows entirely inside the scheduled probe interval.
        pure_probe = (
            (times[starts] >= probe_start)
            & (times[ends] < probe_stop)
        )
        assert pure_probe.any()

        alarms = scores > threshold
        selected = scores[pure_probe]

        if variant == "clean":
            clean_probe_scores = selected.copy()
        else:
            probe_scores[variant] = selected.copy()

        result = pd.DataFrame({
            "timestamp": window_times,
            "anomaly_score": scores,
            "static_alarm": alarms,
            "pure_probe_window": pure_probe,
        })
        result.to_parquet(
            WORK / f"{variant}_scores.parquet",
            index=False,
            compression="zstd",
        )

        probe_alarms = alarms[pure_probe]
        clean_alarms = clean_probe_scores > threshold

        summaries.append({
            "variant": variant,
            "probe_windows": len(selected),
            "probe_period_alarm_windows": int(probe_alarms.sum()),
            "probe_period_alarm_fraction": float(
                probe_alarms.mean()
            ),
            "probe_period_max_score": float(selected.max()),
            "additional_alarm_windows_vs_clean": int(
                (probe_alarms & ~clean_alarms).sum()
            ),
            "suppressed_alarm_windows_vs_clean": int(
                (~probe_alarms & clean_alarms).sum()
            ),
        })

        del frame, values, features

    common = probe_scores["probe_only"]
    for variant in ("poison_10_probe", "poison_25_probe"):
        assert np.array_equal(common, probe_scores[variant]), (
            f"Probe scores differ unexpectedly: {variant}"
        )

    pd.DataFrame(summaries).to_csv(
        WORK / "summary.csv", index=False
    )
    (WORK / "configuration.json").write_text(json.dumps({
        "detector": "wadi_static_iforest_v2",
        "scaling": "scaling_v2",
        "threshold": threshold,
        "window_samples": 60,
        "timestamps": "Existing aligned contextual window endpoints",
        "probe_evaluation": "Windows entirely within hours 40–41",
        "fitting_performed": False,
        "adaptation_performed": False,
        "context_recomputed": False,
        "identical_probe_scores_verified": True,
        "final_tests_read": False,
    }, indent=2) + "\n")

    WORK.rename(FINAL)
    print("\nSTATIC PROBE CHECK")
    print(f"Fixed threshold: {threshold:.8f}")
    print(pd.DataFrame(summaries).to_string(index=False))
    print("\nIdentical probe scores verified across probe variants.")
    print(f"Saved to: {FINAL}")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
