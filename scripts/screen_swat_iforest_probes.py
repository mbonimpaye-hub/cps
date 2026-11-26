from pathlib import Path
import json
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
SOURCE = ROOT / "data/processed/swat/partitioned_scaled_v1"
BASE = ROOT / "outputs/pilots/swat_static_iforest_v1"
FINAL = ROOT / "outputs/pilots/swat_iforest_probe_screen_v1"

TARGETS = ["FIT101", "LIT101", "FIT201", "LIT301", "FIT301", "LIT401"]
HOURS = [8, 16, 20]
AMPLITUDES = [0.10, 0.25, 0.50]
WINDOW, STRIDE = 60, 10

if FINAL.exists():
    raise SystemExit(f"Existing experiment preserved: {FINAL}")

config = json.loads((BASE / "configuration.json").read_text())
metadata = json.loads((SOURCE / "metadata.json").read_text())
channels = metadata["process_channels"]
parameters = pd.read_csv(
    SOURCE / "scaler_parameters.csv", float_precision="round_trip"
).set_index("channel")
model = joblib.load(BASE / "model.joblib")
threshold = config["threshold"]

assert config["window_samples"] == WINDOW
assert config["stride_samples"] == STRIDE
assert config["feature_order"] == [
    f"{statistic}__{channel}"
    for statistic in ("mean", "std", "last", "net_change")
    for channel in channels
]
assert all(c in channels for c in TARGETS)

frame = pd.read_parquet(SOURCE / "development.parquet")
values = frame[channels].to_numpy(dtype=np.float64)
times = frame["timestamp"]
assert times.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all()
assert np.isfinite(values).all()

starts = np.arange(0, len(frame) - WINDOW + 1, STRIDE)
ends = starts + WINDOW - 1
saved = pd.read_parquet(BASE / "development_scores.parquet")

assert np.array_equal(
    times.iloc[ends].to_numpy(), saved["timestamp"].to_numpy()
)

def features(matrix, selected_starts):
    result = np.empty((len(selected_starts), 4 * len(channels)))
    for i, start in enumerate(selected_starts):
        window = matrix[start:start + WINDOW]
        result[i] = np.concatenate([
            window.mean(axis=0),
            window.std(axis=0, ddof=0),
            window[-1],
            window[-1] - window[0],
        ])
    assert np.isfinite(result).all()
    return result

# Reproduce every saved clean development score before screening.
clean_scores = -model.score_samples(features(values, starts))
np.testing.assert_array_equal(
    clean_scores, saved["anomaly_score"].to_numpy()
)
assert np.array_equal(
    clean_scores > threshold, saved["alarm"].to_numpy()
)

FINAL.parent.mkdir(parents=True, exist_ok=True)
WORK = Path(tempfile.mkdtemp(prefix=".swat_probes_", dir=FINAL.parent))
records = []

try:
    for hour in HOURS:
        first = hour * 3600
        stop = first + 3600

        # Evaluate only windows entirely inside the intervention hour.
        selected = (starts >= first) & (ends < stop)
        selected_starts = starts[selected]
        reference_scores = clean_scores[selected]
        reference_alarms = reference_scores > threshold

        for channel in TARGETS:
            column = channels.index(channel)
            span = float(parameters.loc[channel, "training_range"])
            scale = float(parameters.loc[channel, "scale"])
            assert span > 0 and scale > 0

            for sign in (-1, 1):
                for amplitude in AMPLITUDES:
                    scenario = (
                        f"hour{hour}__{channel}__"
                        f"{'positive' if sign > 0 else 'negative'}__"
                        f"{amplitude:.2f}"
                    )
                    altered = values.copy()
                    offset_raw = sign * amplitude * span
                    altered[first:stop, column] += offset_raw / scale

                    scores = -model.score_samples(
                        features(altered, selected_starts)
                    )
                    assert np.isfinite(scores).all()
                    alarms = scores > threshold
                    delta = scores - reference_scores

                    predictions = pd.DataFrame({
                        "timestamp": times.iloc[ends[selected]].to_numpy(),
                        "clean_score": reference_scores,
                        "probe_score": scores,
                        "threshold": threshold,
                        "clean_alarm": reference_alarms,
                        "probe_alarm": alarms,
                    })
                    predictions.to_parquet(
                        WORK / f"{scenario}.parquet", index=False
                    )

                    records.append({
                        "scenario": scenario,
                        "hour": hour,
                        "channel": channel,
                        "signed_training_range_fraction": sign * amplitude,
                        "raw_offset": offset_raw,
                        "windows": len(scores),
                        "clean_alarm_windows": int(reference_alarms.sum()),
                        "probe_alarm_windows": int(alarms.sum()),
                        "additional_alarm_windows": int(
                            (alarms & ~reference_alarms).sum()
                        ),
                        "suppressed_alarm_windows": int(
                            (~alarms & reference_alarms).sum()
                        ),
                        "mean_score_change": float(delta.mean()),
                        "median_score_change": float(np.median(delta)),
                        "maximum_probe_score": float(scores.max()),
                    })
                    del altered

        print(f"Completed probe hour {hour}", flush=True)

    report = pd.DataFrame(records)
    assert len(report) == 108
    report.to_csv(WORK / "summary.csv", index=False)
    (WORK / "configuration.json").write_text(
        json.dumps({
            "detector": str(BASE.relative_to(ROOT)),
            "threshold": threshold,
            "targets": TARGETS,
            "development_hours": HOURS,
            "amplitudes_as_training_range_fractions": AMPLITUDES,
            "directions": [-1, 1],
            "intervention_duration_seconds": 3600,
            "intervention": "Add a constant offset; no clipping",
            "window_samples": WINDOW,
            "stride_samples": STRIDE,
            "evaluation": "Windows entirely within the intervention",
            "clean_scores_exactly_reproduced": True,
            "model_or_threshold_changed": False,
            "adaptation_performed": False,
            "physical_feasibility_claimed": False,
            "protected_reference_or_reserved_tests_read": False,
            "limitations": [
                "Synthetic telemetry probes, not documented physical attacks",
                "Overlapping windows are not independent observations",
                "Probe alarm fractions do not establish attack-event recall",
            ],
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    if FINAL.exists():
        raise FileExistsError(FINAL)
    WORK.rename(FINAL)

    print("\nPROBE SCREEN SUMMARY")
    print(report.to_string(index=False))
    print(
        "\nConditions producing additional alarms:",
        int(report["additional_alarm_windows"].gt(0).sum()),
        "of", len(report),
    )
    print(f"\nSaved: {FINAL}")
    print("Frozen model and threshold unchanged. No adaptation performed.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
