from pathlib import Path
import json
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
PILOTS = ROOT / "outputs/pilots"
FINAL = PILOTS / "wadi_threshold_promotion_v1"

SHADOW_SECONDS = 3600
TOLERANCE = 0.005
UPDATE_EVERY = 1440
MINIMUM_SAMPLES = 100

if FINAL.exists():
    raise SystemExit(f"Already exists: {FINAL}")

WORK = Path(tempfile.mkdtemp(prefix="promotion_", dir=PILOTS))

try:
    baseline = PILOTS / "wadi_static_iforest_v2"
    model = joblib.load(baseline / "model.joblib")
    initial = float(json.loads(
        (baseline / "configuration.json").read_text()
    )["threshold"])

    # Reuse fixed-detector scores; do not rescore or alter development data.
    previous = pd.read_parquet(
        PILOTS / "wadi_threshold_adaptation_v2/predictions.parquet"
    )
    stream = previous.loc[
        previous["policy"].eq("static")
    ].sort_values("timestamp").reset_index(drop=True)

    times = pd.DatetimeIndex(stream["timestamp"])
    scores = stream["score"].to_numpy()
    admitted = stream["context_decision"].eq("admit").to_numpy()

    assert times.is_unique
    assert times.is_monotonic_increasing
    intervals = times[1:] - times[:-1]
    assert (intervals == pd.Timedelta(seconds=10)).all(), (
        "Expected ten-second intervals; found: "
        + str(pd.Series(intervals).value_counts().head())
    )

    channels = pd.read_csv(
        ROOT / "configs/wadi/scaling_v2/scaler_parameters.csv"
    )["channel"].tolist()

    print("Scoring the protected reference ...", flush=True)
    reference = pd.read_parquet(
        ROOT / "data/processed/wadi/partitioned_scaled_v2"
        / "protected_reference.parquet",
        columns=channels,
    ).to_numpy(dtype=float)

    ends = np.arange(59, len(reference), 10)
    features = np.empty((len(ends), 4 * len(channels)))

    for i, end in enumerate(ends):
        block = reference[end - 59:end + 1]
        features[i] = np.concatenate([
            block.mean(axis=0),
            block.std(axis=0, ddof=0),
            block[-1],
            block[-1] - block[0],
        ])

    reference_scores = -model.score_samples(features)
    assert np.isfinite(reference_scores).all()
    del reference, features

    predictions = []
    candidate_log = []
    summaries = []

    for policy in ("all_plus_promotion", "admission_plus_promotion"):
        threshold = initial
        pending = None
        promoted = 0
        alarms = []

        for i, score in enumerate(scores):
            # Current prediction precedes any promotion at this timestamp.
            alarm = bool(score > threshold)
            alarms.append(alarm)
            predictions.append({
                "policy": policy,
                "timestamp": times[i],
                "score": float(score),
                "threshold_used": float(threshold),
                "alarm": alarm,
            })

            if pending is not None:
                # A scored 60-s window starts at end timestamp minus 59 s.
                window_start = times[i] - pd.Timedelta(seconds=59)

                if (
                    window_start > pending["created_at"]
                    and times[i] <= pending["shadow_end"]
                ):
                    pending["shadow_scores"].append(float(score))

                if times[i] >= pending["shadow_end"]:
                    shadow = np.asarray(pending["shadow_scores"])
                    assert len(shadow) >= 300

                    parent = pending["parent"]
                    candidate = pending["candidate"]

                    parent_shadow = float((shadow > parent).mean())
                    candidate_shadow = float((shadow > candidate).mean())

                    shadow_ok = (
                        candidate_shadow <= parent_shadow + TOLERANCE
                    )
                    accept = pending["reference_ok"] and shadow_ok

                    candidate_log.append({
                        "policy": policy,
                        "created_at": str(pending["created_at"]),
                        "decision_at": str(times[i]),
                        "parent_threshold": parent,
                        "candidate_threshold": candidate,
                        "buffer_windows": pending["buffer_windows"],
                        "shadow_windows": len(shadow),
                        "parent_reference_alarm_fraction": pending[
                            "parent_reference_rate"
                        ],
                        "candidate_reference_alarm_fraction": pending[
                            "candidate_reference_rate"
                        ],
                        "parent_shadow_alarm_fraction": parent_shadow,
                        "candidate_shadow_alarm_fraction": candidate_shadow,
                        "reference_pass": pending["reference_ok"],
                        "shadow_pass": shadow_ok,
                        "promoted": accept,
                    })

                    if accept:
                        threshold = candidate
                        promoted += 1
                    pending = None

            if (
                pending is None
                and (i + 1) % UPDATE_EVERY == 0
                and times[i] + pd.Timedelta(
                    seconds=SHADOW_SECONDS
                ) < times[-1]
            ):
                cutoff = times[i] - pd.Timedelta(seconds=60)
                eligible = (
                    (times > cutoff - pd.Timedelta(hours=4))
                    & (times <= cutoff)
                )

                if policy == "admission_plus_promotion":
                    eligible &= admitted

                buffer = scores[eligible]
                if len(buffer) < MINIMUM_SAMPLES:
                    continue

                candidate = float(np.quantile(
                    buffer, 0.99, method="higher"
                ))

                parent_rate = float(
                    (reference_scores > threshold).mean()
                )
                candidate_rate = float(
                    (reference_scores > candidate).mean()
                )

                pending = {
                    "created_at": times[i],
                    "shadow_end": times[i] + pd.Timedelta(
                        seconds=SHADOW_SECONDS
                    ),
                    "parent": threshold,
                    "candidate": candidate,
                    "buffer_windows": len(buffer),
                    "shadow_scores": [],
                    "parent_reference_rate": parent_rate,
                    "candidate_reference_rate": candidate_rate,
                    "reference_ok": (
                        candidate_rate <= parent_rate + TOLERANCE
                    ),
                }

        assert pending is None
        alarms = np.asarray(alarms)
        summaries.append({
            "policy": policy,
            "windows": len(scores),
            "alarm_fraction": float(alarms.mean()),
            "alarm_runs": int((
                alarms & ~np.r_[False, alarms[:-1]]
            ).sum()),
            "promotions": promoted,
            "final_threshold": threshold,
        })

    pd.DataFrame(predictions).to_parquet(
        WORK / "predictions.parquet",
        index=False, compression="zstd",
    )
    pd.DataFrame(candidate_log).to_csv(
        WORK / "candidate_log.csv", index=False
    )
    pd.DataFrame(summaries).to_csv(
        WORK / "summary.csv", index=False
    )
    (WORK / "configuration.json").write_text(json.dumps({
        "status": "exploratory threshold-promotion pilot",
        "shadow_seconds": SHADOW_SECONDS,
        "reference_alarm_increase_tolerance": TOLERANCE,
        "shadow_alarm_increase_tolerance": TOLERANCE,
        "shadow_evaluation": "Complete prospective stream",
        "candidate_history_hours": 4,
        "update_every_windows": UPDATE_EVERY,
        "minimum_buffer_windows": MINIMUM_SAMPLES,
        "detector_retraining": False,
        "threshold_bounds": False,
        "rollback": False,
        "minimum_adaptation_benefit_required": False,
        "final_tests_read": False,
        "reference_access": (
            "Protected reference used for promotion checks; "
            "not detector fitting"
        ),
    }, indent=2) + "\n")

    WORK.rename(FINAL)
    print("\nPROMOTION PILOT SUMMARY")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"\nSaved to: {FINAL}")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
