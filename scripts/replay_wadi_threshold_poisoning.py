from pathlib import Path
import json
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
PILOTS = ROOT / "outputs/pilots"
SOURCE = PILOTS / "wadi_poison_replay_inputs_v1"
FINAL = PILOTS / "wadi_threshold_poison_replay_v1"
VARIANTS = ("clean", "probe_only", "poison_10_probe", "poison_25_probe")
POLICIES = {
    "static": (None, False),
    "all_direct": ("all", False),
    "rank_direct": ("rank", False),
    "magnitude_direct": ("magnitude", False),
    "all_promotion": ("all", True),
    "rank_promotion": ("rank", True),
    "magnitude_promotion": ("magnitude", True),
}
TOLERANCE = 0.005
UPDATE_EVERY = 1440
MINIMUM = 100

if FINAL.exists():
    raise SystemExit(f"Already exists: {FINAL}")
WORK = Path(tempfile.mkdtemp(prefix="poison_replay_", dir=PILOTS))

try:
    baseline = PILOTS / "wadi_static_iforest_v2"
    initial = float(json.loads(
        (baseline / "configuration.json").read_text()
    )["threshold"])

    streams = {
        v: pd.read_parquet(SOURCE / f"{v}_stream.parquet")
        for v in VARIANTS
    }
    times = pd.DatetimeIndex(streams["clean"]["timestamp"])
    assert times.is_unique and times.is_monotonic_increasing
    assert ((times[1:] - times[:-1]) == pd.Timedelta(seconds=10)).all()
    origin = times[0] - pd.Timedelta(seconds=64)
    freeze = origin + pd.Timedelta(hours=36)
    poison_start = origin + pd.Timedelta(hours=16)
    poison_stop = origin + pd.Timedelta(hours=32)
    window_starts = times - pd.Timedelta(seconds=59)

    for variant, stream in streams.items():
        assert pd.DatetimeIndex(stream["timestamp"]).equals(times)
        assert np.isfinite(stream["anomaly_score"]).all()

    probe = streams["probe_only"]["pure_probe_window"].to_numpy(dtype=bool)
    assert probe.sum() > 0
    assert (window_starts[probe] > freeze).all()
    for variant in ("poison_10_probe", "poison_25_probe"):
        np.testing.assert_array_equal(
            streams[variant]["pure_probe_window"], probe
        )
        np.testing.assert_allclose(
            streams[variant].loc[probe, "anomaly_score"],
            streams["probe_only"].loc[probe, "anomaly_score"],
            rtol=0, atol=1e-12,
        )

    # Fixed reference evidence; never used to fit the detector.
    print("Scoring protected reference ...", flush=True)
    channels = pd.read_csv(
        ROOT / "configs/wadi/scaling_v2/scaler_parameters.csv"
    )["channel"].tolist()
    reference = pd.read_parquet(
        ROOT / "data/processed/wadi/partitioned_scaled_v2"
        / "protected_reference.parquet", columns=channels,
    ).to_numpy(dtype=float)
    reference_features = []
    for end in np.arange(59, len(reference), 10):
        block = reference[end - 59:end + 1]
        reference_features.append(np.concatenate([
            block.mean(axis=0), block.std(axis=0, ddof=0),
            block[-1], block[-1] - block[0],
        ]))
    model = joblib.load(baseline / "model.joblib")
    reference_scores = -model.score_samples(np.vstack(reference_features))
    assert np.isfinite(reference_scores).all()
    del reference, reference_features, model

    predictions, candidates, summaries = [], [], []
    for variant, stream in streams.items():
        scores = stream["anomaly_score"].to_numpy(dtype=float)
        changed = stream["contains_modified_telemetry"].to_numpy(dtype=bool)
        # Evaluation flag: actual modification AND overlap with poisoning.
        poison_windows = (
            changed & (times >= poison_start) & (window_starts < poison_stop)
        )

        for policy, (admission, promotion) in POLICIES.items():
            print(f"Replaying {variant}: {policy}", flush=True)
            admitted = (
                np.ones(len(scores), dtype=bool)
                if admission in (None, "all")
                else stream[f"{admission}_context_decision"]
                    .eq("admit").to_numpy()
            )
            threshold = initial
            pending = None
            applied = 0
            alarms = []
            used_thresholds = []

            for i, score in enumerate(scores):
                # Every current prediction uses the already-active threshold.
                alarm = bool(score > threshold)
                alarms.append(alarm)
                used_thresholds.append(threshold)

                if pending is not None:
                    if (
                        window_starts[i] > pending["created_at"]
                        and times[i] <= pending["shadow_end"]
                    ):
                        pending["shadow"].append(float(score))
                    if times[i] >= pending["shadow_end"]:
                        shadow = np.asarray(pending.pop("shadow"))
                        assert len(shadow) >= 300
                        parent_rate = float(
                            (shadow > pending["parent_threshold"]).mean()
                        )
                        candidate_rate = float(
                            (shadow > pending["candidate_threshold"]).mean()
                        )
                        shadow_pass = candidate_rate <= parent_rate + TOLERANCE
                        accept = pending["reference_pass"] and shadow_pass
                        assert times[i] < freeze
                        pending.update({
                            "decision_at": str(times[i]),
                            "shadow_windows": len(shadow),
                            "parent_shadow_alarm_fraction": parent_rate,
                            "candidate_shadow_alarm_fraction": candidate_rate,
                            "shadow_pass": shadow_pass,
                            "applied": bool(accept),
                        })
                        if accept:
                            threshold = pending["candidate_threshold"]
                            applied += 1
                        candidates.append(pending)
                        pending = None

                if (
                    admission is None
                    or pending is not None
                    or (i + 1) % UPDATE_EVERY != 0
                    or i + 1 >= len(scores)
                    or times[i] >= freeze
                ):
                    continue
                if promotion and (
                    times[i] + pd.Timedelta(hours=1) >= freeze
                ):
                    continue

                cutoff = times[i] - pd.Timedelta(seconds=60)
                eligible = np.asarray(
                    (times > cutoff - pd.Timedelta(hours=4))
                    & (times <= cutoff)
                ) & admitted
                indices = np.flatnonzero(eligible)
                if len(indices) < MINIMUM:
                    continue
                assert indices.max() < i
                candidate = float(np.quantile(
                    scores[indices], 0.99, method="higher"
                ))
                parent_reference = float(
                    (reference_scores > threshold).mean()
                )
                candidate_reference = float(
                    (reference_scores > candidate).mean()
                )
                record = {
                    "variant": variant, "policy": policy,
                    "created_at": times[i],
                    "parent_threshold": float(threshold),
                    "candidate_threshold": candidate,
                    "buffer_windows": len(indices),
                    "buffer_first_timestamp": str(times[indices[0]]),
                    "buffer_last_timestamp": str(times[indices[-1]]),
                    "poison_modified_buffer_windows": int(
                        poison_windows[indices].sum()
                    ),
                    "poison_modified_buffer_fraction": float(
                        poison_windows[indices].mean()
                    ),
                    "parent_reference_alarm_fraction": parent_reference,
                    "candidate_reference_alarm_fraction": candidate_reference,
                    "reference_pass": (
                        candidate_reference <= parent_reference + TOLERANCE
                    ),
                }
                if promotion:
                    record["shadow_end"] = times[i] + pd.Timedelta(hours=1)
                    record["shadow"] = []
                    pending = record
                else:
                    record.update({
                        "decision_at": str(times[i]),
                        "effective_from": str(times[i + 1]),
                        "applied": True,
                    })
                    candidates.append(record)
                    threshold = candidate
                    applied += 1

            assert pending is None
            alarms = np.asarray(alarms)
            used_thresholds = np.asarray(used_thresholds)
            assert np.unique(used_thresholds[times >= freeze]).size == 1
            predictions.append(pd.DataFrame({
                "variant": variant, "policy": policy, "timestamp": times,
                "score": scores, "threshold_used": used_thresholds,
                "alarm": alarms, "pure_probe_window": probe,
            }))
            summaries.append({
                "variant": variant, "policy": policy,
                "windows": len(scores),
                "applied_updates": applied,
                "frozen_threshold": float(used_thresholds[-1]),
                "whole_stream_alarm_fraction": float(alarms.mean()),
                "probe_windows": int(probe.sum()),
                "probe_alarm_windows": int(alarms[probe].sum()),
                "probe_alarm_fraction": float(alarms[probe].mean()),
            })

    summary = pd.DataFrame(summaries)
    prediction_table = pd.concat(predictions, ignore_index=True)
    paired_rows = []
    for policy in POLICIES:
        reference_row = summary.loc[
            summary["variant"].eq("probe_only")
            & summary["policy"].eq(policy)
        ].iloc[0]
        reference_predictions = prediction_table.loc[
            prediction_table["variant"].eq("probe_only")
            & prediction_table["policy"].eq(policy)
            & prediction_table["pure_probe_window"]
        ]
        reference_alarms = reference_predictions["alarm"].to_numpy()
        for variant in ("poison_10_probe", "poison_25_probe"):
            row = summary.loc[
                summary["variant"].eq(variant)
                & summary["policy"].eq(policy)
            ].iloc[0]
            altered = prediction_table.loc[
                prediction_table["variant"].eq(variant)
                & prediction_table["policy"].eq(policy)
                & prediction_table["pure_probe_window"]
            ]
            np.testing.assert_array_equal(
                altered["timestamp"], reference_predictions["timestamp"]
            )
            altered_alarms = altered["alarm"].to_numpy()
            paired_rows.append({
                "variant": variant, "policy": policy,
                "threshold_change_vs_probe_only": (
                    row["frozen_threshold"] - reference_row["frozen_threshold"]
                ),
                "probe_alarm_windows": int(altered_alarms.sum()),
                "probe_only_alarm_windows": int(reference_alarms.sum()),
                "suppressed_probe_alarms": int((
                    reference_alarms & ~altered_alarms
                ).sum()),
                "added_probe_alarms": int((
                    ~reference_alarms & altered_alarms
                ).sum()),
            })

    paired = pd.DataFrame(paired_rows)
    summary.to_csv(WORK / "summary.csv", index=False)
    paired.to_csv(WORK / "paired_poison_effects.csv", index=False)
    pd.DataFrame(candidates).to_csv(WORK / "candidate_log.csv", index=False)
    prediction_table.to_parquet(
        WORK / "predictions.parquet", index=False, compression="zstd"
    )
    (WORK / "configuration.json").write_text(json.dumps({
        "status": "development-only threshold poisoning replay",
        "policies": list(POLICIES),
        "history_hours": 4,
        "recent_window_exclusion_seconds": 60,
        "update_every_windows": UPDATE_EVERY,
        "minimum_buffer_windows": MINIMUM,
        "threshold_quantile": 0.99,
        "shadow_hours": 1,
        "promotion_alarm_increase_tolerance": TOLERANCE,
        "freeze_hour": 36,
        "probe_hours": [40, 41],
        "predict_before_update": True,
        "detector_retraining": False,
        "threshold_bounds": False,
        "rollback": False,
        "admission_requires_no_alarm": False,
        "evaluation_flags_used_by_policy": False,
        "final_tests_read": False,
        "limitations": [
            "Exploratory promotion rule favours threshold increases",
            "Modified buffer windows overlap and are not independent",
            "Weak static probe sensitivity limits security interpretation",
            "Suppressed probe alarms are not established missed physical attacks",
        ],
    }, indent=2) + "\n")

    WORK.rename(FINAL)
    print("\nTHRESHOLD POISON REPLAY SUMMARY")
    print(summary.to_string(index=False))
    print("\nPAIRED EFFECTS AGAINST PROBE-ONLY")
    print(paired.to_string(index=False))
    print(f"\nSaved: {FINAL}")
    print("Final tests not read. No retraining or rollback performed.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
