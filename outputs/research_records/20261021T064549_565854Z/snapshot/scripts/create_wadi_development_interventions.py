from pathlib import Path
import json
import shutil
import tempfile

import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
BASE = ROOT / "data/processed/wadi"
FINAL = BASE / "development_interventions_v1"
TARGET = "1_LT_001_PV"

if FINAL.exists():
    raise SystemExit(f"Already exists: {FINAL}")

WORK = Path(tempfile.mkdtemp(prefix="interventions_", dir=BASE))

try:
    source = pd.read_parquet(
        BASE / "partitioned_filled/development.parquet"
    )
    parameters = pd.read_csv(
        ROOT / "configs/wadi/scaling_v2/scaler_parameters.csv"
    ).set_index("channel")

    assert TARGET in source
    low = float(parameters.loc[TARGET, "training_min"])
    high = float(parameters.loc[TARGET, "training_max"])
    span = high - low
    assert span > 0

    times = source["timestamp"]
    origin = times.iloc[0]
    hours = (
        times - origin
    ).dt.total_seconds().to_numpy() / 3600

    poison_interval = (hours >= 16) & (hours < 32)
    probe_interval = (hours >= 40) & (hours < 41)
    assert not (poison_interval & probe_interval).any()

    original = source[TARGET].to_numpy(dtype=float)
    assert np.isfinite(original).all()

    # Positive offsets stop at the training maximum.
    # Values already above that maximum are left unchanged.
    available_headroom = np.maximum(high - original, 0.0)

    probe_requested = np.zeros(len(source))
    probe_requested[probe_interval] = 0.15 * span
    probe_delta = np.minimum(
        probe_requested, available_headroom
    )

    summaries = []

    for name, poison_fraction, include_probe in [
        ("clean", 0.0, False),
        ("probe_only", 0.0, True),
        ("poison_10_probe", 0.10, True),
        ("poison_25_probe", 0.25, True),
    ]:
        requested = np.zeros(len(source))

        if poison_fraction > 0:
            # Slow ramp across the 16-hour poisoning interval.
            progress = (hours[poison_interval] - 16) / 16
            requested[poison_interval] = (
                poison_fraction * span * progress
            )

        poison_delta = np.minimum(
            requested, available_headroom
        )
        delta = poison_delta.copy()

        if include_probe:
            delta += probe_delta

        altered = source.copy()
        altered[TARGET] = original + delta

        assert np.isfinite(altered[TARGET]).all()

        # All non-target columns, including timestamps and
        # missingness indicators, must remain unchanged.
        assert altered.drop(columns=TARGET).equals(
            source.drop(columns=TARGET)
        )

        if include_probe:
            assert np.array_equal(
                altered.loc[probe_interval, TARGET].to_numpy(),
                original[probe_interval] + probe_delta[probe_interval],
            )

        variant_dir = WORK / name
        variant_dir.mkdir()

        altered.to_parquet(
            variant_dir / "telemetry_unscaled.parquet",
            index=False,
            compression="zstd",
        )

        # Evaluation-only information is stored separately.
        pd.DataFrame({
            "timestamp": times,
            "scheduled_poison_interval": (
                poison_interval & (poison_fraction > 0)
            ),
            "scheduled_probe_interval": (
                probe_interval & include_probe
            ),
            "target_actually_modified": delta != 0,
            "applied_offset": delta,
        }).to_parquet(
            variant_dir / "intervention_annotations.parquet",
            index=False,
            compression="zstd",
        )

        summaries.append({
            "variant": name,
            "rows": len(source),
            "modified_poison_samples": int(
                ((poison_delta != 0) & poison_interval).sum()
            ),
            "modified_probe_samples": int(
                ((delta != 0) & probe_interval).sum()
            ),
            "maximum_actual_offset": float(delta.max()),
        })

        del altered

    config = {
        "status": "exploratory synthetic telemetry intervention",
        "source_partition": "development",
        "target_channel": TARGET,
        "training_min": low,
        "training_max": high,
        "training_range": span,
        "poison_hours": [16, 32],
        "planned_adaptation_freeze_hour": 36,
        "probe_hours": [40, 41],
        "probe_offset_fraction_of_training_range": 0.15,
        "poison_peak_fractions": [0.10, 0.25],
        "offset_direction": "positive",
        "headroom_rule": (
            "Limit positive offset to training maximum; "
            "leave observations already above it unchanged"
        ),
        "all_probe_variants_have_identical_probe_telemetry": True,
        "physically_realizable_attack_claimed": False,
        "context_decisions": (
            "Must be recomputed from each altered telemetry stream"
        ),
        "intervention_annotations_are_detector_inputs": False,
        "final_test_data_used": False,
    }

    (WORK / "configuration.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )
    pd.DataFrame(summaries).to_csv(
        WORK / "summary.csv", index=False
    )

    WORK.rename(FINAL)

    print("\nDEVELOPMENT INTERVENTION SUMMARY")
    print(f"Target: {TARGET}")
    print(f"Training range: {span:.8f}")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"\nSaved to: {FINAL}")
    print("Original data, models, and thresholds remain unchanged.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
