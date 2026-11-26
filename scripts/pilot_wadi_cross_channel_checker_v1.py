from pathlib import Path
import json
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path.home() / "AdaptationGovernance"
BASE = ROOT / "data/processed/wadi"
SOURCE = BASE / "partitioned_scaled_v2"
PARENT = ROOT / "outputs/pilots"
FINAL = PARENT / "wadi_cross_channel_checker_v1"

LAGS = 5
FIT_STRIDE = 10
SCORE_STRIDE = 10
WINDOW = 60

if FINAL.exists():
    raise SystemExit(f"Already exists: {FINAL}")

WORK = Path(tempfile.mkdtemp(prefix="temporal_", dir=PARENT))

all_channels = pd.read_csv(
    ROOT / "configs/wadi/scaling_v2/scaler_parameters.csv"
)["channel"].tolist()

channel_types = pd.read_csv(
    ROOT / "configs/wadi/channel_types_provisional.csv"
)
numeric_channels = set(
    channel_types.loc[
        channel_types["provisional_role"].eq("numeric_candidate"),
        "channel",
    ]
)
channels = [c for c in all_channels if c in numeric_channels]
assert len(channels) == 69


def load(name):
    return pd.read_parquet(SOURCE / f"{name}.parquet")

def cross_predictors(frame, channel, endpoints):
    neighbours = neighbour_sets[channel]
    values = frame[neighbours].to_numpy(dtype=float)
    return np.column_stack([
        values[endpoints],
        values[endpoints - 1],
    ])

def cross_valid(frame, channel, endpoints):
    required = [channel] + neighbour_sets[channel]
    missing = frame[
        [f"missing__{c}" for c in required]
    ].to_numpy(dtype=bool)

    # Target current value and neighbours at current/previous time.
    return (
        ~missing[endpoints, 0]
        & ~missing[endpoints, 1:].any(axis=1)
        & ~missing[endpoints - 1, 1:].any(axis=1)
    )

def valid_history(missing, endpoints):
    return ~np.column_stack([
        missing[endpoints - lag]
        for lag in range(LAGS + 1)
    ]).any(axis=1)

try:
    print("Fitting cross-channel predictors on context_fit ...", flush=True)
    context = load("context_fit")

    selection = context.iloc[LAGS::FIT_STRIDE]
    observed = ~selection[
        [f"missing__{c}" for c in channels]
    ].any(axis=1)
    selection = selection.loc[observed, channels]
    assert len(selection) >= 1000

    variable = [
        c for c in channels
        if selection[c].nunique() > 1
    ]
    correlations = selection[variable].corr().abs()
    neighbour_sets = {}

    for target in variable:
        candidates = correlations[target].drop(
            labels=[target]
        ).dropna()
        candidates = candidates.sort_values(
            ascending=False, kind="stable"
        )
        neighbour_sets[target] = candidates.head(5).index.tolist()
        assert target not in neighbour_sets[target]
        assert len(neighbour_sets[target]) > 0

    del selection

    fit_endpoints = np.arange(
        LAGS, len(context), FIT_STRIDE
    )

    models = {}
    unsupported = []

    for channel in channels:
        values = context[channel].to_numpy(dtype=float)
        missing = context[
            f"missing__{channel}"
        ].to_numpy(dtype=bool)

        if channel not in neighbour_sets:
            unsupported.append(channel)
            continue
        eligible = cross_valid(context, channel, fit_endpoints)
        endpoints = fit_endpoints[eligible]

        if (
            len(endpoints) < 1000
            or np.ptp(values[endpoints]) == 0
        ):
            unsupported.append(channel)
            continue

        model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0),
        )
        model.fit(
            cross_predictors(context, channel, endpoints),
            values[endpoints],
        )
        models[channel] = model

    assert models, "No supported temporal predictors."
    supported = list(models)
    del context

    # Calibration halves are processed independently:
    # no lag history or windows cross their boundary.
    calibration = load("calibration")
    midpoint = len(calibration) // 2
    reference_half = calibration.iloc[:midpoint].reset_index(drop=True)
    threshold_half = calibration.iloc[midpoint:].reset_index(drop=True)

    residual_references = {}
    reference_endpoints = np.arange(
        LAGS, len(reference_half), SCORE_STRIDE
    )

    for channel in supported:
        values = reference_half[channel].to_numpy(dtype=float)
        missing = reference_half[
            f"missing__{channel}"
        ].to_numpy(dtype=bool)

        eligible = cross_valid(reference_half, channel, reference_endpoints)
        endpoints = reference_endpoints[eligible]
        assert len(endpoints) >= 1000

        residual = np.abs(
            values[endpoints]
            - models[channel].predict(
                cross_predictors(reference_half, channel, endpoints)
            )
        )
        residual_references[channel] = np.sort(residual)

    def score(frame):
        # First scored window has valid lag history for all 60 samples.
        ends = np.arange(
            LAGS + WINDOW - 1,
            len(frame),
            SCORE_STRIDE,
        )
        starts = ends - WINDOW + 1
        sample_endpoints = np.arange(LAGS, len(frame))

        window_percentiles = []
        coverage_columns = []

        for channel in supported:
            values = frame[channel].to_numpy(dtype=float)
            missing = frame[
                f"missing__{channel}"
            ].to_numpy(dtype=bool)

            residual = np.abs(
                values[sample_endpoints]
                - models[channel].predict(
                    cross_predictors(frame, channel, sample_endpoints)
                )
            )

            reference = residual_references[channel]
            percentile = (
                np.searchsorted(reference, residual, side="left")
                + np.searchsorted(reference, residual, side="right")
            ) / (2.0 * len(reference))

            valid = cross_valid(frame, channel, sample_endpoints)

            # At most 60 x number_of_windows values for one channel.
            offsets = np.arange(WINDOW)
            positions = starts[:, None] + offsets - LAGS

            channel_scores = np.quantile(
                percentile[positions], 0.90, axis=1
            )
            channel_valid = valid[positions].all(axis=1)

            window_percentiles.append(channel_scores)
            coverage_columns.append(channel_valid)

        scores = np.quantile(
            np.column_stack(window_percentiles),
            0.90,
            axis=1,
        )

        # Conservative pilot: require all supported predictors
        # to have observed input/target history in the window.
        coverage = np.column_stack(
            coverage_columns
        ).all(axis=1)

        return pd.DataFrame({
            "timestamp": frame["timestamp"].iloc[ends].to_numpy(),
            "cross_channel_mismatch": scores,
            "evidence_available": coverage,
        })

    print("Calibrating mismatch thresholds ...", flush=True)
    threshold_scores = score(threshold_half)
    eligible_scores = threshold_scores.loc[
        threshold_scores["evidence_available"],
        "cross_channel_mismatch",
    ]
    assert len(eligible_scores) >= 1000

    admit_threshold = float(
        eligible_scores.quantile(0.95, interpolation="higher")
    )
    reject_threshold = float(
        eligible_scores.quantile(0.995, interpolation="higher")
    )

    # Ties are possible because empirical percentiles are discrete.
    # Stop rather than silently collapse the three-way decision.
    if admit_threshold >= reject_threshold:
        raise ValueError(
            "Thresholds collapsed due to score ties. "
            "Report this output before changing the rule."
        )

    print("Scoring development ...", flush=True)
    development_scores = score(load("development"))

    summaries = []
    for name, scores in [
        ("calibration_threshold_half", threshold_scores),
        ("development", development_scores),
    ]:
        available = scores["evidence_available"]
        mismatch = scores["cross_channel_mismatch"]

        scores["pilot_decision"] = np.select(
            [
                available & mismatch.le(admit_threshold),
                available & mismatch.ge(reject_threshold),
            ],
            ["admit", "reject"],
            default="quarantine",
        )

        scores.to_parquet(
            WORK / f"{name}_scores.parquet",
            index=False,
            compression="zstd",
        )

        counts = scores["pilot_decision"].value_counts()
        summaries.append({
            "partition": name,
            "windows": len(scores),
            "evidence_coverage": float(available.mean()),
            "admit_fraction": float(
                counts.get("admit", 0) / len(scores)
            ),
            "quarantine_fraction": float(
                counts.get("quarantine", 0) / len(scores)
            ),
            "reject_fraction": float(
                counts.get("reject", 0) / len(scores)
            ),
        })

    config = {
        "status": "cross-channel-only feasibility pilot",
        "neighbour_selection": (
            "Top five absolute correlations on originally observed "
            "context_fit rows sampled every ten seconds"
        ),
        "neighbour_sets": {
            c: neighbour_sets[c] for c in supported
        },
        "predictor_inputs": (
            "Other numeric channels at current and previous sample"
        ),
        "physical_dependencies_verified": False,
        "residual_rank": "empirical midpoint rank for exact ties",
        "version": 1,
        "target_scope": "numeric candidates only",
        "state_channels_excluded_from_regression": True,
        "channel_schema": "channel_types_provisional.csv",
        "neighbour_lag_seconds": 1,
        "history_guard_samples": LAGS,
        "fit_stride_seconds": FIT_STRIDE,
        "score_stride_seconds": SCORE_STRIDE,
        "window_samples": WINDOW,
        "supported_channels": supported,
        "unsupported_channels": unsupported,
        "predictor": "StandardScaler followed by Ridge(alpha=1)",
        "fit_partition": "context_fit",
        "residual_reference": "first calibration half",
        "threshold_selection": "second calibration half",
        "admit_threshold": admit_threshold,
        "reject_threshold": reject_threshold,
        "within_channel_window_quantile": 0.90,
        "across_channel_quantile": 0.90,
        "threshold_quantiles": [0.95, 0.995],
        "coverage_rule": (
            "All supported targets and their required neighbour "
            "inputs are observed throughout the scored window"
        ),
        "unsupported_channels_treated_as_trusted": False,
        "final_tests_read": False,
        "adaptation_performed": False,
    }

    joblib.dump({
        "models": models,
        "residual_references": residual_references,
        "neighbour_sets": {
            c: neighbour_sets[c] for c in supported
        },
    }, WORK / "checker.joblib")

    (WORK / "configuration.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )
    pd.DataFrame(summaries).to_csv(
        WORK / "summary.csv", index=False
    )

    WORK.rename(FINAL)

    print("\nCROSS-CHANNEL CHECKER SUMMARY")
    print(f"Supported channels: {len(supported)}")
    print(f"Unsupported channels: {len(unsupported)}")
    print(f"Admission threshold: {admit_threshold:.8f}")
    print(f"Rejection threshold: {reject_threshold:.8f}")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"\nSaved to: {FINAL}")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
