from pathlib import Path
import json
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
PILOTS = ROOT / "outputs/pilots"
SOURCE = ROOT / "data/processed/wadi/development_interventions_v1"
FINAL = PILOTS / "wadi_poison_replay_inputs_v1"
VARIANTS = ("clean", "probe_only", "poison_10_probe", "poison_25_probe")

if FINAL.exists():
    raise SystemExit(f"Already exists: {FINAL}")

WORK = Path(tempfile.mkdtemp(prefix="poison_inputs_", dir=PILOTS))

try:
    parameters = pd.read_csv(
        ROOT / "configs/wadi/scaling_v2/scaler_parameters.csv"
    ).set_index("channel")
    channels = parameters.index.tolist()
    lookup = {c: i for i, c in enumerate(channels)}
    centres = parameters["median"].to_numpy(dtype=float)
    scales = parameters["scale"].to_numpy(dtype=float)

    # Locate each variant without assuming its directory layout.
    def find_variant(variant):
        matches = []
        for path in SOURCE.rglob("*.parquet"):
            relative = path.relative_to(SOURCE)
            if (
                variant in relative.parts
                or path.stem == variant
                or path.stem == f"{variant}_telemetry_unscaled"
            ):
                # Read metadata only to distinguish telemetry from labels.
                import pyarrow.parquet as pq
                names = set(pq.read_schema(path).names)
                if {"timestamp", *channels}.issubset(names):
                    matches.append(path)
        if len(matches) != 1:
            raise ValueError(
                f"Expected one telemetry file for {variant}; found {matches}"
            )
        return matches[0]

    paths = {v: find_variant(v) for v in VARIANTS}
    clean = pd.read_parquet(paths["clean"])
    clean_times = pd.DatetimeIndex(clean["timestamp"])
    assert clean_times.is_unique
    assert (
        (clean_times[1:] - clean_times[:-1])
        == pd.Timedelta(seconds=1)
    ).all()

    clean_raw = clean[channels].to_numpy(dtype=float)
    mask_columns = [f"missing__{c}" for c in channels]
    clean_missing = clean[mask_columns].to_numpy(dtype=bool)
    ends = np.arange(64, len(clean), 10)
    starts = ends - 59
    times = clean_times[ends]
    samples = np.arange(5, len(clean))
    positions = starts[:, None] + np.arange(60) - 5
    del clean

    schema = pd.read_csv(
        ROOT / "configs/wadi/channel_types_provisional.csv"
    )
    state_channels = schema.loc[
        schema["provisional_role"].eq("state_candidate"), "channel"
    ].tolist()
    state_indices = [lookup[c] for c in state_channels]

    combined = pd.read_parquet(
        PILOTS / "wadi_combined_context_v1/development_decisions.parquet"
    ).set_index("timestamp").loc[times]
    state_concern = combined["state_concern"].to_numpy(dtype=bool)

    magnitude_limits = pd.read_csv(
        PILOTS / "wadi_residual_magnitude_v1/thresholds.csv"
    ).set_index(["checker", "rule"])
    normalization = pd.read_csv(
        PILOTS / "wadi_residual_magnitude_v1/residual_normalization.csv"
    ).set_index(["checker", "target"])

    checkers = {}
    for kind, run in {
        "temporal": "wadi_temporal_checker_v3",
        "cross": "wadi_cross_channel_checker_v2",
    }.items():
        folder = PILOTS / run
        config = json.loads((folder / "configuration.json").read_text())
        checkers[kind] = {
            "folder": folder,
            "config": config,
            "bundle": joblib.load(folder / "checker.joblib"),
        }

    def decide(score, available, low, high):
        assert low < high
        return np.select(
            [
                available & (score <= low),
                available & (score >= high),
            ],
            ["admit", "reject"],
            default="quarantine",
        )

    def combine(temporal, cross):
        return np.select(
            [
                (temporal == "reject") | (cross == "reject"),
                (temporal == "admit")
                & (cross == "admit")
                & ~state_concern,
            ],
            ["reject", "admit"],
            default="quarantine",
        )

    reports = []

    for variant in VARIANTS:
        print(f"Preparing {variant} ...", flush=True)
        frame = pd.read_parquet(paths[variant])
        assert pd.DatetimeIndex(frame["timestamp"]).equals(clean_times)
        raw = frame[channels].to_numpy(dtype=float)
        missing = frame[mask_columns].to_numpy(dtype=bool)
        np.testing.assert_array_equal(missing, clean_missing)
        np.testing.assert_array_equal(
            raw[:, state_indices], clean_raw[:, state_indices]
        )
        values = (raw - centres) / scales
        assert np.isfinite(values).all()

        # Evaluation annotations never enter the admission computation.
        changed_samples = (raw != clean_raw).any(axis=1)
        cumulative = np.r_[0, np.cumsum(changed_samples, dtype=np.int64)]
        modified_cells_in_window = cumulative[ends + 1] - cumulative[starts]
        changed_windows = modified_cells_in_window > 0

        detector_scores = pd.read_parquet(
            PILOTS / "wadi_intervention_static_scores_v1"
            / f"{variant}_scores.parquet"
        ).set_index("timestamp").loc[times]
        output = pd.DataFrame({
            "timestamp": times,
            "anomaly_score": detector_scores["anomaly_score"].to_numpy(),
            "pure_probe_window": detector_scores[
                "pure_probe_window"
            ].to_numpy(dtype=bool),
            "contains_modified_telemetry": changed_windows,
            "modified_timestamps_in_window": modified_cells_in_window,
        })

        decisions = {}
        for kind, checker in checkers.items():
            print(f"  Scoring {kind}", flush=True)
            rank_columns, magnitude_columns, valid_columns = [], [], []
            bundle = checker["bundle"]

            for target in checker["config"]["supported_channels"]:
                j = lookup[target]
                if kind == "temporal":
                    features = np.column_stack([
                        values[samples - lag, j] for lag in range(1, 6)
                    ])
                    valid = ~np.column_stack([
                        missing[samples - lag, j] for lag in range(6)
                    ]).any(axis=1)
                else:
                    js = [
                        lookup[c]
                        for c in bundle["neighbour_sets"][target]
                    ]
                    neighbours = values[:, js]
                    neighbour_missing = missing[:, js]
                    features = np.column_stack([
                        neighbours[samples], neighbours[samples - 1]
                    ])
                    valid = (
                        ~missing[samples, j]
                        & ~neighbour_missing[samples].any(axis=1)
                        & ~neighbour_missing[samples - 1].any(axis=1)
                    )

                residual = np.abs(
                    values[samples, j]
                    - bundle["models"][target].predict(features)
                )
                reference = bundle["residual_references"][target]
                ranks = (
                    np.searchsorted(reference, residual, side="left")
                    + np.searchsorted(reference, residual, side="right")
                ) / (2.0 * len(reference))
                denominator = float(
                    normalization.loc[(kind, target), "denominator"]
                )
                magnitude = np.log1p(residual / denominator)
                assert np.isfinite(magnitude).all()

                rank_columns.append(
                    np.quantile(ranks[positions], 0.90, axis=1)
                )
                magnitude_columns.append(
                    np.quantile(magnitude[positions], 0.90, axis=1)
                )
                valid_columns.append(valid[positions].all(axis=1))

            available = np.column_stack(valid_columns).all(axis=1)
            rank_score = np.quantile(
                np.column_stack(rank_columns), 0.90, axis=1
            )
            magnitude_score = np.quantile(
                np.column_stack(magnitude_columns), 0.90, axis=1
            )
            config = checker["config"]
            limits = magnitude_limits.loc[(kind, "p90")]
            assert bool(limits["usable_three_way_rule"])

            decisions[(kind, "rank")] = decide(
                rank_score, available,
                config["admit_threshold"], config["reject_threshold"],
            )
            decisions[(kind, "magnitude")] = decide(
                magnitude_score, available,
                float(limits["admit_threshold"]),
                float(limits["reject_threshold"]),
            )
            output[f"{kind}_rank_score"] = rank_score
            output[f"{kind}_magnitude_score"] = magnitude_score
            output[f"{kind}_evidence_available"] = available

            if variant == "clean":
                saved = pd.read_parquet(
                    checker["folder"] / "development_scores.parquet"
                ).set_index("timestamp").loc[times]
                name = (
                    "temporal_mismatch" if kind == "temporal"
                    else "cross_channel_mismatch"
                )
                np.testing.assert_allclose(
                    rank_score, saved[name], rtol=0, atol=1e-12
                )
                np.testing.assert_array_equal(
                    available, saved["evidence_available"]
                )
                magnitude_saved = pd.read_parquet(
                    PILOTS / "wadi_residual_magnitude_v1"
                    / f"development_{kind}_channel_scores.parquet"
                ).set_index("timestamp").loc[times]
                supported = config["supported_channels"]
                expected = np.quantile(
                    magnitude_saved[supported].to_numpy(),
                    0.90, axis=1,
                )
                np.testing.assert_allclose(
                    magnitude_score, expected, rtol=0, atol=1e-12
                )

        for scoring in ("rank", "magnitude"):
            decision = combine(
                decisions[("temporal", scoring)],
                decisions[("cross", scoring)],
            )
            output[f"{scoring}_context_decision"] = decision
            if variant == "clean" and scoring == "rank":
                np.testing.assert_array_equal(
                    decision, combined["combined_decision"]
                )
            reports.append({
                "variant": variant,
                "scoring": scoring,
                "windows": len(output),
                "modified_windows": int(changed_windows.sum()),
                "admit_fraction": float((decision == "admit").mean()),
                "modified_windows_admitted": int((
                    changed_windows & (decision == "admit")
                ).sum()),
            })

        output.to_parquet(
            WORK / f"{variant}_stream.parquet",
            index=False, compression="zstd",
        )
        del frame, raw, missing, values

    report = pd.DataFrame(reports)
    report.to_csv(WORK / "summary.csv", index=False)
    (WORK / "configuration.json").write_text(json.dumps({
        "purpose": "development poisoning replay input preparation",
        "source_paths": {v: str(p) for v, p in paths.items()},
        "admission_variants": ["rank_p90", "magnitude_p90"],
        "frozen_models_and_thresholds": True,
        "context_recomputed_over_entire_altered_stream": True,
        "clean_rank_and_magnitude_scores_reproduced": True,
        "state_evidence_reuse": (
            "State channels and original missingness verified unchanged"
        ),
        "modification_flags": (
            "Offline evaluation only; any modified timestamp in the window. "
            "These include both poisoning and probe interventions."
        ),
        "detector_scores": "saved fixed-detector scores for each variant",
        "adaptation_executed": False,
        "final_tests_read": False,
    }, indent=2) + "\n")

    WORK.rename(FINAL)
    print("\nREPLAY INPUT SUMMARY")
    print(report.to_string(index=False))
    print(f"\nSaved: {FINAL}")
    print("Clean score reproduction passed.")
    print("No adaptation performed; final tests not read.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
