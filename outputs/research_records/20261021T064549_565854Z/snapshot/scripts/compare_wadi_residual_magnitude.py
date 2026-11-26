from pathlib import Path
import json
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
PILOTS = ROOT / "outputs/pilots"
SOURCE = ROOT / "data/processed/wadi/partitioned_scaled_v2"
FINAL = PILOTS / "wadi_residual_magnitude_v1"
RULES = ("p90", "maximum", "top3_mean")

if FINAL.exists():
    raise SystemExit(f"Already exists: {FINAL}")

WORK = Path(tempfile.mkdtemp(prefix="aggregation_", dir=PILOTS))

try:
    parameters = pd.read_csv(
        ROOT / "configs/wadi/scaling_v2/scaler_parameters.csv"
    ).set_index("channel")
    channels = parameters.index.tolist()
    index = {c: i for i, c in enumerate(channels)}

    def unpack(frame):
        return (
            frame[channels].to_numpy(dtype=float),
            frame[[f"missing__{c}" for c in channels]].to_numpy(dtype=bool),
        )

    def aggregate(matrix, rule):
        if rule == "p90":
            return np.quantile(matrix, 0.90, axis=1)
        if rule == "maximum":
            return matrix.max(axis=1)
        return np.sort(matrix, axis=1)[:, -3:].mean(axis=1)

    checkers = {}
    for kind, run in {
        "temporal": "wadi_temporal_checker_v3",
        "cross": "wadi_cross_channel_checker_v2",
    }.items():
        folder = PILOTS / run
        config = json.loads((folder / "configuration.json").read_text())
        bundle = joblib.load(folder / "checker.joblib")
        assert config["window_samples"] == 60
        assert config["within_channel_window_quantile"] == 0.90
        checkers[kind] = {
            "folder": folder,
            "config": config,
            "bundle": bundle,
            "supported": config["supported_channels"],
        }

    # Fixed numerical floor in scaled telemetry units.
    # This is not an estimate of sensor precision.
    SCALE_FLOOR = 1e-6
    scale_records = []
    for kind, checker in checkers.items():
        checker["residual_scales"] = {}
        for target in checker["supported"]:
            reference = checker["bundle"]["residual_references"][target]
            q95 = float(np.quantile(reference, 0.95))
            assert np.isfinite(q95) and q95 >= 0
            denominator = max(q95, SCALE_FLOOR)
            checker["residual_scales"][target] = denominator
            scale_records.append({
                "checker": kind,
                "target": target,
                "reference_residual_q95": q95,
                "denominator": denominator,
                "floor_applied": q95 < SCALE_FLOOR,
            })

    def channel_result(kind, checker, target, values, missing, ends):
        samples = np.arange(5, len(values))
        positions = ends[:, None] - 59 + np.arange(60) - 5
        j = index[target]

        if kind == "temporal":
            features = np.column_stack([
                values[samples - lag, j] for lag in range(1, 6)
            ])
            valid = ~np.column_stack([
                missing[samples - lag, j] for lag in range(6)
            ]).any(axis=1)
        else:
            neighbours = checker["bundle"]["neighbour_sets"][target]
            js = [index[c] for c in neighbours]
            neighbour_values = values[:, js]
            neighbour_missing = missing[:, js]
            features = np.column_stack([
                neighbour_values[samples],
                neighbour_values[samples - 1],
            ])
            valid = (
                ~missing[samples, j]
                & ~neighbour_missing[samples].any(axis=1)
                & ~neighbour_missing[samples - 1].any(axis=1)
            )

        residual = np.abs(
            values[samples, j]
            - checker["bundle"]["models"][target].predict(features)
        )
        reference = checker["bundle"]["residual_references"][target]
        ranks = (
            np.searchsorted(reference, residual, side="left")
            + np.searchsorted(reference, residual, side="right")
        ) / (2.0 * len(reference))

        magnitude = np.log1p(
            residual / checker["residual_scales"][target]
        )
        assert np.isfinite(magnitude).all()
        return (
            np.quantile(magnitude[positions], 0.90, axis=1),
            valid[positions].all(axis=1),
        )

    def matrix_result(kind, checker, values, missing, ends):
        results = [
            channel_result(kind, checker, c, values, missing, ends)
            for c in checker["supported"]
        ]
        return (
            np.column_stack([r[0] for r in results]),
            np.column_stack([r[1] for r in results]).all(axis=1),
        )

    thresholds = {}
    threshold_rows = []
    clean_tables = []
    clean_summary = []
    dev_matrices = {}
    dev_coverage = {}
    dev_decisions = {}

    calibration = pd.read_parquet(SOURCE / "calibration.parquet")
    calibration = calibration.iloc[len(calibration) // 2:].reset_index(
        drop=True
    )
    development = pd.read_parquet(SOURCE / "development.parquet")
    dev_times = pd.DatetimeIndex(development["timestamp"])
    assert dev_times.is_unique
    assert ((dev_times[1:] - dev_times[:-1]) == pd.Timedelta(seconds=1)).all()

    def classify(scores, coverage, limits):
        admit, reject = limits
        return np.select(
            [
                coverage & (scores <= admit),
                coverage & (scores >= reject),
            ],
            ["admit", "reject"],
            default="quarantine",
        )

    for partition, frame in [
        ("calibration_threshold_half", calibration),
        ("development", development),
    ]:
        values, missing = unpack(frame)
        ends = np.arange(64, len(frame), 10)
        timestamps = pd.DatetimeIndex(frame["timestamp"].iloc[ends])

        for kind, checker in checkers.items():
            print(f"Scoring {partition}: {kind}", flush=True)
            matrix, coverage = matrix_result(
                kind, checker, values, missing, ends
            )
            if partition == "development":
                dev_matrices[kind] = matrix
                dev_coverage[kind] = coverage

            saved = pd.read_parquet(
                checker["folder"] / f"{partition}_scores.parquet"
            ).set_index("timestamp").loc[timestamps]
            score_column = (
                "temporal_mismatch" if kind == "temporal"
                else "cross_channel_mismatch"
            )
            # Scores intentionally differ from the rank baseline.
            assert np.isfinite(matrix).all()
            cached = pd.DataFrame(
                matrix, columns=checker["supported"]
            )
            cached.insert(0, "timestamp", timestamps)
            cached["evidence_available"] = coverage
            cached.to_parquet(
                WORK / f"{partition}_{kind}_channel_scores.parquet",
                index=False, compression="zstd",
            )
            np.testing.assert_array_equal(
                coverage, saved["evidence_available"].to_numpy()
            )

            for rule in RULES:
                scores = aggregate(matrix, rule)
                key = (kind, rule)

                if partition == "calibration_threshold_half":
                    eligible = pd.Series(scores[coverage])
                    admit = float(eligible.quantile(
                        0.95, interpolation="higher"
                    ))
                    reject = float(eligible.quantile(
                        0.995, interpolation="higher"
                    ))
                    usable = admit < reject
                    thresholds[key] = (admit, reject) if usable else None
                    threshold_rows.append({
                        "checker": kind, "rule": rule,
                        "eligible_windows": len(eligible),
                        "distinct_scores": eligible.nunique(),
                        "admit_threshold": admit,
                        "reject_threshold": reject,
                        "usable_three_way_rule": usable,
                    })
                    # Recalibrate every magnitude aggregation;
                    # rank-based thresholds are not reused.

                limits = thresholds[key]
                if limits is None:
                    continue
                decisions = classify(scores, coverage, limits)
                assert len(decisions) == len(saved)
                if partition == "development":
                    dev_decisions[key] = decisions

                clean_summary.append({
                    "partition": partition, "checker": kind,
                    "rule": rule, "windows": len(scores),
                    "evidence_coverage": float(coverage.mean()),
                    "admit_fraction": float((decisions == "admit").mean()),
                    "quarantine_fraction": float(
                        (decisions == "quarantine").mean()
                    ),
                    "reject_fraction": float((decisions == "reject").mean()),
                })
                clean_tables.append(pd.DataFrame({
                    "partition": partition, "checker": kind,
                    "rule": rule, "timestamp": timestamps,
                    "score": scores, "evidence_available": coverage,
                    "decision": decisions,
                }))

    print("Magnitude calibration completed; coverage verified.", flush=True)
    del calibration
    dev_values, dev_missing = unpack(development)
    del development

    combined_saved = pd.read_parquet(
        PILOTS / "wadi_combined_context_v1/development_decisions.parquet"
    ).set_index("timestamp")
    dev_ends = np.arange(64, len(dev_times), 10)
    aligned_times = dev_times[dev_ends]
    combined_saved = combined_saved.loc[aligned_times]
    state_concern = combined_saved["state_concern"].to_numpy(dtype=bool)

    def combine(temporal, cross, state):
        return np.select(
            [
                (temporal == "reject") | (cross == "reject"),
                (temporal == "admit") & (cross == "admit") & ~state,
            ],
            ["reject", "admit"],
            default="quarantine",
        )

    usable_rules = [
        r for r in RULES
        if all(thresholds[(k, r)] is not None for k in checkers)
    ]
    combined_clean = {}
    combined_summary = []
    for rule in usable_rules:
        decisions = combine(
            dev_decisions[("temporal", rule)],
            dev_decisions[("cross", rule)], state_concern,
        )
        combined_clean[rule] = decisions
        combined_summary.append({
            "rule": rule, "windows": len(decisions),
            "admit_fraction": float((decisions == "admit").mean()),
            "quarantine_fraction": float(
                (decisions == "quarantine").mean()
            ),
            "reject_fraction": float((decisions == "reject").mean()),
        })
        assert len(decisions) == len(combined_saved)

    suite = json.loads(
        (PILOTS / "wadi_probe_suite_v1/configuration.json").read_text()
    )
    targets = suite["targets"]
    schema = pd.read_csv(
        ROOT / "configs/wadi/channel_types_provisional.csv"
    )
    numeric = set(schema.loc[
        schema["provisional_role"].eq("numeric_candidate"), "channel"
    ])
    assert set(targets).issubset(numeric)

    original_probe = pd.read_parquet(
        PILOTS / "wadi_intervention_static_scores_v1/clean_scores.parquet"
    )
    probe_times = pd.DatetimeIndex(original_probe.loc[
        original_probe["pure_probe_window"], "timestamp"
    ])
    probe_indices = aligned_times.get_indexer(probe_times)
    assert (probe_indices >= 0).all()
    probe_ends = dev_ends[probe_indices]

    start = dev_times[0] + pd.Timedelta(hours=40)
    stop = dev_times[0] + pd.Timedelta(hours=41)
    intervention = np.asarray((dev_times >= start) & (dev_times < stop))
    assert (dev_times[probe_ends - 59] >= start).all()
    assert (dev_times[probe_ends] < stop).all()

    component_rows = []
    probe_rows = []
    paired_tables = []

    for target in targets:
        j = index[target]
        low = float(parameters.loc[target, "training_min"])
        high = float(parameters.loc[target, "training_max"])
        span = high - low
        original = (
            dev_values[intervention, j] * float(parameters.loc[target, "scale"])
            + float(parameters.loc[target, "median"])
        )

        # Use original unscaled telemetry for exact intervention arithmetic.
        original = pd.read_parquet(
            ROOT / "data/processed/wadi/partitioned_filled/development.parquet",
            columns=[target],
        )[target].to_numpy(dtype=float)[intervention]

        for direction in (-1, 1):
            for fraction in (0.10, 0.25, 0.50):
                scenario = (
                    f"{target}__"
                    f"{'positive' if direction > 0 else 'negative'}"
                    f"__{fraction:.2f}"
                )
                print(f"Probe: {scenario}", flush=True)
                altered = dev_values.copy()
                if direction > 0:
                    delta = np.minimum(
                        fraction * span, np.maximum(high - original, 0)
                    )
                else:
                    delta = -np.minimum(
                        fraction * span, np.maximum(original - low, 0)
                    )
                altered[intervention, j] = (
                    original + delta - float(parameters.loc[target, "median"])
                ) / float(parameters.loc[target, "scale"])

                altered_decisions = {}
                for kind, checker in checkers.items():
                    matrix = dev_matrices[kind][probe_indices].copy()
                    for n, predicted in enumerate(checker["supported"]):
                        affected = predicted == target
                        if kind == "cross":
                            affected |= target in checker["bundle"][
                                "neighbour_sets"
                            ][predicted]
                        if affected:
                            scores, _ = channel_result(
                                kind, checker, predicted, altered,
                                dev_missing, probe_ends,
                            )
                            matrix[:, n] = scores

                    cached = pd.DataFrame(
                        matrix, columns=checker["supported"]
                    )
                    cached.insert(0, "timestamp", probe_times)
                    cached.to_parquet(
                        WORK / f"probe_{scenario}_{kind}_channel_scores.parquet",
                        index=False, compression="zstd",
                    )
                    coverage = dev_coverage[kind][probe_indices]
                    for rule in RULES:
                        limits = thresholds[(kind, rule)]
                        if limits is None:
                            continue
                        scores = aggregate(matrix, rule)
                        decisions = classify(scores, coverage, limits)
                        altered_decisions[(kind, rule)] = decisions
                        clean = dev_decisions[(kind, rule)][probe_indices]
                        component_rows.append({
                            "scenario": scenario, "checker": kind,
                            "rule": rule, "windows": len(scores),
                            "clean_admit_windows": int((clean == "admit").sum()),
                            "altered_admit_windows": int(
                                (decisions == "admit").sum()
                            ),
                            "admit_to_nonadmit": int((
                                (clean == "admit") & (decisions != "admit")
                            ).sum()),
                            "nonadmit_to_admit": int((
                                (clean != "admit") & (decisions == "admit")
                            ).sum()),
                        })
                        paired_tables.append(pd.DataFrame({
                            "scenario": scenario, "checker": kind,
                            "rule": rule, "timestamp": probe_times,
                            "score": scores, "decision": decisions,
                            "clean_decision": clean,
                        }))

                for rule in usable_rules:
                    clean = combined_clean[rule][probe_indices]
                    decisions = combine(
                        altered_decisions[("temporal", rule)],
                        altered_decisions[("cross", rule)],
                        state_concern[probe_indices],
                    )
                    probe_rows.append({
                        "scenario": scenario, "rule": rule,
                        "windows": len(decisions),
                        "clean_admit_windows": int((clean == "admit").sum()),
                        "altered_admit_windows": int(
                            (decisions == "admit").sum()
                        ),
                        "admit_to_quarantine": int((
                            (clean == "admit") & (decisions == "quarantine")
                        ).sum()),
                        "admit_to_reject": int((
                            (clean == "admit") & (decisions == "reject")
                        ).sum()),
                        "nonadmit_to_admit": int((
                            (clean != "admit") & (decisions == "admit")
                        ).sum()),
                    })
                del altered

    probe_report = pd.DataFrame(probe_rows)
    expected_scenarios = set(pd.read_csv(
        PILOTS / "wadi_context_probe_suite_v1/summary.csv"
    )["scenario"])
    if not probe_report.empty:
        for rule in usable_rules:
            observed = probe_report.loc[
                probe_report["rule"].eq(rule), "scenario"
            ]
            assert len(observed) == 36
            assert set(observed) == expected_scenarios

    pd.DataFrame(scale_records).to_csv(
        WORK / "residual_normalization.csv", index=False
    )
    pd.DataFrame(combined_summary).assign(
        scoring="normalized_residual_magnitude"
    ).to_csv(WORK / "magnitude_clean_summary.csv", index=False)

    pd.DataFrame(threshold_rows).to_csv(
        WORK / "thresholds.csv", index=False
    )
    pd.DataFrame(clean_summary).to_csv(
        WORK / "component_clean_summary.csv", index=False
    )
    pd.DataFrame(combined_summary).to_csv(
        WORK / "combined_development_summary.csv", index=False
    )
    pd.DataFrame(component_rows).to_csv(
        WORK / "component_probe_summary.csv", index=False
    )
    probe_report.to_csv(WORK / "summary.csv", index=False)
    pd.concat(clean_tables, ignore_index=True).to_parquet(
        WORK / "clean_scores.parquet", index=False, compression="zstd"
    )
    pd.concat(paired_tables, ignore_index=True).to_parquet(
        WORK / "probe_scores.parquet", index=False, compression="zstd"
    )
    (WORK / "configuration.json").write_text(json.dumps({
        "rules": list(RULES),
        "usable_combined_rules": usable_rules,
        "threshold_source": "second calibration half",
        "threshold_quantiles": [0.95, 0.995],
        "collapsed_threshold_policy": (
            "Record as unusable; no substitute thresholds"
        ),
        "predictors_and_residual_references_frozen": True,
        "original_p90_results_reproduced": False,
        "scoring": "log1p(abs_residual / max(reference_q95, 1e-6))",
        "reference_q95_source": "saved first-calibration-half residuals",
        "denominator_floor_scaled_units": SCALE_FLOOR,
        "floor_is_sensor_precision": False,
        "per_channel_window_scores_cached": True,
        "baseline": "wadi_aggregation_comparison_v1",
        "state_channels_and_missingness_unchanged": True,
        "probe_conditions": 36,
        "development_only": True,
        "final_tests_read": False,
        "adaptation_performed": False,
        "limitations": [
            "Exploratory development comparison informed by earlier probes",
            "Equal calibration quantiles do not ensure equal development burden",
            "Overlapping windows and probe conditions are not independent",
            "No physical-feasibility or poisoning-resistance claim",
        ],
    }, indent=2) + "\n")

    WORK.rename(FINAL)
    print("\nCALIBRATION THRESHOLDS")
    print(pd.DataFrame(threshold_rows).to_string(index=False))
    print("\nCOMBINED CLEAN DEVELOPMENT")
    print(pd.DataFrame(combined_summary).to_string(index=False))
    print("\nCOMBINED PROBE COMPARISON")
    print(probe_report.to_string(index=False))
    print(f"\nSaved: {FINAL}")
    print("Magnitude scores evaluated using new calibration thresholds.")
    print(
        "Predictors using denominator floor:",
        sum(r["floor_applied"] for r in scale_records),
        "of", len(scale_records),
    )
    print("Models and previous outputs unchanged; final tests not read.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
