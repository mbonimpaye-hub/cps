from pathlib import Path
import json
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
PILOTS = ROOT / "outputs/pilots"
FINAL = PILOTS / "wadi_context_probe_suite_v1"

if FINAL.exists():
    raise SystemExit(f"Already exists: {FINAL}")

WORK = Path(tempfile.mkdtemp(prefix="context_probes_", dir=PILOTS))

try:
    parameters = pd.read_csv(
        ROOT / "configs/wadi/scaling_v2/scaler_parameters.csv"
    ).set_index("channel")
    channels = parameters.index.tolist()
    column = {c: i for i, c in enumerate(channels)}

    suite_config = json.loads(
        (PILOTS / "wadi_probe_suite_v1/configuration.json").read_text()
    )
    targets = suite_config["targets"]
    assert len(targets) == 6

    frame = pd.read_parquet(
        ROOT / "data/processed/wadi/partitioned_filled/development.parquet"
    )
    times = pd.DatetimeIndex(frame["timestamp"])
    assert times.is_unique and times.is_monotonic_increasing
    assert ((times[1:] - times[:-1]) == pd.Timedelta(seconds=1)).all()

    raw = frame[channels].to_numpy(dtype=float)
    missing = frame[
        [f"missing__{c}" for c in channels]
    ].to_numpy(dtype=bool)
    centres = parameters["median"].to_numpy(dtype=float)
    scales = parameters["scale"].to_numpy(dtype=float)
    values = (raw - centres) / scales
    assert np.isfinite(values).all()
    del frame

    probe_start = times[0] + pd.Timedelta(hours=40)
    probe_stop = times[0] + pd.Timedelta(hours=41)
    intervention = np.asarray((times >= probe_start) & (times < probe_stop))

    previous = pd.read_parquet(
        PILOTS / "wadi_intervention_static_scores_v1/clean_scores.parquet"
    )
    probe_times = pd.DatetimeIndex(
        previous.loc[previous["pure_probe_window"], "timestamp"]
    )
    ends = times.get_indexer(probe_times)
    starts = ends - 59
    assert (ends >= 0).all() and (starts >= 5).all()
    assert (times[starts] >= probe_start).all()
    assert (times[ends] < probe_stop).all()
    positions = starts[:, None] + np.arange(60) - 5
    sample_endpoints = np.arange(5, len(times))

    # State values and missingness are unchanged by these numeric probes.
    schema = pd.read_csv(
        ROOT / "configs/wadi/channel_types_provisional.csv"
    )
    numeric = set(schema.loc[
        schema["provisional_role"].eq("numeric_candidate"), "channel"
    ])
    assert set(targets).issubset(numeric)

    combined_saved = pd.read_parquet(
        PILOTS / "wadi_combined_context_v1/development_decisions.parquet"
    ).set_index("timestamp").loc[probe_times]
    state_concern = combined_saved["state_concern"].to_numpy(dtype=bool)

    specifications = {
        "temporal": "wadi_temporal_checker_v3",
        "cross": "wadi_cross_channel_checker_v2",
    }
    checkers = {}

    def predictor_result(kind, checker, target, data):
        j = column[target]
        if kind == "temporal":
            x = np.column_stack([
                data[sample_endpoints - lag, j]
                for lag in range(1, 6)
            ])
            valid = ~np.column_stack([
                missing[sample_endpoints - lag, j]
                for lag in range(6)
            ]).any(axis=1)
        else:
            neighbours = checker["bundle"]["neighbour_sets"][target]
            js = [column[c] for c in neighbours]
            neighbour_values = data[:, js]
            x = np.column_stack([
                neighbour_values[sample_endpoints],
                neighbour_values[sample_endpoints - 1],
            ])
            neighbour_missing = missing[:, js]
            valid = (
                ~missing[sample_endpoints, j]
                & ~neighbour_missing[sample_endpoints].any(axis=1)
                & ~neighbour_missing[sample_endpoints - 1].any(axis=1)
            )

        residual = np.abs(
            data[sample_endpoints, j]
            - checker["bundle"]["models"][target].predict(x)
        )
        reference = checker["bundle"]["residual_references"][target]
        rank = (
            np.searchsorted(reference, residual, side="left")
            + np.searchsorted(reference, residual, side="right")
        ) / (2.0 * len(reference))

        return (
            np.quantile(rank[positions], 0.90, axis=1),
            valid[positions].all(axis=1),
            float(np.median(residual[positions])),
        )

    def decision(checker, matrix):
        scores = np.quantile(matrix, 0.90, axis=1)
        available = checker["coverage"]
        config = checker["config"]
        decisions = np.select(
            [
                available & (scores <= config["admit_threshold"]),
                available & (scores >= config["reject_threshold"]),
            ],
            ["admit", "reject"],
            default="quarantine",
        )
        return scores, decisions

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

    # Use full-development prediction batches to reproduce the original
    # floating-point calculations, including exact residual-rank ties.
    for kind, run in specifications.items():
        print(f"Reproducing clean {kind} scores ...", flush=True)
        folder = PILOTS / run
        checker = {
            "bundle": joblib.load(folder / "checker.joblib"),
            "config": json.loads(
                (folder / "configuration.json").read_text()
            ),
        }
        supported = checker["config"]["supported_channels"]
        checker["supported"] = supported
        assert set(supported) == set(checker["bundle"]["models"])
        results = [
            predictor_result(kind, checker, c, values)
            for c in supported
        ]
        checker["matrix"] = np.column_stack([r[0] for r in results])
        checker["coverage"] = np.column_stack(
            [r[1] for r in results]
        ).all(axis=1)
        checker["residual_medians"] = [r[2] for r in results]
        scores, decisions = decision(checker, checker["matrix"])
        checker["clean_scores"] = scores
        checker["clean_decisions"] = decisions

        saved = pd.read_parquet(
            folder / "development_scores.parquet"
        ).set_index("timestamp").loc[probe_times]
        score_column = (
            "temporal_mismatch" if kind == "temporal"
            else "cross_channel_mismatch"
        )
        np.testing.assert_allclose(
            scores, saved[score_column].to_numpy(),
            rtol=0, atol=1e-12,
        )
        np.testing.assert_array_equal(
            checker["coverage"], saved["evidence_available"].to_numpy()
        )
        np.testing.assert_array_equal(
            decisions, saved["pilot_decision"].to_numpy()
        )
        checkers[kind] = checker

    clean_combined = combine(
        checkers["temporal"]["clean_decisions"],
        checkers["cross"]["clean_decisions"],
    )
    np.testing.assert_array_equal(
        clean_combined, combined_saved["combined_decision"].to_numpy()
    )
    print("Clean scores, coverage, and decisions reproduced.", flush=True)

    summaries = []
    diagnostics = []
    paired = []

    for target in targets:
        j = column[target]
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
                print(f"Scoring {scenario}", flush=True)
                altered = values.copy()
                original = raw[intervention, j]
                if direction > 0:
                    delta = np.minimum(
                        fraction * span, np.maximum(high - original, 0)
                    )
                else:
                    delta = -np.minimum(
                        fraction * span, np.maximum(original - low, 0)
                    )
                altered[intervention, j] = (
                    original + delta - centres[j]
                ) / scales[j]

                row = {"scenario": scenario, "windows": len(ends)}
                table = pd.DataFrame({
                    "scenario": scenario, "timestamp": probe_times,
                    "clean_combined_decision": clean_combined,
                })
                decisions_by_kind = {}

                for kind, checker in checkers.items():
                    matrix = checker["matrix"].copy()
                    affected_count = 0

                    for k, predicted_target in enumerate(checker["supported"]):
                        affected = predicted_target == target
                        if kind == "cross":
                            affected |= target in checker["bundle"][
                                "neighbour_sets"
                            ][predicted_target]
                        if not affected:
                            continue

                        affected_count += 1
                        channel_scores, valid, residual_median = (
                            predictor_result(
                                kind, checker, predicted_target, altered
                            )
                        )
                        matrix[:, k] = channel_scores
                        diagnostics.append({
                            "scenario": scenario,
                            "checker": kind,
                            "predicted_target": predicted_target,
                            "manipulated_target": target,
                            "clean_median_absolute_residual_scaled": (
                                checker["residual_medians"][k]
                            ),
                            "altered_median_absolute_residual_scaled": (
                                residual_median
                            ),
                            "mean_channel_rank_change": float(
                                (channel_scores - checker["matrix"][:, k]).mean()
                            ),
                            "max_channel_rank_increase": float(
                                (channel_scores - checker["matrix"][:, k]).max()
                            ),
                        })

                    scores, decisions = decision(checker, matrix)
                    decisions_by_kind[kind] = decisions
                    row[f"{kind}_affected_predictors"] = affected_count
                    row[f"{kind}_direct_target_supported"] = (
                        target in checker["supported"]
                    )
                    row[f"{kind}_mean_score_change"] = float(
                        (scores - checker["clean_scores"]).mean()
                    )
                    row[f"{kind}_admit_to_nonadmit"] = int((
                        (checker["clean_decisions"] == "admit")
                        & (decisions != "admit")
                    ).sum())
                    table[f"{kind}_score"] = scores
                    table[f"{kind}_clean_score"] = checker["clean_scores"]
                    table[f"{kind}_decision"] = decisions
                    table[f"{kind}_clean_decision"] = (
                        checker["clean_decisions"]
                    )

                combined = combine(
                    decisions_by_kind["temporal"],
                    decisions_by_kind["cross"],
                )
                row["clean_admit_windows"] = int(
                    (clean_combined == "admit").sum()
                )
                row["altered_admit_windows"] = int((combined == "admit").sum())
                row["admit_to_quarantine"] = int((
                    (clean_combined == "admit") & (combined == "quarantine")
                ).sum())
                row["admit_to_reject"] = int((
                    (clean_combined == "admit") & (combined == "reject")
                ).sum())
                row["nonadmit_to_admit"] = int((
                    (clean_combined != "admit") & (combined == "admit")
                ).sum())
                table["combined_decision"] = combined
                summaries.append(row)
                paired.append(table)
                del altered

    report = pd.DataFrame(summaries)
    assert len(report) == 36
    static = pd.read_csv(PILOTS / "wadi_probe_suite_v1/summary.csv")
    assert set(static["scenario"]) == set(report["scenario"])
    report = report.merge(
        static[["scenario", "additional_alarm_windows"]],
        on="scenario", validate="one_to_one",
    )
    report.to_csv(WORK / "summary.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(
        WORK / "affected_predictor_diagnostics.csv", index=False
    )
    pd.concat(paired, ignore_index=True).to_parquet(
        WORK / "paired_scores.parquet", index=False, compression="zstd"
    )
    (WORK / "configuration.json").write_text(json.dumps({
        "status": "development-only contextual probe sensitivity",
        "checker_runs": specifications,
        "probe_source": "wadi_probe_suite_v1",
        "targets": targets,
        "conditions": 36,
        "probe_hours": [40, 41],
        "window_samples": 60,
        "evaluation": "Same pure probe windows as static probe suite",
        "clean_score_and_decision_reproduction_passed": True,
        "models_or_thresholds_fitted": False,
        "final_tests_read": False,
        "adaptation_performed": False,
        "state_evidence": (
            "Saved clean state concern retained because all state "
            "channels and missingness indicators are unchanged"
        ),
        "recomputation": (
            "Recompute every predictor whose target or inputs change; "
            "reuse exactly unchanged predictor outputs"
        ),
        "limitations": [
            "Synthetic telemetry interventions; physical feasibility unverified",
            "Overlapping windows are not independent samples",
            "No poisoning-success or recovery claim",
            "Residual medians use overlapping window cells",
        ],
    }, indent=2) + "\n")

    WORK.rename(FINAL)
    print("\nCONTEXTUAL PROBE SUMMARY")
    print(report[[
        "scenario", "temporal_affected_predictors",
        "cross_affected_predictors", "admit_to_quarantine",
        "admit_to_reject", "nonadmit_to_admit",
    ]].to_string(index=False))
    print(f"\nSaved to: {FINAL}")
    print("Models, thresholds, and final tests unchanged.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
