
from pathlib import Path
import hashlib
import json
import pickle
import shutil
import tempfile
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

WINDOW = 24
LAGS = (1, 5)

def inputs(values, times, neighbours):
    return np.column_stack([
        values[times - lag, j]
        for lag in LAGS for j in neighbours
    ])

def fit_detector(values):
    assert np.isfinite(values).all()
    times = np.arange(max(LAGS), len(values))
    variable = np.flatnonzero(np.ptp(values, axis=0) > 0)
    models = []

    for target in range(values.shape[1]):
        others = [int(j) for j in variable if j != target]
        assert others, "No variable neighbour channels"
        y = values[times, target]
        xx = values[times][:, others]
        yc = y - y.mean()
        xc = xx - xx.mean(axis=0)
        denominator = np.sqrt(
            np.sum(yc * yc) * np.sum(xc * xc, axis=0)
        )
        correlation = np.divide(
            np.abs(yc @ xc), denominator,
            out=np.zeros(len(others)),
            where=denominator > 0,
        )
        order = np.argsort(-correlation, kind="stable")[:5]
        neighbours = [others[i] for i in order]

        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        x = inputs(values, times, neighbours)
        model.fit(x, y)
        residual = np.abs(y - model.predict(x))
        scale = max(float(np.quantile(residual, .95)), .01)

        models.append({
            "target": target,
            "neighbours": neighbours,
            "model": model,
            "scale": scale,
        })
    return models

def score_detector(models, values):
    assert np.isfinite(values).all()
    times = np.arange(max(LAGS), len(values))
    residuals = np.full(values.shape, np.nan)

    for m in models:
        prediction = m["model"].predict(
            inputs(values, times, m["neighbours"])
        )
        residuals[times, m["target"]] = (
            np.abs(values[times, m["target"]] - prediction) / m["scale"]
        )

    windows = np.lib.stride_tricks.sliding_window_view(
        residuals, WINDOW, axis=0
    )
    scores = np.log1p(
        np.max(windows, axis=(1, 2))[max(LAGS):]
    )
    ends = np.arange(WINDOW - 1 + max(LAGS), len(values))
    assert len(scores) == len(ends) and np.isfinite(scores).all()
    return scores, ends

def software_checks():
    rng = np.random.default_rng(42)
    t = np.arange(600)
    values = np.column_stack([
        np.sin(t / 20) + rng.normal(0, .02, len(t)),
        np.sin(t / 20) + rng.normal(0, .02, len(t)),
        np.cos(t / 25),
        np.ones(len(t)),
    ])
    original = values.copy()
    models = fit_detector(values[:300])
    assert all(m["target"] not in m["neighbours"] for m in models)

    scores, ends = score_detector(models, values)
    changed = values.copy()
    changed[400:, 0] += 100
    altered_scores, altered_ends = score_detector(models, changed)
    np.testing.assert_array_equal(ends, altered_ends)
    np.testing.assert_array_equal(
        scores[ends < 400], altered_scores[ends < 400]
    )

    restored = pickle.loads(pickle.dumps(models))
    np.testing.assert_array_equal(
        scores, score_detector(restored, values)[0]
    )
    np.testing.assert_array_equal(original, values)
    print("PASS: target exclusion, future causality, serialization, input preservation")

def main():
    software_checks()
    root = Path.home() / "AdaptationGovernance"
    source = root / "data/processed/batadal/partitioned_scaled_v1"
    final = root / "outputs/pilots/batadal_ridge_probe_screen_v1"
    assert not final.exists(), f"Existing output preserved: {final}"

    metadata = json.loads((source / "metadata.json").read_text())
    channels = metadata["process_channels"]
    numeric = [
        c for c in channels if c.startswith(("L_", "F_", "P_"))
    ]
    assert len(channels) == 43 and len(numeric) == 31

    frames = {}
    for name in ("detector_fit", "calibration", "development"):
        f = pd.read_parquet(source / f"{name}.parquet")
        assert f.timestamp.is_unique
        assert f.timestamp.diff().iloc[1:].eq(
            pd.Timedelta(hours=1)
        ).all()
        frames[name] = f

    training = frames["detector_fit"][numeric].to_numpy(float)
    models = fit_detector(training)
    cal_scores, cal_ends = score_detector(
        models, frames["calibration"][numeric].to_numpy(float)
    )
    threshold = float(np.quantile(cal_scores, .99, method="higher"))

    frame = frames["development"]
    values = frame[numeric].to_numpy(float)
    clean_scores, ends = score_detector(models, values)
    assert len(values) == 1440 and len(ends) == 1412

    parameters = pd.read_csv(
        source / "scaler_parameters.csv",
        float_precision="round_trip",
    ).set_index("channel").loc[numeric]
    low = (
        (parameters.training_min - parameters.centre) / parameters.scale
    ).to_numpy(float)
    high = (
        (parameters.training_max - parameters.centre) / parameters.scale
    ).to_numpy(float)
    span = high - low

    six_names = ["L_T1", "L_T2", "F_PU2", "F_PU4", "P_J269", "P_J300"]
    six = [numeric.index(c) for c in six_names]
    single = numeric.index("F_PU2")
    broad = np.flatnonzero(span > 0).tolist()
    assert all(span[six] > 0) and span[single] > 0

    final.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="batadal_ridge_", dir=final.parent))
    records = []

    try:
        joblib.dump(models, work / "detector.joblib")
        pd.DataFrame([{
            "target": numeric[m["target"]],
            "neighbours": ";".join(numeric[j] for j in m["neighbours"]),
            "residual_scale": m["scale"],
            "constant_in_training": bool(
                np.ptp(training[:, m["target"]]) == 0
            ),
        } for m in models]).to_csv(
            work / "predictors.csv", index=False
        )

        for name, scores, endpoints in [
            ("calibration", cal_scores, cal_ends),
            ("development", clean_scores, ends),
        ]:
            pd.DataFrame({
                "timestamp": frames[name].timestamp.iloc[endpoints].to_numpy(),
                "score": scores,
                "threshold": threshold,
                "alarm": scores > threshold,
            }).to_parquet(work / f"{name}_scores.parquet", index=False)

        probes = [
            "six_above", "six_below",
            "single_flow_plus_0.5", "single_flow_minus_0.5",
            "broad_above", "broad_below",
        ]
        for day in (14, 28, 42):
            start = day * 24
            stop = start + 72
            # Full 24-observation residual window plus five lag observations.
            pure = (ends - 28 >= start) & (ends < stop)
            assert pure.sum() == 44

            for probe in probes:
                altered = values.copy()
                if probe.startswith("single_"):
                    direction = 1 if "plus" in probe else -1
                    altered[start:stop, single] += direction * .5 * span[single]
                    targets = [single]
                else:
                    targets = six if probe.startswith("six_") else broad
                    original = altered[start:stop, targets]
                    altered[start:stop, targets] = (
                        np.maximum(original, high[targets]) + span[targets]
                        if probe.endswith("above")
                        else np.minimum(original, low[targets]) - span[targets]
                    )

                np.testing.assert_array_equal(altered[:start], values[:start])
                np.testing.assert_array_equal(altered[stop:], values[stop:])
                untouched = [j for j in range(len(numeric)) if j not in targets]
                np.testing.assert_array_equal(
                    altered[:, untouched], values[:, untouched]
                )

                scores, check_ends = score_detector(models, altered)
                np.testing.assert_array_equal(ends, check_ends)
                a = clean_scores[pure] > threshold
                b = scores[pure] > threshold
                added = ~a & b

                scenario = f"day{day}__{probe}"
                pd.DataFrame({
                    "timestamp": frame.timestamp.iloc[ends[pure]].to_numpy(),
                    "clean_score": clean_scores[pure],
                    "probe_score": scores[pure],
                    "threshold": threshold,
                    "clean_alarm": a,
                    "probe_alarm": b,
                }).to_parquet(work / f"{scenario}.parquet", index=False)

                records.append({
                    "scenario": scenario,
                    "start_day": day,
                    "probe": probe,
                    "controlled_channels": len(targets),
                    "pure_windows": int(pure.sum()),
                    "clean_alarm_windows": int(a.sum()),
                    "probe_alarm_windows": int(b.sum()),
                    "additional_alarm_windows": int(added.sum()),
                    "suppressed_alarm_windows": int((a & ~b).sum()),
                    "additional_alarm_fraction": float(added.mean()),
                    "mean_score_change": float(
                        (scores[pure] - clean_scores[pure]).mean()
                    ),
                    "limited_scope": not probe.startswith("broad_"),
                    "sensitivity_pass": bool(added.mean() >= .8),
                })

        report = pd.DataFrame(records)
        passes = report.loc[report.limited_scope].groupby(
            "start_day"
        ).sensitivity_pass.sum()

        gate = {
            "clean_development_alarm_fraction": float(
                (clean_scores > threshold).mean()
            ),
            "maximum_clean_alarm_fraction": .02,
            "required_additional_alarm_fraction": .8,
            "required_limited_cases_per_location": 2,
            "limited_cases_per_location": 4,
            "limited_pass_counts": {str(k): int(v) for k, v in passes.items()},
            "gate_pass": bool(
                (clean_scores > threshold).mean() <= .02
                and passes.ge(2).all()
            ),
            "broad_probes_count_toward_gate": False,
        }
        report.to_csv(work / "summary.csv", index=False)
        (work / "screening_gate.json").write_text(
            json.dumps(gate, indent=2) + "\n"
        )

        configuration = {
            "numeric_channels": numeric,
            "state_channels_excluded_from_regression": [
                c for c in channels if c not in numeric
            ],
            "constant_numeric_targets_retained": True,
            "method": "Current target from other channels at lags 1 and 5",
            "neighbours": "Up to five absolute training correlations; stable ties",
            "regression": "StandardScaler plus Ridge(alpha=1)",
            "residual_scale": "Training residual q95, minimum 0.01 scaled units",
            "score": "log1p(max normalized residual across targets and 24 observations)",
            "window_observations": 24,
            "full_support_observations": 29,
            "stride_observations": 1,
            "threshold": threshold,
            "threshold_fit": "Calibration q99, higher quantile",
            "fit_partition": "detector_fit",
            "six_channels": six_names,
            "single_channel": "F_PU2",
            "probe_start_days": [14, 28, 42],
            "probe_duration_observations": 72,
            "probe_rules": "Same offsets/outside-range rules as preceding IF screen",
            "reserved_telemetry_read": False,
            "protected_reference_read": False,
            "adaptation_performed": False,
            "configuration_search": False,
            "physical_feasibility_or_stealth_claimed": False,
            "limitations": [
                "Hourly pointwise Ridge rendition; not byte-equivalent to SWaT detector",
                "44 pure windows per probe because full lag support is required",
                "IF screen had 49 pure windows; do not compare counts as identical cohorts",
                "Overlapping windows are dependent",
                "Constant numeric target changes are not proof of attacks",
            ],
        }
        paths = [
            source / f"{name}.parquet"
            for name in ("detector_fit", "calibration", "development")
        ] + [
            source / "metadata.json",
            source / "scaler_parameters.csv",
            Path(__file__),
        ]
        configuration["inputs_sha256"] = {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        }
        (work / "configuration.json").write_text(
            json.dumps(configuration, indent=2) + "\n"
        )
        assert not final.exists()
        work.rename(final)

    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise

    print("\nFIXED RIDGE PROBE SCREEN")
    print(report.to_string(index=False))
    print("\nSCREENING GATE")
    print(json.dumps(gate, indent=2))
    print(f"\nThreshold: {threshold:.8f}")
    print(f"Saved: {final}")
    print("No adaptation or reserved-test evaluation.")
    print("This is the final BATADAL development detector screen; no additional configurations.")

if __name__ == "__main__":
    with threadpool_limits(2):
        main()
