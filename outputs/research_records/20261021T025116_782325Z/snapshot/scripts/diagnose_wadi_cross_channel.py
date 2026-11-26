from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
SOURCE = ROOT / "data/processed/wadi/partitioned_scaled_v2"
FOLDER = ROOT / "outputs/pilots/wadi_cross_channel_checker_v1"

saved = joblib.load(FOLDER / "checker.joblib")
models = saved["models"]
neighbours = saved["neighbour_sets"]
references = saved["residual_references"]

required = sorted(
    set(models)
    | {c for group in neighbours.values() for c in group}
)
columns = required + [f"missing__{c}" for c in required]

context = pd.read_parquet(
    SOURCE / "context_fit.parquet", columns=columns
)
medians = {}
for channel in models:
    observed = ~context[f"missing__{channel}"]
    medians[channel] = float(
        context.loc[observed, channel].median()
    )
del context

records = []

for partition in ("calibration", "development"):
    frame = pd.read_parquet(
        SOURCE / f"{partition}.parquet", columns=columns
    )
    if partition == "calibration":
        frame = frame.iloc[len(frame) // 2:].reset_index(drop=True)

    endpoints = np.arange(5, len(frame), 10)

    for target, model in models.items():
        inputs = neighbours[target]
        needed = [target] + inputs

        missing = frame[
            [f"missing__{c}" for c in needed]
        ].to_numpy(dtype=bool)

        valid = (
            ~missing[endpoints, 0]
            & ~missing[endpoints, 1:].any(axis=1)
            & ~missing[endpoints - 1, 1:].any(axis=1)
        )
        selected = endpoints[valid]

        values = frame[inputs].to_numpy(dtype=float)
        x = np.column_stack([
            values[selected],
            values[selected - 1],
        ])
        actual = frame[target].to_numpy(dtype=float)[selected]
        predicted = model.predict(x)

        residual = np.abs(actual - predicted)
        mse = float(np.mean((actual - predicted) ** 2))
        baseline_mse = float(np.mean(
            (actual - medians[target]) ** 2
        ))

        skill = (
            1.0 - mse / baseline_mse
            if baseline_mse > 0 else np.nan
        )

        reference = references[target]
        ranks = (
            np.searchsorted(reference, residual, side="left")
            + np.searchsorted(reference, residual, side="right")
        ) / (2.0 * len(reference))

        records.append({
            "partition": partition,
            "target": target,
            "neighbours": ";".join(inputs),
            "samples": len(selected),
            "prediction_mse": mse,
            "constant_baseline_mse": baseline_mse,
            "skill_vs_context_median": skill,
            "median_residual_rank": float(np.median(ranks)),
            "fraction_rank_above_099": float((ranks > 0.99).mean()),
            "fraction_above_reference_max": float(
                (residual > reference[-1]).mean()
            ),
        })

    del frame

report = pd.DataFrame(records)
destination = ROOT / "outputs/audit/wadi_cross_channel_quality.csv"
report.to_csv(destination, index=False)

for partition in ("calibration", "development"):
    subset = report[report["partition"].eq(partition)]

    print(f"\n{partition.upper()}")
    print(
        "Predictors worse than constant baseline:",
        int(subset["skill_vs_context_median"].lt(0).sum()),
    )
    print(
        "Undefined skill (zero baseline error):",
        int(subset["skill_vs_context_median"].isna().sum()),
    )

    print("\nHighest frequency of large residual ranks:")
    print(
        subset.sort_values(
            "fraction_rank_above_099", ascending=False
        ).head(10)[[
            "target",
            "skill_vs_context_median",
            "median_residual_rank",
            "fraction_rank_above_099",
            "fraction_above_reference_max",
            "neighbours",
        ]].to_string(index=False)
    )

print(f"\nSaved: {destination}")
print("No models, neighbour sets, or thresholds changed.")
