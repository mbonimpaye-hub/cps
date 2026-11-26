from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

ROOT = Path.home() / "AdaptationGovernance"
OUT = ROOT / "configs/wadi/cross_channel_qualification_v1"

if OUT.exists():
    raise SystemExit(f"Already exists: {OUT}")

types = pd.read_csv(
    ROOT / "configs/wadi/channel_types_provisional.csv"
)
channels = types.loc[
    types["provisional_role"].eq("numeric_candidate"),
    "channel",
].tolist()

columns = channels + [f"missing__{c}" for c in channels]
frame = pd.read_parquet(
    ROOT / "data/processed/wadi/partitioned_scaled_v2/context_fit.parquet",
    columns=columns,
)

n = len(frame)
cut1, cut2 = int(0.70 * n), int(0.85 * n)
blocks = [
    frame.iloc[:cut1].reset_index(drop=True),
    frame.iloc[cut1:cut2].reset_index(drop=True),
    frame.iloc[cut2:].reset_index(drop=True),
]
fit = blocks[0]

# Neighbour selection uses only the first block.
sample = fit.iloc[5::10]
observed = ~sample[
    [f"missing__{c}" for c in channels]
].any(axis=1)
selection = sample.loc[observed, channels]

variable = [
    c for c in channels if selection[c].nunique() > 1
]
correlation = selection[variable].corr().abs()

def examples(block, target, neighbours):
    endpoints = np.arange(5, len(block), 10)
    names = [target] + neighbours
    missing = block[
        [f"missing__{c}" for c in names]
    ].to_numpy(dtype=bool)

    valid = (
        ~missing[endpoints, 0]
        & ~missing[endpoints, 1:].any(axis=1)
        & ~missing[endpoints - 1, 1:].any(axis=1)
    )
    endpoints = endpoints[valid]

    values = block[neighbours].to_numpy(dtype=float)
    x = np.column_stack([
        values[endpoints],
        values[endpoints - 1],
    ])
    y = block[target].to_numpy(dtype=float)[endpoints]
    return x, y

records = []
accepted = {}

for target in channels:
    record = {"target": target, "qualified": False}

    if target not in variable:
        record["reason"] = "No variation for neighbour selection"
        records.append(record)
        continue

    neighbours = (
        correlation[target].drop(target).dropna()
        .sort_values(ascending=False, kind="stable")
        .head(5).index.tolist()
    )
    if not neighbours:
        record["reason"] = "No available neighbours"
        records.append(record)
        continue

    x, y = examples(fit, target, neighbours)
    if len(y) < 1000 or np.ptp(y) == 0:
        record["reason"] = "Insufficient fitting support"
        records.append(record)
        continue

    model = make_pipeline(
        StandardScaler(), Ridge(alpha=1.0)
    )
    model.fit(x, y)
    baseline = float(np.median(y))

    passed = True
    for number, block in enumerate(blocks[1:], start=1):
        vx, vy = examples(block, target, neighbours)
        skill = np.nan
        reason = "adequate"

        if len(vy) < 1000:
            reason = "insufficient samples"
        elif np.ptp(vy) == 0:
            reason = "no validation target variation"
        else:
            baseline_mse = float(np.mean((vy - baseline) ** 2))
            if baseline_mse > 0:
                mse = float(np.mean(
                    (vy - model.predict(vx)) ** 2
                ))
                skill = 1.0 - mse / baseline_mse
            else:
                reason = "zero baseline error"

        record[f"block_{number}_samples"] = len(vy)
        record[f"block_{number}_skill"] = skill
        record[f"block_{number}_support"] = reason

        passed = passed and np.isfinite(skill) and skill > 0

    record["neighbours"] = ";".join(neighbours)
    record["qualified"] = bool(passed)
    record["reason"] = (
        "Positive skill in both validation blocks"
        if passed else "Qualification criteria not met"
    )
    if passed:
        accepted[target] = neighbours
    records.append(record)

report = pd.DataFrame(records)
OUT.mkdir(parents=True)
report.to_csv(OUT / "qualification.csv", index=False)

(OUT / "qualified_neighbours.json").write_text(
    json.dumps(accepted, indent=2) + "\n"
)
(OUT / "policy.json").write_text(json.dumps({
    "source_partition": "context_fit",
    "chronological_fractions": [0.70, 0.15, 0.15],
    "fit_stride_samples": 10,
    "neighbour_count_maximum": 5,
    "qualification": (
        "Positive skill against fitting-block median baseline "
        "in both validation blocks; each block must vary"
    ),
    "calibration_or_development_used": False,
    "unqualified_target_meaning": (
        "Unsupported cross-channel check, not trusted telemetry"
    ),
}, indent=2) + "\n")

print("\nCROSS-CHANNEL QUALIFICATION")
print(f"Numeric candidates: {len(channels)}")
print(f"Qualified predictors: {len(accepted)}")
print(f"Unqualified targets: {len(channels) - len(accepted)}")

print("\nUNQUALIFIED TARGETS")
print(report.loc[
    ~report["qualified"],
    ["target", "reason"],
].to_string(index=False))

print(f"\nSaved to: {OUT}")
print("Existing checkers remain unchanged.")
