from pathlib import Path
from collections import Counter
import json
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
OUT = ROOT / "outputs/audit"
OUT.mkdir(parents=True, exist_ok=True)

def audit(filename, skiprows):
    path = ROOT / "data/raw/wadi" / filename
    print(f"\nAuditing {filename} ...", flush=True)

    rows = 0
    previous = None
    first = None
    last = None
    bad_times = 0
    steps = Counter()
    missing = None
    invalid_numeric = None
    infinite = None
    minima = None
    maxima = None
    channels = None

    reader = pd.read_csv(
        path,
        skiprows=skiprows,
        chunksize=50_000,
        dtype=str,
        encoding="utf-8-sig",
    )

    for chunk_number, chunk in enumerate(reader, start=1):
        chunk.columns = chunk.columns.str.strip()

        current_channels = [
            c for c in chunk.columns
            if c not in {"Row", "Date", "Time"}
        ]

        if channels is None:
            channels = current_channels
            missing = pd.Series(0, index=channels, dtype="int64")
            invalid_numeric = missing.copy()
            infinite = missing.copy()
            minima = pd.Series(np.inf, index=channels)
            maxima = pd.Series(-np.inf, index=channels)

        if current_channels != channels:
            raise ValueError("Channel names changed between chunks.")

        dates = chunk["Date"].str.strip()
        times = chunk["Time"].str.strip()

        timestamps = pd.to_datetime(
            dates + " " + times,
            format="%m/%d/%Y %I:%M:%S.%f %p",
            errors="coerce",
        )

        bad_times += int(timestamps.isna().sum())

        # Include the interval crossing each chunk boundary.
        differences = timestamps.diff().dt.total_seconds()
        if previous is not None:
            if pd.notna(previous) and pd.notna(timestamps.iloc[0]):
                differences.iloc[0] = (
                    timestamps.iloc[0] - previous
                ).total_seconds()

        steps.update(
            float(value)
            for value in differences.dropna()
        )

        if first is None:
            first = str(timestamps.iloc[0])
        last = str(timestamps.iloc[-1])
        previous = timestamps.iloc[-1]

        raw = chunk[channels].apply(lambda s: s.str.strip())
        raw = raw.replace("", pd.NA)
        numeric = raw.apply(pd.to_numeric, errors="coerce")

        missing += raw.isna().sum()
        invalid_numeric += (raw.notna() & numeric.isna()).sum()

        values = numeric.to_numpy(dtype=float)
        infinite += pd.Series(
            np.isinf(values).sum(axis=0),
            index=channels,
        )

        finite = numeric.replace([np.inf, -np.inf], np.nan)
        minima = pd.concat(
            [minima, finite.min()], axis=1
        ).min(axis=1)
        maxima = pd.concat(
            [maxima, finite.max()], axis=1
        ).max(axis=1)

        rows += len(chunk)
        print(
            f"  Chunk {chunk_number}: {rows:,} rows checked",
            flush=True,
        )

    stats = pd.DataFrame({
        "missing_cells": missing,
        "invalid_numeric_cells": invalid_numeric,
        "infinite_cells": infinite,
        "minimum": minima,
        "maximum": maxima,
    })
    stats.index.name = "channel"

    stats["constant_finite_values"] = (
        np.isfinite(stats["minimum"])
        & np.isfinite(stats["maximum"])
        & stats["minimum"].eq(stats["maximum"])
    )

    summary = {
        "file": filename,
        "rows": rows,
        "process_channels": len(channels),
        "first_timestamp": first,
        "last_timestamp": last,
        "invalid_timestamps": bad_times,
        "missing_process_cells": int(missing.sum()),
        "invalid_numeric_cells": int(invalid_numeric.sum()),
        "infinite_cells": int(infinite.sum()),
        "channels_without_finite_values": [
            c for c in channels
            if not np.isfinite(minima[c])
        ],
        "constant_channels": stats.index[
            stats["constant_finite_values"]
        ].tolist(),
        "adjacent_duplicate_timestamps": steps.get(0.0, 0),
        "backward_timestamp_steps": sum(
            count for step, count in steps.items()
            if step < 0
        ),
        "timestamp_step_counts_seconds": {
            str(step): count
            for step, count in sorted(steps.items())
        },
    }

    stem = Path(filename).stem
    stats.to_csv(OUT / f"{stem}_channels.csv")
    (OUT / f"{stem}_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2), flush=True)
    return channels

normal = audit("WADI_14days.csv", skiprows=4)
attack = audit("WADI_attackdata.csv", skiprows=0)

comparison = {
    "same_channel_order": normal == attack,
    "normal_only_channels": sorted(set(normal) - set(attack)),
    "attack_only_channels": sorted(set(attack) - set(normal)),
}
(OUT / "wadi_channel_comparison.json").write_text(
    json.dumps(comparison, indent=2),
    encoding="utf-8",
)

print("\nCHANNEL COMPARISON")
print(json.dumps(comparison, indent=2))
print(f"\nReports saved in: {OUT}")
