from pathlib import Path
import json
import tempfile
import shutil

import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
BASE = ROOT / "data/processed/wadi"
SOURCE = BASE / "partitioned_scaled"
FINAL = BASE / "pilot_window_indices"

WINDOW = 60
STRIDE = 10

# Final tests and protected reference are not needed for this pilot.
PARTITIONS = [
    "detector_fit",
    "context_fit",
    "calibration",
    "development",
]

if FINAL.exists():
    raise SystemExit(f"Output already exists: {FINAL}")

WORK = Path(tempfile.mkdtemp(prefix="windowing_", dir=BASE))
summary = []

try:
    for name in PARTITIONS:
        path = SOURCE / f"{name}.parquet"

        # Read only timestamps and original missingness indicators.
        import pyarrow.parquet as pq
        schema = pq.ParquetFile(path).schema_arrow
        indicator_columns = [
            field.name for field in schema
            if field.name.startswith("missing__")
        ]
        assert len(indicator_columns) == 123

        frame = pd.read_parquet(
            path,
            columns=["timestamp"] + indicator_columns,
        )

        times = frame["timestamp"]
        assert times.notna().all()
        assert times.is_unique
        assert times.diff().iloc[1:].eq(
            pd.Timedelta(seconds=1)
        ).all()

        starts = np.arange(
            0, len(frame) - WINDOW + 1, STRIDE,
            dtype=np.int64,
        )
        stops = starts + WINDOW

        # Prefix sums count missing cells without materializing windows.
        per_row_missing = frame[indicator_columns].sum(
            axis=1
        ).to_numpy(dtype=np.int64)
        cumulative = np.r_[0, np.cumsum(per_row_missing)]

        missing_cells = cumulative[stops] - cumulative[starts]

        index = pd.DataFrame({
            "partition": name,
            "window_id": np.arange(len(starts)),
            "start_row_inclusive": starts,
            "stop_row_exclusive": stops,
            "start_timestamp": times.iloc[starts].to_numpy(),
            "end_timestamp": times.iloc[stops - 1].to_numpy(),
            "original_missing_cells": missing_cells,
            "has_original_missing": missing_cells > 0,
        })

        assert (
            index["end_timestamp"] - index["start_timestamp"]
        ).eq(pd.Timedelta(seconds=WINDOW - 1)).all()

        index.to_parquet(
            WORK / f"{name}.parquet",
            index=False,
            compression="zstd",
        )

        summary.append({
            "partition": name,
            "source_rows": len(frame),
            "windows": len(index),
            "windows_intersecting_original_missingness": int(
                (missing_cells > 0).sum()
            ),
        })

    config = {
        "status": "initial development pilot, not tuned",
        "window_samples": WINDOW,
        "stride_samples": STRIDE,
        "sampling_interval_seconds": 1,
        "window_interval": "[start_row_inclusive, stop_row_exclusive)",
        "window_timestamp": "end_timestamp",
        "cross_partition_windows": False,
        "final_test_partitions_read": False,
        "missingness_policy": (
            "Retain all filled windows; flag original missingness "
            "for a later exclusion sensitivity analysis"
        ),
        "materialized_overlapping_arrays": False,
    }

    (WORK / "window_config.json").write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(summary).to_csv(
        WORK / "window_summary.csv", index=False
    )

    WORK.rename(FINAL)

    print("\nPILOT WINDOW SUMMARY")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nSaved to: {FINAL}")
    print("No model fitted. Final test partitions not read.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
