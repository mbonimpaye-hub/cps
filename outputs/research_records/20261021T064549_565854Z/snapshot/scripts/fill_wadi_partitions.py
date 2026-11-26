from pathlib import Path
import json
import shutil
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path.home() / "AdaptationGovernance"
BASE = ROOT / "data/processed/wadi"
SOURCE = BASE / "partitioned_original"
FINAL = BASE / "partitioned_filled"

if FINAL.exists():
    raise SystemExit(
        f"Output already exists: {FINAL}\n"
        "Stopping to avoid overwriting."
    )

plan = json.loads(
    (SOURCE / "partition_plan.json").read_text()
)

WORK = Path(tempfile.mkdtemp(prefix="filling_", dir=BASE))
report = []

try:
    for part in plan["partitions"]:
        name = part["name"]
        print(f"Processing {name} ...", flush=True)

        frame = pd.read_parquet(SOURCE / f"{name}.parquet")
        channels = [
            c for c in frame.columns
            if c != "timestamp" and not c.startswith("missing__")
        ]
        indicators = [f"missing__{c}" for c in channels]

        before = frame[channels].copy()
        original_masks = frame[indicators].copy()

        assert len(frame) == part["expected_rows"]
        assert len(channels) == 123
        assert np.array_equal(
            before.isna().to_numpy(),
            original_masks.to_numpy(dtype=bool),
        )

        times = frame["timestamp"]
        assert times.diff().iloc[1:].eq(
            pd.Timedelta(seconds=1)
        ).all()

        # New state for every partition: no cross-partition filling.
        after = before.ffill(limit=10)

        # Verify that observed values were not changed.
        observed = before.notna()
        assert (
            after.eq(before) | ~observed
        ).to_numpy().all()

        filled = before.isna() & after.notna()
        remaining = after.isna()

        frame[channels] = after

        # Preserve indicators of ORIGINAL missingness.
        assert frame[indicators].equals(original_masks)

        destination = WORK / f"{name}.parquet"
        frame.to_parquet(
            destination,
            engine="pyarrow",
            compression="zstd",
            index=False,
        )

        assert pq.ParquetFile(
            destination
        ).metadata.num_rows == len(frame)

        report.append({
            "partition": name,
            "rows": len(frame),
            "missing_before": int(before.isna().sum().sum()),
            "cells_filled": int(filled.sum().sum()),
            "missing_after": int(remaining.sum().sum()),
            "rows_still_missing": int(remaining.any(axis=1).sum()),
            "original_missing_indicators": int(
                original_masks.to_numpy(dtype=bool).sum()
            ),
        })

        del frame, before, after, original_masks

    for filename in ("channel_mapping.json", "partition_plan.json"):
        shutil.copy2(SOURCE / filename, WORK / filename)

    policy = {
        "method": "causal forward fill",
        "limit_consecutive_samples": 10,
        "sampling_interval_seconds": 1,
        "reset_at_partition_boundaries": True,
        "backward_fill": False,
        "original_missingness_indicators_preserved": True,
        "scaling_applied": False,
    }

    (WORK / "filling_policy.json").write_text(
        json.dumps(policy, indent=2) + "\n"
    )
    (WORK / "filling_summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    WORK.rename(FINAL)

    print("\nFILLING SUMMARY")
    print(pd.DataFrame(report).to_string(index=False))
    print(f"\nSaved to: {FINAL}")
    print("Raw files and unfilled partitions remain unchanged.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
