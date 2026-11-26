from pathlib import Path
import json
import shutil
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path.home() / "AdaptationGovernance"
BASE = ROOT / "data/processed/wadi"
SOURCE = BASE / "partitioned_filled"
FINAL = BASE / "partitioned_scaled_v2"
CONFIG = ROOT / "configs/wadi/scaling_v2"

if FINAL.exists():
    raise SystemExit(f"Output already exists: {FINAL}")

plan = json.loads(
    (SOURCE / "partition_plan.json").read_text()
)
parameters = pd.read_csv(CONFIG / "scaler_parameters.csv")
channels = parameters["channel"].tolist()
centres = parameters.set_index("channel")["median"]
scales = parameters.set_index("channel")["scale"]

assert len(channels) == 123
assert len(set(channels)) == 123
assert np.isfinite(centres.to_numpy()).all()
assert np.isfinite(scales.to_numpy()).all()
assert scales.gt(0).all()

WORK = Path(tempfile.mkdtemp(prefix="scaling_", dir=BASE))
report = []

try:
    for part in plan["partitions"]:
        name = part["name"]
        print(f"Scaling {name} ...", flush=True)

        frame = pd.read_parquet(SOURCE / f"{name}.parquet")
        process_columns = [
            c for c in frame.columns
            if c != "timestamp" and not c.startswith("missing__")
        ]
        assert process_columns == channels
        assert len(frame) == part["expected_rows"]

        indicators = [f"missing__{c}" for c in channels]
        original_masks = frame[indicators].copy()
        original_times = frame["timestamp"].copy()
        original = frame[channels].copy()

        scaled = original.sub(centres, axis="columns").div(
            scales, axis="columns"
        )
        assert np.isfinite(scaled.to_numpy()).all()

        # Verify that the transformation is reversible.
        restored = scaled.mul(scales, axis="columns").add(
            centres, axis="columns"
        )
        assert np.allclose(
            restored.to_numpy(),
            original.to_numpy(),
            rtol=1e-10,
            atol=1e-10,
        )

        frame[channels] = scaled
        assert frame[indicators].equals(original_masks)
        assert frame["timestamp"].equals(original_times)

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
            "process_channels": len(channels),
            "missing_indicators": int(
                original_masks.to_numpy(dtype=bool).sum()
            ),
            "file_size_MB": round(
                destination.stat().st_size / 1_000_000, 2
            ),
        })

        del frame, original, scaled, restored, original_masks

    for filename in ("channel_mapping.json", "partition_plan.json"):
        shutil.copy2(SOURCE / filename, WORK / filename)

    for filename in ("scaler_parameters.csv", "scaling_policy.json"):
        shutil.copy2(CONFIG / filename, WORK / filename)

    (WORK / "scaling_summary.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    WORK.rename(FINAL)

    print("\nSCALING SUMMARY")
    print(pd.DataFrame(report).to_string(index=False))
    print(f"\nSaved to: {FINAL}")
    print("No refitting, clipping, or changes to earlier files.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
