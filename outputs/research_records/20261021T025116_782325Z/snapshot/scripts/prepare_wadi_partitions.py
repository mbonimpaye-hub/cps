from pathlib import Path
import json
import tempfile
import shutil

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path.home() / "AdaptationGovernance"
RAW = ROOT / "data/raw/wadi"
PARENT = ROOT / "data/processed/wadi"
FINAL = PARENT / "partitioned_original"

plan = json.loads(
    (ROOT / "configs/wadi_partition_plan.json")
    .read_text(encoding="utf-8")
)

PARENT.mkdir(parents=True, exist_ok=True)

if FINAL.exists():
    raise SystemExit(
        f"Output already exists: {FINAL}\n"
        "Stopping to avoid overwriting an earlier run."
    )

WORK = Path(tempfile.mkdtemp(prefix="building_", dir=PARENT))

parts = []
for item in plan["partitions"]:
    item = dict(item)
    item["start"] = pd.Timestamp(item["start_inclusive"])
    item["stop"] = pd.Timestamp(item["end_exclusive"])
    parts.append(item)

writers = {}
counts = {p["name"]: 0 for p in parts}
missing_counts = {p["name"]: 0 for p in parts}
last_times = {}
channel_mapping = None
retained = None
excluded_normal_boundary = 0

try:
    for filename, skiprows in [
        ("WADI_14days.csv", 4),
        ("WADI_attackdata.csv", 0),
    ]:
        source_parts = [
            p for p in parts if p["source"] == filename
        ]
        print(f"\nProcessing {filename}", flush=True)

        reader = pd.read_csv(
            RAW / filename,
            skiprows=skiprows,
            chunksize=50_000,
            encoding="utf-8-sig",
        )

        for chunk_number, chunk in enumerate(reader, start=1):
            original_names = list(chunk.columns)
            short_names = [
                c.strip().rsplit("\\", 1)[-1].strip()
                for c in original_names
            ]

            if len(set(short_names)) != len(short_names):
                raise ValueError("Duplicate shortened column names.")

            current_mapping = dict(zip(short_names, original_names))
            chunk.columns = short_names

            process_names = [
                c for c in short_names
                if c not in {"Row", "Date", "Time"}
            ]

            if len(process_names) != 127:
                raise ValueError("Expected 127 original process channels.")

            if channel_mapping is None:
                channel_mapping = {
                    c: current_mapping[c] for c in process_names
                }
                retained = [
                    c for c in process_names
                    if c not in plan["excluded_process_channels"]
                ]
                if len(retained) != 123:
                    raise ValueError("Expected 123 retained channels.")
            elif process_names != list(channel_mapping):
                raise ValueError("Channel names or order differ.")

            timestamps = pd.to_datetime(
                chunk["Date"].astype(str).str.strip()
                + " "
                + chunk["Time"].astype(str).str.strip(),
                format="%m/%d/%Y %I:%M:%S.%f %p",
                errors="raise",
            )

            # Fail on unexpected nonnumeric values.
            numeric = chunk[process_names].apply(
                pd.to_numeric, errors="raise"
            )
            if np.isinf(numeric.to_numpy(dtype=float)).any():
                raise ValueError("Infinite process value encountered.")

            # Validate rather than impute the excluded channels.
            for name in plan["excluded_process_channels"]:
                if numeric[name].notna().any():
                    raise ValueError(
                        f"Previously empty channel now contains values: {name}"
                    )

            selected = pd.Series(False, index=chunk.index)

            for part in source_parts:
                name = part["name"]
                mask = (
                    (timestamps >= part["start"])
                    & (timestamps < part["stop"])
                )
                if not mask.any():
                    continue

                selected |= mask
                times = timestamps.loc[mask].reset_index(drop=True)

                if name in last_times:
                    gap = times.iloc[0] - last_times[name]
                    if gap != pd.Timedelta(seconds=1):
                        raise ValueError(
                            f"{name}: discontinuity between chunks."
                        )

                if not times.diff().iloc[1:].eq(
                    pd.Timedelta(seconds=1)
                ).all():
                    raise ValueError(f"{name}: irregular timestamps.")

                last_times[name] = times.iloc[-1]

                values = (
                    numeric.loc[mask, retained]
                    .astype("float64")
                    .reset_index(drop=True)
                )

                frame = pd.concat([
                    times.rename("timestamp"),
                    values,
                    values.isna().add_prefix("missing__"),
                ], axis=1)

                table = pa.Table.from_pandas(
                    frame, preserve_index=False
                )

                if name not in writers:
                    writers[name] = pq.ParquetWriter(
                        WORK / f"{name}.parquet",
                        table.schema,
                        compression="zstd",
                    )

                writers[name].write_table(table)
                counts[name] += len(frame)
                missing_counts[name] += int(
                    values.isna().sum().sum()
                )

            unselected = timestamps.loc[~selected]
            if filename == "WADI_14days.csv":
                boundary = pd.Timestamp("2017-10-09 18:00:00")
                if not unselected.eq(boundary).all():
                    raise ValueError("Unexpected unassigned normal rows.")
                excluded_normal_boundary += len(unselected)
            elif len(unselected):
                raise ValueError("Unexpected unassigned attack rows.")

            print(
                f"  Chunk {chunk_number} completed",
                flush=True,
            )

    for writer in writers.values():
        writer.close()
    writers.clear()

    assert excluded_normal_boundary == 1

    report = []
    for part in parts:
        name = part["name"]
        assert counts[name] == part["expected_rows"], (
            name, counts[name], part["expected_rows"]
        )

        metadata = pq.ParquetFile(
            WORK / f"{name}.parquet"
        ).metadata
        assert metadata.num_rows == counts[name]

        report.append({
            "partition": name,
            "rows": counts[name],
            "process_channels": len(retained),
            "missing_process_cells": missing_counts[name],
            "file_size_MB": round(
                (WORK / f"{name}.parquet").stat().st_size
                / 1_000_000, 2
            ),
        })

    (WORK / "channel_mapping.json").write_text(
        json.dumps(channel_mapping, indent=2) + "\n",
        encoding="utf-8",
    )
    (WORK / "partition_plan.json").write_text(
        json.dumps(plan, indent=2) + "\n",
        encoding="utf-8",
    )
    (WORK / "processing_summary.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    WORK.rename(FINAL)

    print("\nVERIFIED PARTITION SUMMARY")
    print(pd.DataFrame(report).to_string(index=False))
    print(f"\nSaved to: {FINAL}")
    print("Raw files unchanged. Missing values preserved.")

except Exception:
    for writer in writers.values():
        writer.close()
    shutil.rmtree(WORK, ignore_errors=True)
    raise
