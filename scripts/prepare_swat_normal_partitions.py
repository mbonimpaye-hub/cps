from pathlib import Path
import hashlib
import json
import shutil
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from openpyxl import load_workbook

ROOT = Path.home() / "AdaptationGovernance"
PLAN = ROOT / "configs/swat/partition_plan_v1.json"
FINAL = ROOT / "data/processed/swat/partitioned_original"

if FINAL.exists():
    raise SystemExit(f"Output already exists; preserved: {FINAL}")

plan_bytes = PLAN.read_bytes()
plan = json.loads(plan_bytes)
partitions = plan["partitions"]
assert len({p["source"] for p in partitions}) == 1

source = ROOT / "data/raw/swat" / partitions[0]["source"]
FINAL.parent.mkdir(parents=True, exist_ok=True)
WORK = Path(tempfile.mkdtemp(prefix=".swat_partition_", dir=FINAL.parent))

writers = {}
counts = {p["name"]: 0 for p in partitions}
digests = {p["name"]: hashlib.sha256() for p in partitions}
previous = None
total = 0
workbook = None

def value_bytes(values):
    return np.ascontiguousarray(values, dtype="<f8").tobytes()

try:
    workbook = load_workbook(source, read_only=True, data_only=True)
    assert len(workbook.worksheets) == 1
    sheet = workbook.worksheets[0]
    rows = sheet.iter_rows(min_row=2, values_only=True)
    original_header = next(rows)
    header = [str(v).strip() for v in original_header]

    assert header[0] == "Timestamp"
    assert header[-1] == "Normal/Attack"
    assert len(header) == len(set(header)) == 53
    channels = header[1:-1]
    assert len(channels) == 51
    assert not set(channels) & {"timestamp", "source_excel_row"}

    schema = pa.schema([
        pa.field("timestamp", pa.timestamp("ns")),
        pa.field("source_excel_row", pa.int64()),
        *[pa.field(c, pa.float64()) for c in channels],
    ])

    for p in partitions:
        writers[p["name"]] = pq.ParquetWriter(
            WORK / f"{p['name']}.parquet",
            schema,
            compression="snappy",
        )

    def process(batch, excel_rows):
        global previous, total

        frame = pd.DataFrame(batch, columns=header)
        timestamps = pd.to_datetime(
            frame["Timestamp"].astype("string").str.strip(),
            format="%d/%m/%Y %I:%M:%S %p",
            errors="raise",
        )
        assert timestamps.notna().all()
        assert timestamps.diff().iloc[1:].eq(
            pd.Timedelta(seconds=1)
        ).all()

        if previous is not None:
            assert timestamps.iloc[0] - previous == pd.Timedelta(seconds=1)
        previous = timestamps.iloc[-1]

        labels = frame["Normal/Attack"].astype("string").str.strip()
        assert labels.eq("Normal").fillna(False).all()

        numeric = frame[channels].apply(pd.to_numeric, errors="raise")
        values = numeric.to_numpy(dtype=np.float64)
        assert np.isfinite(values).all()

        data = pd.DataFrame(values, columns=channels)
        data.insert(0, "source_excel_row", excel_rows)
        data.insert(0, "timestamp", timestamps.to_numpy())

        assigned = np.zeros(len(data), dtype=np.int64)
        for p in partitions:
            mask = (
                timestamps.ge(pd.Timestamp(p["start_inclusive"]))
                & timestamps.lt(pd.Timestamp(p["end_exclusive"]))
            ).to_numpy()

            assigned += mask.astype(np.int64)
            if not mask.any():
                continue

            name = p["name"]
            selected = data.loc[mask]
            table = pa.Table.from_pandas(
                selected, schema=schema, preserve_index=False, safe=True
            )
            writers[name].write_table(table)
            counts[name] += len(selected)
            digests[name].update(value_bytes(values[mask]))

        assert (assigned == 1).all(), "Unassigned or overlapping records."
        total += len(data)
        print(f"Converted {total:,} normal observations", flush=True)

    batch, excel_rows = [], []
    for excel_row, row in enumerate(rows, start=3):
        assert any(v is not None for v in row), (
            f"Unexpected blank row: {excel_row}"
        )
        assert len(row) == len(header)
        batch.append(row)
        excel_rows.append(excel_row)

        if len(batch) == 10000:
            process(batch, excel_rows)
            batch, excel_rows = [], []

    if batch:
        process(batch, excel_rows)

    workbook.close()
    workbook = None
    for writer in writers.values():
        writer.close()
    writers.clear()

    report = []
    for p in partitions:
        name = p["name"]
        path = WORK / f"{name}.parquet"
        frame = pd.read_parquet(path)

        assert len(frame) == counts[name] == p["expected_rows"]
        assert frame.columns.tolist() == [
            "timestamp", "source_excel_row", *channels
        ]
        assert frame["timestamp"].iloc[0] == pd.Timestamp(
            p["start_inclusive"]
        )
        assert frame["timestamp"].iloc[-1] == (
            pd.Timestamp(p["end_exclusive"]) - pd.Timedelta(seconds=1)
        )
        assert frame["timestamp"].diff().iloc[1:].eq(
            pd.Timedelta(seconds=1)
        ).all()
        assert frame["source_excel_row"].diff().iloc[1:].eq(1).all()

        values = frame[channels].to_numpy(dtype=np.float64)
        assert np.isfinite(values).all()
        digest = hashlib.sha256(value_bytes(values)).hexdigest()
        assert digest == digests[name].hexdigest(), (
            f"Numeric round-trip mismatch: {name}"
        )

        report.append({
            "partition": name,
            "rows": len(frame),
            "process_channels": len(channels),
            "first_timestamp": str(frame["timestamp"].iloc[0]),
            "last_timestamp": str(frame["timestamp"].iloc[-1]),
            "numeric_roundtrip_exact": True,
            "numeric_sha256": digest,
            "file_size_MB": round(path.stat().st_size / 1e6, 2),
        })
        del frame, values

    assert total == sum(p["expected_rows"] for p in partitions) == 495000

    (WORK / "partition_plan.json").write_bytes(plan_bytes)
    (WORK / "metadata.json").write_text(
        json.dumps({
            "source": str(source.relative_to(ROOT)),
            "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
            "process_channels": channels,
            "provenance_columns": ["timestamp", "source_excel_row"],
            "provenance_columns_are_model_features": False,
            "source_label_verified": "Normal for every observation",
            "source_label_stored_as_feature": False,
            "numeric_storage": "float64",
            "filling_applied": False,
            "scaling_applied": False,
            "additional_startup_removal": False,
            "attack_telemetry_read": False,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    (WORK / "processing_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    if FINAL.exists():
        raise FileExistsError(f"Output appeared during processing: {FINAL}")
    WORK.rename(FINAL)

    print("\nVERIFIED PARTITION SUMMARY")
    print(pd.DataFrame(report)[[
        "partition", "rows", "process_channels",
        "numeric_roundtrip_exact", "file_size_MB",
    ]].to_string(index=False))
    print(f"\nSaved: {FINAL}")
    print("Raw data unchanged. No filling, scaling, or model fitting.")

except Exception:
    if workbook is not None:
        workbook.close()
    for writer in writers.values():
        writer.close()
    shutil.rmtree(WORK, ignore_errors=True)
    raise
