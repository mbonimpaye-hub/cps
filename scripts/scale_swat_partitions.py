from pathlib import Path
import hashlib
import json
import shutil
import tempfile

import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
SOURCE = ROOT / "data/processed/swat/partitioned_original"
CONFIG = ROOT / "configs/swat/scaling_v1"
FINAL = ROOT / "data/processed/swat/partitioned_scaled_v1"

if FINAL.exists():
    raise SystemExit(f"Existing output preserved: {FINAL}")

metadata = json.loads((SOURCE / "metadata.json").read_text())
plan = json.loads((SOURCE / "partition_plan.json").read_text())
channels = metadata["process_channels"]

parameter_bytes = (CONFIG / "scaler_parameters.csv").read_bytes()
parameters = pd.read_csv(
    CONFIG / "scaler_parameters.csv",
    float_precision="round_trip",
)
assert parameters["channel"].tolist() == channels

centre = parameters["centre"].to_numpy(dtype=np.float64)
scale = parameters["scale"].to_numpy(dtype=np.float64)
assert np.isfinite(centre).all()
assert np.isfinite(scale).all() and (scale > 0).all()

FINAL.parent.mkdir(parents=True, exist_ok=True)
WORK = Path(tempfile.mkdtemp(prefix=".swat_scaled_", dir=FINAL.parent))
report = []

try:
    for partition in plan["partitions"]:
        name = partition["name"]
        print(f"Scaling {name} ...", flush=True)

        frame = pd.read_parquet(SOURCE / f"{name}.parquet")
        assert len(frame) == partition["expected_rows"]
        assert frame.columns.tolist() == [
            "timestamp", "source_excel_row", *channels
        ]

        original = frame[channels].to_numpy(dtype=np.float64)
        assert np.isfinite(original).all()

        scaled = (original - centre) / scale
        assert np.isfinite(scaled).all()
        assert np.abs(scaled).max() < np.finfo(np.float32).max

        restored = scaled * scale + centre
        np.testing.assert_allclose(
            restored, original, rtol=1e-12, atol=1e-12
        )

        result = frame[["timestamp", "source_excel_row"]].copy()
        result[channels] = pd.DataFrame(
            scaled, columns=channels, index=frame.index
        )
        destination = WORK / f"{name}.parquet"
        result.to_parquet(
            destination, index=False, compression="snappy"
        )

        saved = pd.read_parquet(destination)
        pd.testing.assert_frame_equal(
            saved[["timestamp", "source_excel_row"]],
            frame[["timestamp", "source_excel_row"]],
            check_exact=True,
        )
        np.testing.assert_array_equal(
            saved[channels].to_numpy(dtype=np.float64), scaled
        )

        report.append({
            "partition": name,
            "rows": len(frame),
            "process_channels": len(channels),
            "all_scaled_values_finite": True,
            "provenance_preserved": True,
            "scaled_roundtrip_exact": True,
            "file_size_MB": round(destination.stat().st_size / 1e6, 2),
        })
        del frame, original, scaled, restored, result, saved

    for filename in ("metadata.json", "partition_plan.json"):
        shutil.copy2(SOURCE / filename, WORK / filename)
    for filename in ("scaler_parameters.csv", "scaling_policy.json"):
        shutil.copy2(CONFIG / filename, WORK / filename)

    assert (CONFIG / "scaler_parameters.csv").read_bytes() == parameter_bytes

    (WORK / "transformation_record.json").write_text(
        json.dumps({
            "source": str(SOURCE.relative_to(ROOT)),
            "scaler": str(CONFIG.relative_to(ROOT)),
            "scaler_parameters_sha256": hashlib.sha256(
                parameter_bytes
            ).hexdigest(),
            "scaler_refitted": False,
            "clipping": False,
            "numeric_storage": "float64",
            "provenance_columns_are_model_features": False,
            "reserved_benign_test": (
                "Transformed and checked for numeric integrity only; "
                "not used for model or policy selection"
            ),
            "FIT601_decision": (
                "Retain observations and scaling_v1 unchanged. "
                "Large upper-tail values recur across training blocks; "
                "physical cause not established."
            ),
            "attack_telemetry_read": False,
            "model_fitting_or_evaluation_performed": False,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    (WORK / "scaling_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    if FINAL.exists():
        raise FileExistsError(FINAL)
    WORK.rename(FINAL)

    print("\nSCALING SUMMARY")
    print(pd.DataFrame(report).to_string(index=False))
    print(f"\nSaved: {FINAL}")
    print("No refitting or clipping. Earlier files unchanged.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
