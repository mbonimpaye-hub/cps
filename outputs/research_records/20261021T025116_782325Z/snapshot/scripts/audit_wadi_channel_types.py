from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
SOURCE = ROOT / "data/processed/wadi/partitioned_filled"
OUT = ROOT / "outputs/audit"
CONFIG = ROOT / "configs/wadi/channel_types_provisional.csv"

if CONFIG.exists():
    raise SystemExit(f"Already exists: {CONFIG}")

frame = pd.read_parquet(SOURCE / "context_fit.parquet")
channels = [
    c for c in frame.columns
    if c != "timestamp" and not c.startswith("missing__")
]

records = []

for channel in channels:
    # Use originally observed values to characterize channel states.
    observed = ~frame[f"missing__{channel}"].to_numpy(dtype=bool)
    values = frame.loc[observed, channel].to_numpy(dtype=float)

    assert len(values)
    assert np.isfinite(values).all()

    state_candidate = (
        channel.endswith(("_STATUS", "_AL", "_AH"))
        or channel == "PLANT_START_STOP_LOG"
    )

    unique = np.unique(values)
    noninteger = ~np.isclose(
        values, np.rint(values), rtol=0, atol=1e-8
    )

    if state_candidate:
        role = "state_candidate"
    else:
        role = "numeric_candidate"

    records.append({
        "channel": channel,
        "provisional_role": role,
        "observed_context_samples": len(values),
        "unique_context_values": len(unique),
        "context_min": float(unique[0]),
        "context_max": float(unique[-1]),
        "constant_in_context": len(unique) == 1,
        "noninteger_samples": int(noninteger.sum()),
        "state_values_if_small": (
            json.dumps(unique.tolist()) if len(unique) <= 12 else ""
        ),
        "requires_state_review": (
            state_candidate
            and (noninteger.any() or len(unique) > 12)
        ),
    })

report = pd.DataFrame(records)
report.to_csv(CONFIG, index=False)
report.to_csv(OUT / "wadi_channel_type_audit.csv", index=False)

print("\nPROVISIONAL CHANNEL TYPES")
print(report.groupby("provisional_role").size().to_string())

print("\nSTATE CANDIDATES")
print(
    report.loc[
        report["provisional_role"].eq("state_candidate"),
        [
            "channel",
            "unique_context_values",
            "noninteger_samples",
            "state_values_if_small",
            "requires_state_review",
        ],
    ].to_string(index=False)
)

print("\nCONSTANT NUMERIC CANDIDATES")
print(
    report.loc[
        report["provisional_role"].eq("numeric_candidate")
        & report["constant_in_context"],
        ["channel", "context_min"],
    ].to_string(index=False)
)

print(f"\nSaved provisional schema: {CONFIG}")
print("Only unscaled context_fit was read.")
print("No channels removed and no detector changed.")
