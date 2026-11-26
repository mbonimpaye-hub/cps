from pathlib import Path
import json
import tempfile
import shutil

import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
PILOTS = ROOT / "outputs/pilots"
FINAL = PILOTS / "wadi_combined_context_v1"

if FINAL.exists():
    raise SystemExit(f"Already exists: {FINAL}")

WORK = Path(tempfile.mkdtemp(prefix="combined_", dir=PILOTS))
summary = []

try:
    for partition in ("calibration_threshold_half", "development"):
        temporal = pd.read_parquet(
            PILOTS / "wadi_temporal_checker_v3"
            / f"{partition}_scores.parquet"
        )
        cross = pd.read_parquet(
            PILOTS / "wadi_cross_channel_checker_v2"
            / f"{partition}_scores.parquet"
        )
        state = pd.read_parquet(
            PILOTS / "wadi_state_checker_v1"
            / f"{partition}_scores.parquet"
        )

        for frame in (temporal, cross, state):
            assert frame["timestamp"].is_unique
            assert frame["timestamp"].is_monotonic_increasing

        # Require exact alignment; do not silently drop unmatched rows.
        assert temporal["timestamp"].equals(cross["timestamp"])
        assert temporal["timestamp"].equals(state["timestamp"])

        t = temporal["pilot_decision"]
        c = cross["pilot_decision"]
        state_concern = state["provisional_quarantine"]

        reject = (
            (temporal["evidence_available"] & t.eq("reject"))
            | (cross["evidence_available"] & c.eq("reject"))
        )
        admit = (
            temporal["evidence_available"]
            & cross["evidence_available"]
            & t.eq("admit")
            & c.eq("admit")
            & ~state_concern
        )

        decision = np.select(
            [reject, admit],
            ["reject", "admit"],
            default="quarantine",
        )

        combined = pd.DataFrame({
            "timestamp": temporal["timestamp"],
            "temporal_mismatch": temporal["temporal_mismatch"],
            "cross_channel_mismatch": cross["cross_channel_mismatch"],
            "temporal_decision": t,
            "cross_channel_decision": c,
            "state_concern": state_concern,
            "temporal_evidence_available": temporal["evidence_available"],
            "cross_channel_evidence_available": cross["evidence_available"],
            "combined_decision": decision,
        })

        combined.to_parquet(
            WORK / f"{partition}_decisions.parquet",
            index=False,
            compression="zstd",
        )

        agreement = pd.crosstab(
            t, c, dropna=False
        ).reindex(
            index=["admit", "quarantine", "reject"],
            columns=["admit", "quarantine", "reject"],
            fill_value=0,
        )
        agreement.to_csv(
            WORK / f"{partition}_numeric_decision_table.csv"
        )

        counts = pd.Series(decision).value_counts()
        summary.append({
            "partition": partition,
            "windows": len(combined),
            "admit_fraction": counts.get("admit", 0) / len(combined),
            "quarantine_fraction": (
                counts.get("quarantine", 0) / len(combined)
            ),
            "reject_fraction": counts.get("reject", 0) / len(combined),
            "numeric_decision_disagreement": float(t.ne(c).mean()),
            "state_concern_fraction": float(state_concern.mean()),
        })

        print(f"\n{partition}: numeric decision counts")
        print("Rows: temporal; columns: cross-channel")
        print(agreement.to_string())

    pd.DataFrame(summary).to_csv(
        WORK / "summary.csv", index=False
    )

    (WORK / "policy.json").write_text(json.dumps({
        "status": "combined admission pilot; no model adaptation",
        "temporal_checker": "wadi_temporal_checker_v3",
        "cross_channel_checker": "wadi_cross_channel_checker_v2",
        "state_checker": "wadi_state_checker_v1",
        "reject": "Any available numeric checker rejects",
        "admit": (
            "Both numeric checkers admit with available evidence "
            "and no state concern"
        ),
        "otherwise": "quarantine",
        "component_thresholds_changed": False,
        "joint_calibration_performed": False,
        "final_tests_read": False,
        "note": (
            "Agreement between checks does not establish independent "
            "evidence or guarantee telemetry integrity"
        ),
    }, indent=2) + "\n")

    WORK.rename(FINAL)

    print("\nCOMBINED CONTEXT SUMMARY")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nSaved to: {FINAL}")
    print("No observations admitted to a live buffer; no detector updated.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
