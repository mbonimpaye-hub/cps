from pathlib import Path
import json
import tempfile
import shutil

import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
BASE = ROOT / "data/processed/wadi"
ANNOTATIONS = ROOT / "configs/wadi/annotations"
FINAL = BASE / "evaluation_annotations"

if FINAL.exists():
    raise SystemExit(f"Output already exists: {FINAL}")

WORK = Path(tempfile.mkdtemp(prefix="labelling_", dir=BASE))

try:
    times = pd.read_parquet(
        BASE / "partitioned_scaled/original_attack_test.parquet",
        columns=["timestamp"],
    )["timestamp"]

    assert times.notna().all()
    assert times.is_unique
    assert times.is_monotonic_increasing

    summary = []
    memberships = []

    for date_scenario in ("spreadsheet_date", "pdf_date"):
        original_events = pd.read_csv(
            ANNOTATIONS / f"events_{date_scenario}.csv"
        )

        assert len(original_events) == 15
        assert original_events["event_id"].is_unique

        for attack7_end in ("component_actions", "pdf_summary"):
            events = original_events.copy()
            events["start"] = pd.to_datetime(
                events["start_inclusive"]
            )
            events["end"] = pd.to_datetime(
                events["end_inclusive"]
            )

            if attack7_end == "pdf_summary":
                events.loc[
                    events["event_id"].eq("E07"), "end"
                ] = pd.Timestamp("2017-10-10 14:59:55")

            for endpoint in ("inclusive", "end_exclusive"):
                scenario = (
                    f"{date_scenario}__"
                    f"{attack7_end}__{endpoint}"
                )

                flags = pd.DataFrame({
                    "timestamp": times,
                })
                event_count = np.zeros(len(times), dtype=np.int16)

                for _, event in events.iterrows():
                    if endpoint == "inclusive":
                        mask = (
                            times.ge(event["start"])
                            & times.le(event["end"])
                        )
                    else:
                        mask = (
                            times.ge(event["start"])
                            & times.lt(event["end"])
                        )

                    assert mask.any(), (
                        scenario, event["event_id"]
                    )

                    flags[event["event_id"]] = mask.to_numpy()
                    event_count += mask.to_numpy(dtype=np.int16)

                    memberships.append({
                        "scenario": scenario,
                        "event_id": event["event_id"],
                        "start": str(event["start"]),
                        "end": str(event["end"]),
                        "matched_samples": int(mask.sum()),
                    })

                flags["documented_attack_interval"] = event_count > 0
                flags["overlapping_event_count"] = event_count

                # A zero means outside the documented intervals,
                # not independently verified normal operation.
                positive = flags[
                    "documented_attack_interval"
                ].to_numpy()

                runs = int(
                    (
                        positive
                        & ~np.r_[False, positive[:-1]]
                    ).sum()
                )

                flags.to_parquet(
                    WORK / f"{scenario}.parquet",
                    index=False,
                    compression="zstd",
                )

                summary.append({
                    "scenario": scenario,
                    "rows": len(times),
                    "documented_attack_samples": int(positive.sum()),
                    "outside_documented_intervals": int(
                        (~positive).sum()
                    ),
                    "positive_time_runs": runs,
                    "samples_with_overlapping_events": int(
                        (event_count > 1).sum()
                    ),
                })

    pd.DataFrame(summary).to_csv(
        WORK / "annotation_summary.csv", index=False
    )
    pd.DataFrame(memberships).to_csv(
        WORK / "event_membership_summary.csv", index=False
    )

    metadata = {
        "status": "provisional documentary annotations",
        "date_scenarios": ["spreadsheet_date", "pdf_date"],
        "attack7_end_variants": [
            "component_actions", "pdf_summary"
        ],
        "endpoint_variants": ["inclusive", "end_exclusive"],
        "scenario_count": 8,
        "zero_flag_meaning": (
            "Outside documented attack intervals; "
            "not verified physically normal"
        ),
        "model_inputs_modified": False,
        "per_event_membership_preserved": True,
        "purpose": "Offline evaluation only",
    }
    (WORK / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    WORK.rename(FINAL)

    print("\nANNOTATION SUMMARY")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nSaved to: {FINAL}")
    print("Model inputs and original documents unchanged.")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
