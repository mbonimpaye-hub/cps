from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform
import shutil
import subprocess
import sys

import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
OUT = ROOT / "outputs" / "research_records" / stamp
OUT.mkdir(parents=True, exist_ok=False)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# Snapshot implementation and configuration without modifying originals.
snapshot_records = []

for directory in ("scripts", "configs"):
    source = ROOT / directory
    if not source.exists():
        continue

    for path in sorted(source.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue

        relative = path.relative_to(ROOT)
        destination = OUT / "snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)

        snapshot_records.append({
            "path": str(relative),
            "bytes": path.stat().st_size,
            "sha256": sha256(destination),
        })

pd.DataFrame(snapshot_records).to_csv(
    OUT / "implementation_manifest.csv", index=False
)

# Inventory and hash pilot artifacts without deserializing models.
artifact_records = []
summary_frames = []
pilots = ROOT / "outputs" / "pilots"

if pilots.exists():
    for run in sorted(pilots.iterdir()):
        if not run.is_dir():
            continue

        for path in sorted(run.rglob("*")):
            if not path.is_file():
                continue

            relative = path.relative_to(ROOT)
            artifact_records.append({
                "run": run.name,
                "path": str(relative),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            })

            # Preserve small reports and configurations in the checkpoint.
            if (
                path.suffix.lower() in {".csv", ".json", ".txt"}
                and path.stat().st_size <= 5_000_000
            ):
                destination = OUT / "pilot_reports" / path.relative_to(pilots)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)

            if path.name == "summary.csv":
                try:
                    frame = pd.read_csv(path)
                    frame.insert(0, "source_run", run.name)
                    frame.insert(
                        1, "source_summary", str(relative)
                    )
                    summary_frames.append(frame)
                except Exception as error:
                    print(f"Could not consolidate {relative}: {error}")

pd.DataFrame(artifact_records).to_csv(
    OUT / "pilot_artifact_manifest.csv", index=False
)

if summary_frames:
    pd.concat(summary_frames, ignore_index=True, sort=False).to_csv(
        OUT / "consolidated_pilot_summaries.csv", index=False
    )

# These notes document interpretation; saved summaries remain the
# authoritative source for numerical results.
experiments = [
    {
        "run": "wadi_static_iforest_v1",
        "status": "superseded",
        "finding": "Runtime overflow warnings prompted scaling diagnostics.",
        "limitation": "Do not use as the corrected baseline.",
    },
    {
        "run": "wadi_static_iforest_v2",
        "status": "development baseline",
        "finding": (
            "Corrected scaling; warning-as-error execution completed. "
            "Original development window alignment differs from later pilots."
        ),
        "limitation": "Static detection performance on final tests not evaluated.",
    },
    {
        "run": "wadi_temporal_checker_v3",
        "status": "current temporal pilot",
        "finding": (
            "67 supported numeric targets; midpoint residual ranks; "
            "development admission fraction approximately 0.944541."
        ),
        "limitation": "Temporal agreement does not establish telemetry integrity.",
    },
    {
        "run": "wadi_cross_channel_checker_v2",
        "status": "current cross-channel pilot",
        "finding": (
            "59 targets qualified within context_fit; development admission "
            "fraction approximately 0.870383."
        ),
        "limitation": (
            "Correlations are statistical evidence, not verified physical laws."
        ),
    },
    {
        "run": "wadi_state_checker_v1",
        "status": "current state pilot",
        "finding": (
            "54 state channels; no unseen-state or transition concerns "
            "in the scored calibration and development windows."
        ),
        "limitation": "Observed codes do not establish their physical semantics.",
    },
    {
        "run": "wadi_combined_context_v1",
        "status": "combined admission pilot",
        "finding": "Development admission fraction approximately 0.841322.",
        "limitation": (
            "Checks share telemetry; their agreement is not independent evidence."
        ),
    },
    {
        "run": "wadi_threshold_adaptation_v1",
        "status": "superseded comparison",
        "finding": "Count-limited buffers gave policies different historical spans.",
        "limitation": "Use the matched-horizon version for the revised comparison.",
    },
    {
        "run": "wadi_threshold_adaptation_v2",
        "status": "development ablation",
        "finding": (
            "Matched four-hour history: static alarm fraction 0.008220; "
            "always-adapt 0.015457; admission-only 0.064027."
        ),
        "limitation": (
            "Admission-conditioned score quantiles can reduce thresholds "
            "and increase alarms on the full stream."
        ),
    },
    {
        "run": "wadi_threshold_promotion_v1",
        "status": "incomplete promotion pilot",
        "finding": (
            "All-data policy promoted 3 candidates; admission-based policy "
            "promoted none."
        ),
        "limitation": (
            "Alarm-increase checks favour threshold increases. "
            "No demonstrated poisoning resistance, bounds, or rollback."
        ),
    },
    {
        "run": "wadi_intervention_static_scores_v1",
        "status": "development negative control",
        "finding": (
            "Original probe produced the same 19 alarm windows as the "
            "clean counterpart over 354 pure probe windows."
        ),
        "limitation": (
            "Does not establish incremental probe detection or poisoning success."
        ),
    },
    {
        "run": "wadi_probe_suite_v1",
        "status": "development sensitivity screen",
        "finding": (
            "None of 36 bounded single-channel conditions produced "
            "additional static-detector alarm windows."
        ),
        "limitation": (
            "Persistent probe windows only; no claim of physical "
            "realizability or successful adaptation poisoning."
        ),
    },
]

for item in experiments:
    item["output_present"] = (pilots / item["run"]).is_dir()
    item["evidence_path"] = f"outputs/pilots/{item['run']}"

pd.DataFrame(experiments).to_csv(
    OUT / "experiment_register.csv", index=False
)

environment = {
    "created_utc": stamp,
    "python": sys.version,
    "platform": platform.platform(),
    "python_executable": sys.executable,
    "project_root": str(ROOT),
    "raw_data_loaded_by_checkpoint": False,
    "models_executed_by_checkpoint": False,
    "pilot_outputs_copied_in_full": False,
    "note": (
        "Model and score artifacts are hashed in place. This checkpoint "
        "copies implementation, configuration, and small pilot reports; "
        "it is not a full backup of datasets or pilot artifacts."
    ),
}
(OUT / "environment.json").write_text(
    json.dumps(environment, indent=2) + "\n", encoding="utf-8"
)

result = subprocess.run(
    [sys.executable, "-m", "pip", "freeze"],
    capture_output=True, text=True, check=True
)
(OUT / "requirements_freeze.txt").write_text(
    result.stdout, encoding="utf-8"
)

notes = """# Research checkpoint

## Scope
WADI is the first dataset under active experimental development.
SWaT and BATADAL experiments remain pending.

## Evaluation status
The pasted execution records indicate that final test partitions have not
been used for model or policy evaluation. This checkpoint does not
independently verify historical access.

## Interpretation
Development alarm fractions are not attack recall.
Suppressed alarms are not established missed attacks.
Context acceptance does not prove that telemetry is uncompromised.
Threshold-only pilots do not validate model-retraining governance.
Poisoning resistance and complete recovery remain unestablished.

## Next experiment
Evaluate the same 36 development probe conditions using the frozen
temporal and cross-channel checkers. Recompute evidence from altered
telemetry, retain paired clean comparisons, and report every condition.

## Reporting
Use saved summaries for numerical values. Preserve superseded runs and
negative findings. Freeze the final protocol before final-test evaluation.
"""
(OUT / "research_status.md").write_text(notes, encoding="utf-8")

print("\nRESEARCH CHECKPOINT COMPLETE")
print(f"Implementation/configuration files: {len(snapshot_records):,}")
print(f"Pilot artifacts inventoried: {len(artifact_records):,}")
print(f"Summary tables consolidated: {len(summary_frames):,}")
print(f"Experiment register entries: {len(experiments):,}")
print(f"\nSaved to: {OUT}")
print("\nExisting datasets, models, and experimental outputs unchanged.")
print("This checkpoint is not a full external backup.")
