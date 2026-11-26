from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
RECORDS = ROOT / "outputs/research_records"
PILOTS = ROOT / "outputs/pilots"

checkpoint = RECORDS / "20261021T064549_565854Z"
register = pd.read_csv(checkpoint / "experiment_register.csv")

additions = [
    (
        "wadi_context_probe_suite_v1",
        "development sensitivity screen",
        "Clean scores reproduced; context response varied by channel.",
        "Most probes caused no admission change; no poisoning-resistance claim.",
    ),
    (
        "wadi_aggregation_comparison_v1",
        "unsuccessful aggregation alternatives",
        "Cross-channel maximum thresholds collapsed; top-three combined "
        "development admission was 48.07%.",
        "Top-three admitted no clean windows in the probe interval.",
    ),
    (
        "wadi_residual_magnitude_v1",
        "development scoring comparison",
        "Magnitude p90 admitted 94.41% of development windows; "
        "one of 126 predictor denominators used the numerical floor.",
        "Most bounded probes remained admitted; security benefit unestablished.",
    ),
    (
        "wadi_poison_replay_inputs_v1",
        "verified replay preparation",
        "Recomputed rank and magnitude context over four complete streams; "
        "clean score reproduction passed.",
        "Modification flags include poisoning and probe windows; "
        "they are evaluation annotations only.",
    ),
    (
        "wadi_threshold_poison_replay_v1",
        "development negative evasion result",
        "Direct updates showed small poisoning-induced threshold decreases; "
        "zero probe alarms were suppressed against probe-only counterparts.",
        "Admission-plus-promotion accepted no clean or poisoned updates; "
        "useful adaptation and recovery remain unestablished.",
    ),
    (
        "wadi_detector_positive_controls_v1",
        "detector stress diagnostic",
        "Global Isolation Forest responded to broad upward controls "
        "but barely to six-channel controls.",
        "Numerical controls lack validated physical feasibility.",
    ),
    (
        "wadi_channel_iforest_v1",
        "unsuccessful detector baseline",
        "Development alarm fraction 1.02%; zero-IQR normalization "
        "dominated scores; all 12 stress controls produced no alarms.",
        "170 of 177 development alarms had 2_FIT_003_PV as largest contributor.",
    ),
    (
        "wadi_channel_iforest_v2",
        "inactive alarm configuration",
        "Empirical-tail threshold equalled score ceiling 9.063578990581; "
        "strict greater-than rule produced no alarms.",
        "Zero alarm rate is a configuration failure, not successful detection.",
    ),
    (
        "wadi_pca_v1",
        "fixed exploratory detector baseline",
        "Retained 130 components; all 12 stress controls had 100% alarm "
        "fractions; development alarm fraction 12.66%.",
        "Only two bounded probe conditions added alarms; 2151 of 2187 "
        "development alarms had std__3_AIT_001_PV as largest residual.",
    ),
]

for run, status, finding, limitation in additions:
    record = {
        "run": run,
        "status": status,
        "finding": finding,
        "limitation": limitation,
        "output_present": (PILOTS / run).is_dir(),
        "evidence_path": f"outputs/pilots/{run}",
    }
    register = register.loc[~register["run"].eq(run)]
    register = pd.concat(
        [register, pd.DataFrame([record])], ignore_index=True
    )

# Include any saved run omitted from the interpreted register.
known = set(register["run"])
for folder in sorted(PILOTS.iterdir()):
    if (
        folder.is_dir()
        and folder.name not in known
        and (folder / "configuration.json").exists()
    ):
        register = pd.concat([
            register,
            pd.DataFrame([{
                "run": folder.name,
                "status": "inventoried; interpretation pending",
                "finding": "Inspect saved configuration and summary.",
                "limitation": "No result interpretation assigned automatically.",
                "output_present": True,
                "evidence_path": str(folder.relative_to(ROOT)),
            }]),
        ], ignore_index=True)

register["source_checkpoint"] = checkpoint.name
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
destination = RECORDS / f"experiment_register_{stamp}.csv"
register.to_csv(destination, index=False)

audit = ROOT / "outputs/audit/wadi_3_AIT_001_raw_verification.json"
note = RECORDS / f"research_status_{stamp}.md"
note.write_text(
    "# Research status\n\n"
    "WADI development remains exploratory. Final-test evaluation has not "
    "been performed according to the shared execution records.\n\n"
    "The source-recording change in 3_AIT_001_PV was verified against "
    "172800 original CSV values. Its operational cause remains unknown. "
    "Do not classify the episode as established benign drift.\n\n"
    "Channel-wise Isolation Forest development is closed after two "
    "unsuccessful configurations. Preserve global IF and PCA baselines.\n\n"
    "Useful benign adaptation, effective evasion poisoning, complete "
    "promotion governance, and rollback remain unvalidated.\n\n"
    "Next stage: specify a controlled adaptation-benefit experiment "
    "with separate anomaly-sensitivity evaluation and no evaluation "
    "labels supplied to the policy.\n\n"
    f"Raw verification evidence: {audit.relative_to(ROOT)}\n",
    encoding="utf-8",
)

print(f"Register entries: {len(register)}")
print(f"Missing output folders: {int((register['output_present'] == False).sum())}")
print(f"\nRegister: {destination}")
print(f"Status: {note}")
print("Checkpoint and experimental outputs unchanged.")
