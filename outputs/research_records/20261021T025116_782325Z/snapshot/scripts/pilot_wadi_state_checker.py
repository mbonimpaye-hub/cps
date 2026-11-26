from pathlib import Path
import json
import tempfile
import shutil

import joblib
import numpy as np
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
SOURCE = ROOT / "data/processed/wadi/partitioned_filled"
FINAL = ROOT / "outputs/pilots/wadi_state_checker_v1"
WORK = Path(tempfile.mkdtemp(
    prefix="states_", dir=FINAL.parent
))

WINDOW = 60
STRIDE = 10
GUARD = 5
TOLERANCE = 1e-8

try:
    if FINAL.exists():
        raise FileExistsError(f"Already exists: {FINAL}")

    schema = pd.read_csv(
        ROOT / "configs/wadi/channel_types_provisional.csv"
    )
    channels = schema.loc[
        schema["provisional_role"].eq("state_candidate"),
        "channel",
    ].tolist()
    assert len(channels) == 54

    columns = (
        ["timestamp"] + channels
        + [f"missing__{c}" for c in channels]
    )

    context = pd.read_parquet(
        SOURCE / "context_fit.parquet", columns=columns
    )
    models = {}

    for channel in channels:
        values = context[channel].to_numpy(dtype=float)
        missing = context[
            f"missing__{channel}"
        ].to_numpy(dtype=bool)
        integer = np.isclose(
            values, np.rint(values),
            rtol=0, atol=TOLERANCE,
        )
        valid = ~missing & integer

        # Fit categorical codes only from observed integer states.
        states = np.rint(values).astype(np.int64)
        known_states = np.unique(states[valid])
        pair_valid = valid[1:] & valid[:-1]
        pairs = np.column_stack([
            states[:-1][pair_valid],
            states[1:][pair_valid],
        ])
        known_pairs = np.unique(pairs, axis=0)

        assert len(known_states)
        assert len(known_pairs)

        models[channel] = {
            "states": known_states,
            "transitions": [
                tuple(pair) for pair in known_pairs.tolist()
            ],
            "constant_in_context": len(known_states) == 1,
        }

    del context

    def score(frame):
        n = len(frame)
        unavailable = np.zeros(n, dtype=bool)
        unseen_state = np.zeros(n, dtype=bool)
        unseen_transition = np.zeros(n, dtype=bool)

        for channel in channels:
            values = frame[channel].to_numpy(dtype=float)
            missing = frame[
                f"missing__{channel}"
            ].to_numpy(dtype=bool)
            integer = np.isclose(
                values, np.rint(values),
                rtol=0, atol=TOLERANCE,
            )
            valid = ~missing & integer
            states = np.rint(values).astype(np.int64)

            unavailable |= ~valid
            unseen_state |= (
                valid
                & ~np.isin(states, models[channel]["states"])
            )

            known_pair = np.zeros(n - 1, dtype=bool)
            for previous, current in models[channel]["transitions"]:
                known_pair |= (
                    (states[:-1] == previous)
                    & (states[1:] == current)
                )

            valid_pair = valid[:-1] & valid[1:]
            unseen_transition[1:] |= valid_pair & ~known_pair
            unavailable[1:] |= ~valid_pair

        ends = np.arange(GUARD + WINDOW - 1, n, STRIDE)
        starts = ends - WINDOW + 1

        def window_counts(mask):
            prefix = np.r_[0, np.cumsum(mask, dtype=np.int64)]
            return prefix[ends + 1] - prefix[starts]

        counts_state = window_counts(unseen_state)
        counts_transition = window_counts(unseen_transition)
        counts_unavailable = window_counts(unavailable)

        return pd.DataFrame({
            "timestamp": frame["timestamp"].iloc[ends].to_numpy(),
            "unseen_state_samples": counts_state,
            "unseen_transition_samples": counts_transition,
            "unavailable_evidence_samples": counts_unavailable,
            "provisional_quarantine": (
                (counts_state > 0)
                | (counts_transition > 0)
                | (counts_unavailable > 0)
            ),
        })

    calibration = pd.read_parquet(
        SOURCE / "calibration.parquet", columns=columns
    )
    calibration = calibration.iloc[
        len(calibration) // 2:
    ].reset_index(drop=True)

    summaries = []
    for name in ("calibration_threshold_half", "development"):
        if name == "calibration_threshold_half":
            frame = calibration
        else:
            frame = pd.read_parquet(
                SOURCE / "development.parquet", columns=columns
            )

        result = score(frame)
        result.to_parquet(
            WORK / f"{name}_scores.parquet",
            index=False, compression="zstd",
        )

        summaries.append({
            "partition": name,
            "windows": len(result),
            "unseen_state_window_fraction": float(
                result["unseen_state_samples"].gt(0).mean()
            ),
            "unseen_transition_window_fraction": float(
                result["unseen_transition_samples"].gt(0).mean()
            ),
            "unavailable_window_fraction": float(
                result["unavailable_evidence_samples"].gt(0).mean()
            ),
            "quarantine_fraction": float(
                result["provisional_quarantine"].mean()
            ),
        })

    joblib.dump(models, WORK / "state_checker.joblib")

    (WORK / "configuration.json").write_text(json.dumps({
        "status": "categorical support pilot",
        "fit_partition": "context_fit",
        "state_channel_count": len(channels),
        "constant_state_channels": [
            c for c in channels if models[c]["constant_in_context"]
        ],
        "transition_interval_seconds": 1,
        "window_samples": WINDOW,
        "stride_samples": STRIDE,
        "initial_history_guard_samples": GUARD,
        "integer_tolerance": TOLERANCE,
        "rule": (
            "Quarantine windows containing any unsupported state, "
            "unsupported transition, or unavailable evidence"
        ),
        "physical_code_meanings_assumed": False,
        "final_tests_read": False,
        "adaptation_performed": False,
    }, indent=2) + "\n")

    pd.DataFrame(summaries).to_csv(
        WORK / "summary.csv", index=False
    )
    WORK.rename(FINAL)

    print("\nSTATE CHECKER SUMMARY")
    print(f"State channels: {len(channels)}")
    print(
        "Constant-state channels:",
        sum(m["constant_in_context"] for m in models.values()),
    )
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"\nSaved to: {FINAL}")

except Exception:
    shutil.rmtree(WORK, ignore_errors=True)
    raise
