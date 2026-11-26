# TEP normal-training audit v1

Reads ONLY the root member TEP_FaultFree_Training.csv from ~/Downloads/TEP.zip,
with 25000-row chunks. No extraction, filling, scaling, fitting or test/faulty
telemetry inspection. The same training member is read a second time for SHA256;
other ZIP entries are never opened. Does not hash the entire archive.

From this directory:

    "$HOME/AdaptationGovernance/.venv/bin/python" -W error -m unittest discover -s tests -v
    "$HOME/AdaptationGovernance/.venv/bin/python" -W error audit_training.py

Requires existing numpy/pandas only. CPU and memory bounded by chunk size plus
per-run counters. Output timestamped folder under outputs/audit/tep_training_*.
Includes summary.json, runs.csv and channels.csv. Existing outputs unchanged.

Validates exact 3-metadata +52-process schema, zero fault labels, positive integer
run/sample IDs, per-run first sample=1, sample increments=1 and contiguous run
blocks across chunk boundaries. Missing, invalid numeric and infinite process
cells are counted separately; finite ranges and constant channels are reported.
No physical sampling interval, run independence, timestamps, or partition rule is
inferred from IDs. Any bad sequence/data gives audit_pass=false; invalid schema,
labels/metadata cause an explicit error. No data are silently sorted or repaired.
No exact distinct-value counts or fitted scaling quantiles are computed here.

This audit describes a variant identified by the actual files/header, not a claim
that all Tennessee Eastman datasets share its generation protocol. Retain the
provider URL/documentation for later provenance and fault-semantics verification.
Faults must not automatically be described as adversarial attacks.
