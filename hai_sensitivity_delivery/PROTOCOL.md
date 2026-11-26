# Fixed HAI synthetic sensitivity screen v1

## Scope

A finite sensitivity screen for the unchanged HAI ridge baseline. No candidate
training, threshold adjustment, admission, promotion, probation or rollback.
No original attack telemetry, reserved normal telemetry, protected-reference or
context observations are read. This tests numerical detection responses, not
physical feasibility, stealth or security effectiveness.

The author inspected the archived clean baseline summary and four-hour alarms,
metadata and hashes, but no synthetic HAI probe outcomes were available when
this protocol was written. Targets are specified below, not selected by maximum
sensitivity or residual contributions. This is a new development screen, not
untouched confirmation of the SWaT mechanism.

## Fixed conditions: 24 total

Locations: 12, 36 and 60 hours from the start of the development partition.
Each intervention lasts exactly one hour. At each location test independently:

1. P1_FT01 alone, positive and negative.
2. P3_FIT01 alone, positive and negative.
3. Six channels jointly, positive and negative: P1_FT01, P1_LIT01, P1_PIT01,
   P2_SIT01, P3_FIT01, P4_ST_PT01.
4. All 55 modeled channels jointly, positive and negative (broad diagnostic).

Every changed channel receives a constant additive offset of +/-0.5 times its
own detector_fit training range. For preprocessed data the offset is divided by
that channel's frozen preprocessing scale. Values may extend outside physical
ranges; no clipping. This is not a bounded actuation attack or verified benign
change. Eligibility requires membership in the frozen model and nonzero training
range. No target replacements or unavailable-location replacements are allowed.
The two single targets are fixed flow-labelled channels from two processes;
these are not statistically independent process replications or a claim that
all modeled channels have continuous physical semantics.

All scenarios start from the same clean development array, never cumulatively.
Use baseline endpoints 59,69,79,...; evaluate only endpoints whose full declared
60-row support is within the changed hour. Each real condition has 355 pure
endpoints. Actual model inputs are other-channel values at lags 1 and 5; the
60-row support is the conservative convention frozen in the baseline. No boundary
transients, later recovery windows or original attack intervals enter the gate.

## Reproduction

Before probe scoring, reproduce the complete archived clean development trajectory:
row endpoints and timestamps exact, scores with atol=rtol=1e-10, alarms exact.
Read the trusted local pickle only after dependency hashes and the original
Python/numpy/pandas/sklearn versions match. The copied hai_ridge.py must match
the original baseline lock. No refitting even if reproduction fails. Source
array preservation, serialized model preservation and dependency hashes are
checked after scoring. Reproduction tolerances address floating arithmetic,
not permission to change alarm decisions.

## Metrics and gate

For matched clean alarms A and probe alarms B, additional alarms are !A & B;
suppressed alarms are A & !B. Report both separately, along with total clean and
probe alarms, score changes and denominator. Additional fraction uses ALL pure
endpoints, not only clean nonalarms. No point adjustment. The first argmax residual
channel is saved as a descriptive contributor with schema-order tie break; it
is not causal necessity.

A condition passes sensitivity if additional fraction >=0.8 AND at least ten
additional alarm endpoints. The finite screen passes only if BOTH:
- At each location, at least two of the six LIMITED conditions pass (four
  single-target/sign cases and two six-channel/sign cases).
- At least one of the two single targets passes in BOTH signs at at least two
  of the three locations.

Broad diagnostic cases never count toward either gate. Report every condition
and both target qualification results, including failures. These numerical
thresholds are experiment design criteria, not detection guarantees. Locations
and overlapping windows are not independent samples; no independent-window CI.
The single-target criterion prevents a broad or six-channel-only response from
being used to justify a single-channel poisoning evaluation.

If the gate fails, close this fixed screen; do not expand amplitudes, replace
targets, lower the gate, or add model configurations using its outcomes. If it
passes, a separate frozen adaptation/poisoning protocol may be designed; passing
alone demonstrates neither poisoning susceptibility nor useful protection.

## Inputs, lock and outputs

expected_dependencies.json pins uploaded baseline artifacts and the exact
preprocessing input hashes from its lock. Only development.parquet and metadata
are read from prepared_v2; no train/calibration/reserved Parquet values are read.
--check verifies dependencies and eligibility without model scoring. --freeze
creates an exclusive new lock. --run verifies identity then creates an exclusive
attempt marker. A failed attempt remains and blocks repetition; do not delete it.
Existing outputs and baseline files are never changed. Commit output atomically
only after final identity checks. Report any error before changing code or locks.

Outputs: probe_summary.csv, paired_windows.parquet, decision.json,
reproduction.json, frozen_identity.json and output_manifest.json. No model or
telemetry is copied into the result. Paired rows include endpoint timestamps,
source support bounds, clean/probe scores and alarms for independently checking
all counts. Earlier baseline retains model and full clean responses.
