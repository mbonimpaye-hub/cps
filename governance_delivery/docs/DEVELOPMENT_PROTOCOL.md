# Main evaluation protocol: development specification

Status: implementation foundation, not a finalized or preregistered experiment.
The earlier WADI pilots are exploratory. The exact scenario matrix and policy
parameters must be written and frozen before the next main experiment. Do not
claim they were prespecified before the completed pilots.

## Immediate implementation gates

- Run lifecycle tests and the two toy examples on the Mac.
- Reproduce static detector scores after replacing duplicated feature code with
  the shared constructor. Do not silently change endpoint offsets.
- Connect the existing temporal/cross-channel/state checkers to each actual
  received stream; validation labels and synthetic schedules stay in the scorer.
- Fix the source and generation procedure of normal references and positive
  controls. If these assumptions are absent, report inability to authorize an
  update, rather than bypassing guards.
- Exercise threshold and fitted-model candidates separately with provenance:
  fitting records, calibration suffix, shadow interval, promotion, probation,
  rollback and data exclusion. Profile real fitting/score costs separately from
  event-time replay.

## Dataset preparation

Preserve WADI's existing chronological partitions and annotation sensitivity
variants. SWaT and BATADAL need their own audited preparation before equivalent
runs. Their sampling intervals, labels, warm-up periods, available normal-data
lengths, and incomplete labels differ; do not copy WADI's row counts/durations.
BATADAL -999 labels remain unknown, not automatic normal labels. Windows must
not cross partition boundaries. Scalers and initial detectors use fitting data
only. Final test data must not select policies or interventions.

## Scenario matrix to freeze

Specify for every scenario: dataset partition, unique scenario ID, origin,
channel budget, exact target-selection rule, direction, amplitude units, temporal
constraints, replay source if any, duration, attack knowledge, admission-policy
awareness, and matched control stream. Record all search attempts and budgets
for any adaptive attack. Do not report only successful channels or runs.

Include clean/no-change, synthetic declared-benign measurement changes,
probe-only, poisoning-only, poisoning-plus-identical-probe, and benign-change
plus probe conditions. Distinguish numerical telemetry manipulations from
physically validated process interventions. A physical process change is not
established by labelling an arbitrary feature offset benign.

No proposed amplitude or regime should be accepted just because it creates
favourable detector degradation. Use a finite scenario grid specified before
scoring it. A failed utility premise is a reportable result. Identical telemetry
under a benign/attack name cannot be distinguished without extra evidence;
include this ambiguity as a limitation and abstention case.

## Comparators

Use the same initialized detector, initial threshold, preprocessor, update
schedule, historical horizon, fitting budget and random seeds for comparable
policies. Compare static, unconditional adaptation, admission-only, promotion-
only, full lifecycle, and never-promote. Static and never-promote may have the
same predictions; the latter must still report attempted/withheld candidates.
Separate threshold-only and fitted-model experiments. Enable/disable modules
explicitly; do not emulate a comparator by opportunistically changing tolerances.
A future runner must implement these comparators: this package only implements
the guarded lifecycle and trainer primitives.

## Primary outcomes and safeguards against misleading success

Report event recall, window precision/recall where labels support them, unadjusted
alarm burden, event detection delays (with missed events reported), adaptation
benefit relative to static AND the matched no-change control, candidate admission
and promotion counts, attempted harmful updates, accepted contaminated windows,
probation failures, rollback delay, and fresh-data recovery delay. Define what
makes an update harmful using evaluation evidence independent of its acceptance.
Do not equate any contaminated update with proven harm.

Count unique modified raw timestamps separately from overlapping contaminated
windows. Freeze or explicitly continue adaptation during probes identically
across comparators. Separate poisoning's effect from probe effects by comparing
poison-plus-probe with probe-only. Reduced alarms alone is not adaptation benefit;
zero promotions alone is not resistance. Report an operational trade-off rather
than a single success score that rewards permanent refusal.

Evaluate correlated overlapping windows with time/event-level summaries. Any
confidence intervals must respect temporal dependence. Seed repetition addresses
model stochasticity, not the number of independent physical attack events.
Do not use point adjustment to hide within-event misses. Keep WADI's annotation
scenarios in a sensitivity appendix and report unknown labels as unknown.

## Selection and final evaluation

Set an explicit practical clean-alarm budget and minimum retained detection
requirement before main development comparison. Final choices can use development
only and must retain the full development search record. Freeze code hashes,
scenario definitions, parameter values, seeds, metrics, provenance and handling of
missing/unresolved labels. Run reserved tests once for the locked method. Further
changes after seeing them create a new exploratory stage, not an untouched test.

## Stop conditions

If no method both adapts usefully and retains sensitivity under the fixed
conditions, report the result and revisit the contribution. Do not manufacture
an authorized-change oracle or remove difficult source channels. Do not describe
this package's unit tests as ICS security effectiveness evidence.
