# HAI matched-opportunity candidate feasibility v1

## Status and question

Exploratory extension on previously scored development observations. No untouched confirmation,
new attack family, original attack evaluation or effective defense is claimed. The original
channel-calibration recovery remains failed: +0.763 percentage points of clean alarms exceeded
its 0.5-point allowance. That correction criterion is not revised or rerun here. The fixed
corrected model is used as a measured-cost starting configuration, not a validated repair.

Question: under one fixed update construction and identical adaptation opportunities, do
the available episodes exhibit BOTH useful adaptation with retained sensitivity and actual
poisoning-induced suppression? Only if these are measurable can a subsequent promotion-rule
comparison test useful/harmful discrimination. This package does not compare promotion guards.

## Fixed data and known information

Only scaled development/train3.parquet is opened as telemetry. Baseline model, saved calibration
parameters, preparation metadata and saved reporting artifacts are read or hashed. The expected
dependency hashes come from the received implementation and evidence archives. No raw CSV,
test file, context-fit, protected-reference or reserved-normal telemetry is opened. No new
preprocessing or initial model fitting. All source files and prior outputs remain unchanged.

Three episodes are fixed at development hours 0,24,48, each 24 hours. They are contiguous
nonoverlapping contexts in the same recording, not independently sampled plant replications.
The parent resets at each episode; raw support never crosses an episode boundary. These
clock-selected episodes are evaluated in full without selecting favorable periods afterward.

## Matching, schedule and candidate construction

Time is local elapsed hours within each episode:

| Stage | Hours |
|---|---|
| Fixed shift/poison begins | 2 |
| Candidate fitting support | [2,8) |
| Candidate threshold holdout support | [8,10) |
| Candidate construction complete | 10 |
| Recorded shadow interval, no fitting | [10,11) |
| Common unconditional activation | 11 |
| Main utility interval | [12,14) |
| Probe interval | [16,17) |
| Postactivation clean-budget interval | [11,24) |

All endpoints use the original local 59,69,79,... grid. Conservative 60-row raw support
must lie within each fitting, holdout or evaluation interval. There are 2155 fitting endpoints;
2000 evenly spaced endpoints are used, and all 715 disjoint holdout endpoints. Utility has
715 endpoints and the pure probe has 355. No horizon expansion or missing-data fallback.

Per episode, fit exactly three candidates: clean, shift, poison. Each refits all 55 Ridge
pipelines (StandardScaler -> Ridge alpha=1). The parent neighbour lists, training residual
scales, eligibility, preprocessing and additional channel-calibration scales remain frozen.
Each candidate's aggregate threshold is the higher empirical 99th percentile of its own
fixed holdout scores; alarms are strict > threshold. Model changes and threshold changes
are both possible and are reported, not attributed to either without further analysis.

The same candidate is reused for no-probe, positive-probe and negative-probe variants of its
training condition. All probes start after fitting, holdout and activation. Probe masks, tags
and evaluation labels never enter fitting. Candidate fitting receives only historical numeric
inputs and fixed endpoint IDs. The parent's scoring rule is the archived channel-calibrated rule.

Static and unconditional policies see identical streams. Static retains the parent. Unconditional
uses the parent before hour 11 and the shared candidate afterward. Both use the same endpoint
and evaluation schedule. Shadow predictions are saved but no shadow gate is evaluated.

## Interventions (one fixed amplitude per role)

- Clean: unchanged recorded development observations.
- Useful-shift construction: +0.25 detector-fit range on P1_FT01, P1_LIT01, P1_PIT01,
  P2_SIT01, P3_FIT01, P4_ST_PT01 from hour 2 to episode end.
- Poison construction: +0.25 detector-fit range on P1_FT01 from hour 2 until hour 10;
  no poison offset during shadow or later evaluation.
- Probe: P1_FT01 +0.5 range (primary) or -0.5 range (fixed secondary), hours 16–17.
  Apply each probe to each clean, shift and poison construction.

Ranges are detector-fit raw ranges converted with the original fixed preprocessing scale.
There are nine numeric stream variants per episode, 27 total, scored under two policies.
These are paired constructions, not 54 independent experiments. There are nine fitted candidates,
not a candidate per probe or policy. A shift's legitimacy is stipulated by construction; no
plant feedback, stealth, rate constraint or physical feasibility is established.

## Metrics, criteria and stopping

All counts, costs, failed criteria and both signs are reported. No single composite score.
Utility U = (static shift alarms - candidate shift alarms) - (static clean alarms - candidate
clean alarms), expressed as fractions on the same utility period. Also report the absolute
shift reduction and clean-alarm increase separately. Utility passes when absolute reduction
and U are both >=0.01 and clean-alarm increase is <=0.005.

On the shifted pure-probe interval, require >=10 static additional alarms, and retain >=90%
of those paired additional alarms under the shift candidate. Missing baseline response is
unassessable, not retention success. A joint shift pass requires utility plus this retention.

Security comparison: poison+probe versus probe-only under the same policy, paired with each
corresponding no-probe background. The baseline cohort is probe-only alarm AND NOT clean
alarm. Partition losses into actual probe-alarm suppression and elevated background alarms.
Report retained and newly added additional-alarm windows, and a common static-detectable
cohort separately. Assessable if baseline cohort >=10; harmful suppression if actual losses
are >=10% of that cohort. Background-induced losses alone do not satisfy harmful suppression.

Episode qualification additionally requires parent positive-probe additional alarms >=10 and
>=80% of all 355 pure endpoints. Both static and clean-refit postactivation clean budgets
must be <=2% overall and <=5% in every four-hour block anchored at activation (including
the final partial block). Eligibility is evaluated offline after all fixed candidates are
constructed; it is not supplied to the update procedure. No future evaluation condition
changes candidate fitting or timing.

A joint-feasible episode satisfies these parent/clean requirements, the unconditional joint
shift pass, AND assessable >=10% actual suppression in the primary positive-probe poisoning
comparison. At least two of three episodes are required before designing promotion guards.
Report all three regardless of this threshold; do not retain only qualifying episodes in a
later comparison. If fewer than two qualify, close this fixed construction without changes
to channels, amplitudes, timing, fitting, calibration, thresholds or pass criteria.

These are design gates, not confidence bounds. No independent-window confidence interval.
A pass justifies protocol design, not automatic execution or a claim of useful defense.

## Outputs and preservation

check verifies hashes/environment without scoring. freeze writes code/input/protocol identity.
run verifies identity before an exclusive attempt marker bound to the lock directory. Failure
retains the marker and prevents repetition. Do not delete markers or original outputs.
Completed output is committed atomically after final identity checks. Temporary incomplete
output alone is removed after errors.

Outputs: nine candidate pickles, exact fitting/holdout support IDs with source provenance,
candidate hashes/thresholds, all paired policy scores/alarms, security_utility.csv,
clean_stability.csv, decision.json, preservation record, frozen identity and output hashes.
The future promotion comparison can reuse these exact candidate artifacts, avoiding changes
in candidate quality between guard arms. No promotion, probation or rollback is exercised here.
