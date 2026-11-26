# Review of implementation_review.zip

## Scope and evidence

Reviewed the supplied archive by listing all entries, parsing all 43 Python
scripts, and inspecting the critical update, promotion, replay, partition,
intervention, and evaluation paths. The archive contains 65 entries including
directories, 57 files total, and one timestamp-fix backup. The source inventory
records Python paths/functions. No datasets, fitted artifacts, saved pilot
outputs, or live Mac environment were included. This is a source review plus
new lifecycle verification; previously shared numerical outcomes have not been
independently rerun against the source datasets here.

## Findings

| Area | Existing implementation | Implication and response |
|---|---|---|
| Chronology | Partition plan separates detector/context fitting, calibration, protected reference, development and final tests | Retain the split and timestamp conventions; a general engine must not auto-merge partitions |
| Features | Repeated 60-s window mean, population std, last, and last-minus-first construction | Added a shared constructor with exact pilot-order comparison test |
| Adaptation history | Original threshold script has 1,000-window count buffer; v2 and promotion use four-hour history | Use fixed time horizons and explicit recent-window guard; do not confuse versions |
| Candidate type | Existing promotion/replay changes thresholds on a frozen detector | Added an adapter that actually fits a new IF artifact, separately calibrating its threshold |
| Candidate timing | Existing promotion uses raw window starts after creation, predicts before promotion | Preserved and tested causality, extended to probation and rollback |
| Promotion checks | Candidate reference and prospective alarm increases must be <= parent + tolerance | Raising thresholds is favoured; these checks alone cannot preserve anomaly sensitivity |
| Positive controls | Existing promotion has no retained positive-control guard | New policy requires declared normal references AND positive controls; absent controls prevent promotion |
| Benefit | `minimum_adaptation_benefit_required` is false | New engine has a positive minimum shadow alarm-reduction proxy, documented as insufficient evidence of legitimacy |
| Bounds | `threshold_bounds` is false | Added parent-step and original-anchor threshold bounds; no claim of generic weight-distance bounds |
| Probation/recovery | No probation or rollback in pilot policy | Added fresh probation interval, exact parent artifact restoration, buffer purge, raw-overlap exclusion and cooldown |
| Contamination | Prior replay labels are evaluation-only | New observation interface contains no attack annotation; upstream admission still must be recomputed on altered data |
| State evidence | Replay reuses state concerns after checking state channels/missingness unchanged | Valid for those numeric-only manipulations; this exception must not be generalized to state attacks |
| Governance variants | Many scripts mix policy, I/O, features, scoring and experiment execution | New engine separates lifecycle from datasets, fitting adapters and contextual evidence |
| Results | Pilots retain negative results and distinguish alarm rates from recall | Preserve all old outputs and keep the new implementation separate |

## Important methodological boundaries

The new retained-control guard introduces an explicit evidence requirement. It
must NOT be filled with final test attacks or secretly chosen after looking at
final outcomes. Training-derived synthetic controls are acceptable development
stress evidence, with their construction and limitations reported. Passing them
does not certify coverage against unknown attacks.

Two evidence sources derived from the same compromised telemetry are not
independent merely because their algorithms differ. Positive shadow utility
can also be induced by an adversary. Bounds, controls and rollback are proposed
risk-limiting decisions whose actual utility must be evaluated.

The source-normal recording episode for 3_AIT_001_PV must retain its unresolved
status. Do not remove the channel or reclassify its interval to obtain favourable
results. Existing source verification and decomposition remain part of the
research record.

No evidence currently establishes useful benign adaptation or persistent-evasion
prevention. A functioning lifecycle is necessary but not sufficient for either.
The source main-method text should be revised to distinguish implemented
mechanics from empirical claims. Add the new run and this package to the
experiment register when installed on the Mac.
