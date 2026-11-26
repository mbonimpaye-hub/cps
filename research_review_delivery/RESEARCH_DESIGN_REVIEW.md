# Adaptation governance for CPS monitoring: evidence and design review

Prepared 22 October 2026 (Japan). Status: exploratory development review.

## Decision

Pause detector/parameter search and preserve the completed runs. The evidence
supports reproducible preprocessing, a tested lifecycle implementation, and
several negative development findings. It does not yet establish beneficial
adaptation, poisoning resistance, or recovery on WADI. Do not move an unchanged
validation recipe to SWaT/BATADAL and describe that as independent confirmation.

Retain the research question, but revise the evaluation contract before fitting
another model. The first decisions concern the evidence needed to distinguish
legitimate changes from malicious telemetry, the meaning of a useful update,
and the assessment of harmful updates. Choosing another architecture does not
resolve those questions.

## Evidence scope

Numerical results below are transcribed from the user's execution outputs in
this conversation, including Pasted markdown(9).md. They have not been rederived
from the user's Mac artifacts in this review. The included read-only collector
consolidates those local records for verification; it performs no training or
new detector evaluation. These are not independent replications or confidence
intervals. The tests demonstrate selected implementation properties on synthetic
fixtures, not CPS security effectiveness.

The WADI normal/attack files were audited and processed into chronological
partitions with frozen training-only scaling. Reserved data were processed and
annotations inspected during preparation; therefore do not claim they have
never been accessed. No reserved-test detector evaluation or test-driven model
selection has been reported in the shared run outputs. Preserve that distinction.

SWaT and BATADAL file/header inventories exist; an equivalent completed modeling
pipeline has not been demonstrated for either. The downloaded BATADAL inventory
contains dataset03 and dataset04; the observed -999 annotation values are unknown,
not verified normal labels. WADI's unresolved annotation dates/endpoints and
the eight retained evaluation variants remain relevant to eventual attack tests.

## Consolidated development findings

### Baseline integration

| Partition/grid | Windows | Alarm windows | Alarm fraction | Reproduction |
|---|---:|---:|---:|---|
| Calibration, original endpoint offset | 17,275 | 172 | 0.9957% | Exact features, scores and alarms |
| Development, original endpoint offset | 17,275 | 134 | 0.7757% | Exact features, scores and alarms |
| Development, contextual endpoint offset | 17,274 | 142 | 0.8220% | Exact aligned static reproduction |

The endpoint-offset distinction is real: the original baseline starts at raw
row 59, while contextual replay starts at row 64. Do not combine these rows as
if they measured identical windows. No feature-extractor discrepancy was found.

### Actual Isolation Forest retraining, original development stream

| Policy | Fitted candidates | Applied updates | Alarm fraction | Final numerical-control response |
|---|---:|---:|---:|---:|
| Static | 0 | 0 | 0.8220% | 29.1667% |
| Unconditional retraining | 11 | 11 | 6.1017% | 0% |
| Admission-only retraining | 11 | 11 | 12.2033% | 0% |
| Full lifecycle | 11 | 0 | 0.8220% | 29.1667% |

All full-lifecycle candidates failed before shadow. Recorded first failures:
eight reference-guard failures and three threshold-bound failures. The diagnostic
reference responses show the latter three would also fail reference checks.
Consequently, relaxing the threshold bound alone would not produce promotions.

Reference evidence was small: 24 hourly normal windows and 48 broad numerical
controls. One additional normal-reference alarm is 4.1667%, so a 0.5-percentage-
point increase tolerance permits zero additional alarms on this set. The original
detector flagged only 14/48 controls. These checks are finite diagnostics; neither
reference integrity nor comprehensive attack coverage follows from them.

This run establishes withholding under the configured guards. It does not
exercise WADI shadow promotion, probation, rollback, or recovery after deployment.
Zero promotions are not a demonstration of useful adaptive monitoring.

### Isolation Forest candidate feasibility

The fixed grid contained the unchanged stream plus 12 numerical measurement
changes, with two fitted strategies per condition. No one of the 26 fitted
candidates met the combined criteria. On the unchanged evaluation prefix:

| Strategy | Alarm fraction |
|---|---:|
| Static | 1.0468% |
| Recent-only | 14.3754% |
| Historical replay, fixed 50/50 fit budget | 10.8165% |

For the strongest positive broad-channel shift, alarm fractions were 15.5618%,
14.3754%, and 12.4913%, respectively. Isolated reduction under that shift did not
offset the unchanged-control deterioration or satisfy safeguards and retention.
Most conditions had only one assessable probe out of six; the strongest positive
broad shift had two. Unassessable probes are not successful retention tests.

Recent-only alarm fractions were identical across this offset grid. Translation
of both training and evaluation inputs can explain this behavior in tree models;
the equality alone is not evidence of an implementation bug or of correct
physical adaptation. The causal separation tests passed, but implementation
tests do not validate the experimental premise.

### Bounded alternative detector screen

| Detector | Full-development alarm fraction | Limited probes passing | Viable candidate conditions | Proceed |
|---|---:|---:|---:|---|
| Lagged cross-channel Ridge | 12.7938% | 1/4 | 0 | No |
| Small autoencoder | 13.2280% | 1/4 | 0 | No |

The fixed rule required a full-development alarm fraction <=2%, at least two
limited probes with >=80% additional-alarm response, and a viable candidate
condition. Both failed. The run also differed from the archived IF in numeric
target scope and initial fitting count; it was a bounded resource screen, not
a fully matched architecture-comparison experiment.

The development stream contains the verified source-recording change in
3_AIT_001_PV of unknown operational cause. Those alerts must not automatically
be called false positives. The full-development alarm budget is an operational
screen, not an estimate of FPR. The included collector summarizes saved alerts
by time block, without relabeling, excluding, or rescoring any observations.
Even an alternative interpretation of the alarm budget would not by itself
resolve the failed limited-probe and candidate-feasibility requirements.

## Claims audit

| Claim | Current evidence | Assessment |
|---|---|---|
| Shared preprocessing reproduces the WADI baseline | Exact saved-score integration check | Supported for reported inputs/grid |
| Lifecycle preserves tested ordering and exclusion rules | Unit tests and toy promotion/rollback | Supported only for tested cases |
| Candidate fitting is separated from prospective evidence | Training IDs, purges, tests and runner structure | Implementation evidence; verify local audit bundle |
| Guards withhold the 11 examined WADI candidates | Rejection and training logs | Supported for this development run |
| Governance learns legitimate changes usefully | No viable candidate in completed screens | Not established |
| Governance resists effective adaptation poisoning | Earlier weak threshold probes; no validated fitted-model poisoning harm | Not established |
| Promotion and recovery work effectively on WADI | No real promotions or rollbacks in the fitted run | Not established |
| Context agreement proves telemetry integrity | Same stream supplies much of the evidence | Unsupported |
| The results generalize across three datasets | SWaT/BATADAL equivalent experiments pending | Unsupported |

Earlier global/channel-wise IF, PCA, rank/magnitude admission, threshold replay,
and numerical-control pilots must remain in the experiment register, including
negative findings. The four recent integration stages do not replace that history.

## Design problems to resolve

**1. Identifiability and the trusted evidence.** A numerical offset named benign
and the same offset named malicious are observationally identical to a monitor
given only that stream. A protected historical checkpoint cannot certify current
data. Admission, reference, shadow and prospective checks may also share failure
modes. State which current evidence is authenticated or otherwise trusted, its
coverage, and what happens when it is unavailable. If there is no independent
current evidence, frame the method as constrained risk management, not reliable
classification of authorized changes versus poisoning. A forged check that passes
does not necessarily trigger quarantine; conservative fallback cannot be promised
solely because an attacker controls many channels.

**2. A legitimate-change premise.** Existing numerical shifts are declared benign
by construction, not independently verified operating-regime changes. Need either
documented operational events and a defensible reference for their legitimacy,
or an explicitly controlled process/simulator experiment with known permitted
changes. A simulator would be a new, separate evaluation setting, with fidelity
limits and documented controls. Do not invent operator labels for public data or
give the policy evaluation labels as an authorization oracle.

**3. Harm and security sensitivity.** A changed threshold, contaminated buffer,
suppressed alarm, or weaker numerical-control response is not automatically a
missed physical attack. Specify attack objectives, channel budget, units and
constraints, process plausibility, knowledge/search budget, and observable harm.
Demonstrate sensitivity before adaptation. Compare poisoning-plus-identical-probe
against probe-only; never select only successful attack conditions after scoring.

**4. Utility and the source labels.** The first 12-hour prefix was chosen after
earlier pilots revealed an unresolved later episode. It is exploratory, not an
untouched validation set. Keep full-development results visible. Investigate the
episode using documentation if possible; do not drop the sensor or relabel the
episode to satisfy an alarm budget. Explain which alarms are operational burdens
and which have defensible normal/attack labels. Overlapping windows do not supply
independent event counts or simple binomial confidence intervals.

**5. Gate semantics for refitted detectors.** Raw score scales and threshold
calibration can change after refitting. A small relative threshold change alone
does not bound functional or parameter drift. The current reference set permits
no extra normal alarms and the candidate usefulness gate rewards alarm reduction.
Neither is a security guarantee. Any future policy revision needs a reasoned
behavioral contract, separately evaluated current/retained evidence, and a new
versioned development protocol—not retrospective gate relaxation.

## Proposed evaluation contract before another training run

Record the following decisions in a short co-author/supervisor review. This is a
scientific scope decision, not a tool permission requirement.

| Decision | Required concrete record |
|---|---|
| Intended contribution | Bounded update authorization/recovery properties, empirical adaptation security, or both; distinguish obligations |
| Trusted evidence | Exact source, availability, attacker exclusion and failure behavior; no vague probabilistic trust assumption |
| Legitimate operational change | Documented event/source or separately controlled setting; justification independent of detector scores |
| Harmful update | Evaluator-only harm definition and paired counterfactual, with no labels fed to policy |
| Sensitivity prerequisite | Fixed plausible attack cases that the initial detector can detect; all cases and failures retained |
| Utility prerequisite | A measurable need for adaptation plus a no-change control and operational alarm budget grounded in the setting |
| Recovery evidence | A harmful promoted update, evidence available at decision time, restoration, data exclusion and fresh-data recovery metrics |
| Protocol freeze | Grid, policies, budgets, seeds, sample support, metrics, annotations, missingness and stop conditions |
| Reserved data | Which partitions remain unused for model evaluation and how final choices will be locked before evaluating them |

Recommended scope: retain adaptation governance as the research question, but
limit current manuscript statements to implemented/tested lifecycle behavior and
negative WADI development evidence until the legitimacy, harm and evidence
contracts are resolved. A narrow implementation contribution would still need
novelty assessment and a substantially stronger validation harness; unit tests
alone are not a journal contribution.

## Immediate next actions

1. Run the included collector on the Mac and retain its timestamped audit ZIP.
   It checks/copies saved tables, plans and logs and summarizes existing prediction
   files by block. It fits nothing and reads no raw process datasets or reserved
   test predictions.
2. Verify the consolidated values against those artifacts. Preserve code versions,
   all attempted configurations and the negative findings. Existing records are
   local provenance; arrange a separate backup of the project before further work.
3. Review the evaluation-contract table with the co-author/supervisor. If suitable
   legitimacy and harm evidence cannot be established, narrow or revise the scope.
4. Only after that decision, specify the next version of the evaluation. SWaT and
   BATADAL can then provide separately audited tests of that contract rather than
   another attempt to obtain favorable outcomes.

No recommendation here is an assurance of acceptance by a particular journal.
