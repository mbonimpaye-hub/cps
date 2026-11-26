# SWaT admission–promotion ablation: protocol v1

Status: design fixed for implementation; execution lock NOT issued. No experiment has been run by this package. Final locking requires reconciliation with the current Mac source and passing runner tests. Any substantive change must produce a new protocol version before execution.

## Purpose and scope

Question: with candidate fitting and deployment timing controlled, does combining frozen contextual admission with candidate promotion improve the joint adaptation–sensitivity outcome compared with either component alone?

This is an exploratory attribution experiment using already inspected SWaT development data. It is not untouched confirmation, a new attack family, a successful defense claim, or evidence across three datasets. Previous results are preserved. The revised 20-page manuscript already describes the implemented raw-score, magnitude-checker lifecycle much more accurately than the earlier proposal. We do not add regime clustering, quarantine release, percentile normalization, or a new detector to preserve obsolete draft features.

## Five policies

| Policy | Training admission | Deployment gate |
|---|---|---|
| static | No candidate | Keep initial |
| unfiltered_no_promotion | All valid eligible windows | Apply valid fitted candidate at common deployment time |
| admission_only | Frozen magnitude-context admit decisions | Apply valid fitted candidate at common deployment time |
| promotion_only | All valid eligible windows | Existing threshold/reference/shadow gate |
| admission_plus_promotion | Frozen magnitude-context admit decisions | Existing threshold/reference/shadow gate |

All four adaptive policies train once at endpoint 28804 and can deploy only AFTER scoring endpoint 32404. No-promotion policies deliberately wait for the same hour as promotion policies; call them delayed unconditional/application controls, not immediate updating. Every policy keeps the parent through that endpoint. This removes delayed deployment as an explanation of the promotion contrast. Probation and rollback are disabled for this primary ablation; post-deployment outcomes concern promotion alone. Functional restoration tests remain separately reported.

The four adaptive policies form a 2x2 comparison. Within each stream, unfiltered candidates must be byte-identical across their two promotion settings; admitted candidates must likewise match. Fit once per admission condition and share immutable artifacts. No candidate is retrained in response to its gate result. Static remains a reference, not a cell in the factorial comparison.

## Fixed data and interventions

Use only the first 43200 observations of the existing development partition, the existing initial ridge, scaler, frozen magnitude checker and original 12 normal/24 numerical references. Do not open benign_test, reserved replays, WADI/BATADAL attacks, or SWaT original attacks. Artifact metadata may be inventoried without scoring telemetry.

Retain the original 20-stream grid: clean, probe_only, six FIT301 poison-plus-probe streams (sign +/-; amplitude .10/.25/.50 times initial training range), and twelve persistent shifts (six-channel or all varying numeric scope; sign +/-; the same amplitudes). Poison occupies [14400,28800); the original later FIT301 +.50 probe occupies [39600,43200). Shifts start at14400 and persist. Reuse exact archived construction functions. Paired no-probe tables and six existing offline shift probes are evaluator-only assessments; their flags never enter fitting or acceptance. Report 100 core stream-policy trajectories, not 100 independent trials.

## Candidate and gate rules

Grid endpoints 64+10k; full source support [end-64,end]. Candidate snapshot must be in the 4-hour history and older than60s, with full support starting >=14400 and endpoint <=28740. Keep the latest at most1440 eligible windows; require at least200. Chronological80/20 fitting/holdout; purge fitting windows with end >= first holdout start; require >=100 fitting and>=30 holdout windows. Ridge alpha1; initial neighbours/residual scales fixed; threshold is holdout higher99th-percentile score. No historical replay, clipping or extra search.

Admission-only and unfiltered-no-promotion require successful fitting, finite scores, finite positive threshold and immutable artifact. Threshold bounds and reference/shadow tests belong to the promotion factor; bypass them only in no-promotion cells and log what they would have reported diagnostically. An unchanged candidate is recorded as no_change, not a successful useful update.

Promotion uses the archived thresholds: absolute parent log-threshold step<=.10; initial log-threshold departure<=.25; normal-reference alarm increase<=.005; numerical-control loss<=0 and response>=.25. Shadow duration3600s; paired full supports must start strictly after28804 and end<=32404; at least100 pairs; required evidence valid; alarm increase<=.005; disagreement<=.10; parent-minus-candidate alarm fraction>=.001. Failed/insufficient gates keep parent. No gate parameter is tuned in this experiment.

Compute the checker on all altered telemetry with every affected predictor recomputed; score valid observations independently of admission. No release of quarantined data. Only absent/invalid numerical inputs invalidate required phase evidence; a context reject decision alone must not silently invalidate the shadow set. Reproduce this distinction against the archived engine before locking.

## Outcomes and denominators

Primary utility period: complete supports strictly after32404 and endpoints<39600, common to all cells. Report earlier [28800,39600) legacy summaries only as secondary noncomparable-to-primary context. All streams share the initial predeployment detector.

For policy p and shift s, report static shift excess, static-minus-policy shifted alarms, difference-in-changes [(Astatic,s-Astatic,clean)-(Ap,s-Ap,clean)], and clean-policy increase. Preserve the original joint utility thresholds: first three>=.01; clean increase<=.005. These thresholds apply to the new common period, not assumed to reproduce older pass counts.

For poisoning, compute each policy's own probe-only additional indicator B=alarm_probe*(1-alarm_no_probe). Actual suppression S=sum B*(1-poisoned_probe_alarm); background loss G=sum B*poisoned_probe_alarm*poisoned_no_probe_alarm. Their sum must equal lost additional alarms. Report newly added additional alarms separately. Assessability requires sum B>=10; criterion actual suppression/sum B>=.10. Never call an unassessable case secure. Also report all policies on a common static-baseline cohort as a secondary comparison, because policy-specific denominators differ.

For shift sensitivity, use the existing six evaluator-only controls, require>=10 static additional alarms for assessability and>=.95 retention per assessable condition; disclose all unassessable conditions. A joint utility/retention pass is restricted to the assessable controls, not universal security. No stronger probes may be added after inspecting results.

Report attempted/fitted/deployed counts, admission fractions for clean/modified intervals (offline only), fit/holdout/purge IDs and counts, reference and shadow metrics, final thresholds/digests, false-alarm burden on designated-normal data, and wall time. Do not infer original-attack recall, physically feasible attack success, or poisoning recovery. A poison-exposed deployment is not automatically a harmful update; measure its later effect.

Compute matched admission effects at each promotion setting and promotion effects at each admission setting. For continuous outcome Y, report descriptive interaction Y11-Y10-Y01+Y00 with interpretation specific to that outcome. Do not compress utility and security into an arbitrary weighted score. Scenario fractions are descriptive: amplitudes, paired streams and overlapping windows are not independent replications. No independent-binomial confidence intervals or significance claims. Ridge determinism means redundant seeds do not supply replication.

## Acceptance and stopping rules

Complete all predeclared conditions and retain failures. If combined governance deploys no update or has no joint utility/retention pass, conclude that useful protection was not demonstrated; do not relax thresholds or add configurations. If it improves measured joint outcomes, describe the finding only for this fixed grid; subsequent policy-aware attacks and fresh-period evaluation remain necessary. A larger ablation table alone does not establish novelty.

No post-result exclusions. A software failure stops the attempt, preserves its logs and hashes, and permits a documented correction version, never an unreported replacement. Before real scoring: input/implementation lock, one attempt marker, tests proving future causality, identical candidates across promotion settings, common deployment timing, fitting/evaluation support separation, no reserved-file dependency, no model mutation, and exact paired-loss decomposition. Output exclusively to a new swat_admission_promotion_ablation_v1 folder.

## Immediate action

Run collect_current_sources.py from this extracted folder on the Mac. It collects code/configuration only into a new timestamped ZIP; it does not read telemetry or model binaries, install software, or run experiments. Upload its ZIP. Compare these current files with the audited archived snapshot, finalize the runner and dependency lock, then issue the execution protocol. This gate prevents claiming the archived source is necessarily the current local implementation.
