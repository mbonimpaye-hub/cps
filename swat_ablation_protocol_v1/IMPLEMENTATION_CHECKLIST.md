# Implementation reconciliation

Source basis: three_dataset_development_review_20261023T005634_129099Z.zip and Eunice_Likotiko(2).pdf. Source hashes are recorded in archived_source_hashes.json. This is a static inspection of an archived source snapshot, not a claim about the latest Mac files or real-data reproduction. Current source collection is required before runner locking.

| Manuscript component | Archived implementation | Assessment / next requirement |
|---|---|---|
| Raw ridge score and candidate holdout threshold, IV-B/E | run_swat_lifecycle.ReproduceTrainer; run_swat_context_admission.AdmittedTrainer; swat_bounded_detectors | Consistent at interface level; verify the exact detector/residual implementation in runner reproduction |
| Frozen magnitude checker, IV-C | run_swat_magnitude_admission; swat_magnitude_context | Existing revised checker is loaded for the new run; do not recalibrate on development |
| Admission/quarantine, IV-D | engine.observe; context replay | Withheld observations excluded; no release/reassessment; figure2 still depicts reassessment and must be corrected |
| Candidate membership | engine.propose and AdmittedTrainer | Engine chooses bounded admitted buffer; trainer additionally enforces [14400,28740] endpoint/support restrictions. Record both sets, not just fit IDs |
| Fitting/holdout purge | AdmittedTrainer | Chronological80/20; strict end<first holdout start; at least100/30 |
| Threshold checks, Eq18 | engine.propose | Parent and initialization log bounds; rejection not clipping |
| Normal/control historical checks, Eq20 | engine._reference_check | Existing numerical controls; no implication of physical attack recall |
| Prospective shadow, Eqs21–24 | engine._advance / observe | All paired valid prospective windows, alarm reduction and binary disagreement; no context-stratified sensitivity test |
| Probation, Eq25 | engine._advance | Available in prior engine; deliberately absent from primary factorial ablation |
| Single scheduled update | replay proposal at28804 | Retain one attempt; no retry on rejected/insufficient data |
| Existing unfiltered and split-data controls | run_swat_magnitude_admission | Both adaptive controls retain promotion/probation. They do not supply the missing no-promotion admitted cell |
| Immediate-update timing | run_swat_lifecycle.replay | Prior direct_update applies after fitting at28804, unlike promotion at32404; cannot isolate gate effect from this old comparison alone |
| No-promotion admitted policy | Not present in inspected detailed SWaT replay | New runner adapter required |
| Matched delayed deployment without probation | Not present as the complete five-policy grid | New protocol behavior; new version, not exact reproduction of all earlier trajectories |

## Pre-execution checklist

- [ ] Current Mac source hashes compared with archived snapshot; differences explained.
- [ ] Runner has five named policies with explicit gate switches, not magic thresholds that approximate disabled checks.
- [ ] Frozen checker schema/order, scores and decisions reproduce saved clean evidence.
- [ ] Initial detector scores reproduce saved development values on the shared grid.
- [ ] A shared trainer creates identical candidate artifacts for identical admission data, irrespective of promotion setting.
- [ ] No-promotion policies cannot apply before the common deployment endpoint; transition endpoint scored with parent.
- [ ] Candidate data never include shadow/evaluation supports or intervention flags.
- [ ] Required-evidence availability is distinct from admit/reject outcome.
- [ ] No-fitting cases preserve parent and are reported; no data-horizon expansion.
- [ ] Static scores identical in later probe across poison variants.
- [ ] Paired actual suppression/background/new-alarm decomposition verified.
- [ ] Tests run without reserved or attack telemetry present.
- [ ] Input lock includes exact model, checker, references, construction code, runner and configuration hashes.
- [ ] Dataset role recorded as already inspected exploratory development, not untouched final confirmation.

## Manuscript changes already indicated

The newer Section IV explicitly excludes earlier proposed regime clustering, percentile normalization, quarantine release and functional-distance bounds. Do not implement these just to satisfy the old draft. Figure2 should match these exclusions. Abstract/introduction future promises should eventually be rewritten around completed evidence; they are not requirements to execute every possible threat model. The five-policy study measures attribution and cannot alone establish a novel effective defense.
