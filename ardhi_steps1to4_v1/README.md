# ARDHI manuscript: items 1–4, version 1

## Status

| Item | Status |
|---|---|
| 1. Consistency audit | Probe boundaries corrected from saved source; figures corrected; original material retained. Reserved 18/19 baseline identity reconciliation requires existing local replay files. |
| 2. Paired acceptance-evidence audit | Completed from saved SWaT responses and incorporated into the manuscript. |
| 3. Bounded parameter analysis | Completed: 14 settings × 3 archived candidates = 42 promotion assessments, no new training or deployments. |
| 4. Parent-sensitivity-matched references | Protocol, code and tests prepared. Real-data execution is pending on the Mac; no results are invented or included in the article. |
| 5. Additional targets/episodes | Not started. |

The manuscript is an evidence-grounded working revision, not a claim that all local analyses or public-release checks have finished.

## Manuscript files

Replace your main source with `revised_manuscript.tex` and replace the two identically named figures using `SWaT_Response_Mechanism.pdf` and `HAI_Calibration_Comparison.pdf`. Keep the existing class, bibliography, other figures and author photographs. `original_manuscript.tex` is an unchanged copy of the latest supplied text, and `manuscript_changes.diff` records edits.

All 56 original citation commands and 108 original labels are retained, as are the 16 original tables and numerical rows. Two new tables summarize paired evidence and the retrospective settings. The revised abstract has 200 whitespace-delimited words. No reserved-data or model results were changed to resolve inconsistencies. The full article has not been compiled because the class, bibliography and remaining assets were not supplied; recompile in your existing Overleaf project and review float placement.

## Completed scientific addition

The selected useful-shift and poisoned candidates have matching reference outcomes, threshold departures equal within 1e-12, and shadow reduction/disagreement of 2/354. Absolute shadow alarm rates differ (4→2 versus 2→0): this is equivalence of the statistics used by the specified constraints, not identical complete observations.

Across the 14 fixed retrospective settings, both candidates are accepted in ten and rejected in four; none separates acceptance. Setting zero required shadow benefit also accepts the clean refit, changing the own-policy poisoning baseline from 18 to 349 additional alarms and suppression from 12/18 to 343/349. This baseline is recomputed rather than held incorrectly constant.

`acceptance_results/` retains the protocol written before extraction, input hashes, exact statistics, comparison, all settings and engine validation. These are analyses of known development outcomes, not preregistered independent confirmation. Models, training, thresholds, references, phase durations and probation were not varied or newly executed. No inference of universal indistinguishability follows.

The numerical gate evaluator reproduces all three archived baseline decisions. All 42 decisions also agree with the original engine when supplied the same saved reference/shadow scores. Filler past observations only satisfy engine proposal preconditions: this is gate-logic validation, not reproduction of training. `audit_engine.py` is an unchanged copy of the original engine. See `acceptance_audit.py` and `tests/test_analysis.py`.

## What the local reference study does

The fixed target is FIT301, comparison channel AIT202, with disjoint initial predictor-dependency sets checked before selection. Twelve historical anchors generate 24 signed controls per design. Target-aligned controls use ±0.5 training range. The comparison library uses AIT202 amplitudes 0.125, 0.25, 0.5, 1 and 2, with the same one-channel budget, anchors, duration and number of controls.

Only the initial parent selects the comparison: its paired additional-alarm counts must match the aligned design exactly, separately for positive and negative controls, with at least ten total additional alarms. The smallest eligible amplitude wins. This matches parent binary sensitivity, NOT amplitude, residual-energy distribution or physical feasibility; amplitude differences are explicitly retained. The library is finite. If no match exists, analysis stops before candidate scoring, without a replacement channel, interpolation or wider search.

Selection is saved before loading candidate binaries or reading development telemetry. If matching succeeds, three archived candidates (clean, useful +25% six-channel shift and +25% FIT301 poison) are reused across broad, aligned and matched-comparison arms. The actual unchanged promotion engine is used, with equal activation time and no probation. Original broad decisions and saved candidate trajectories must reproduce before reporting. Utility, own-policy suppression, background losses and single-probe retention remain separate. The single-probe joint result does not replace the earlier six-probe qualification.

The runner opens historical reference and previously evaluated development telemetry only. It does not fit any model or open reserved/fault/attack source telemetry. It separately reads existing reserved prediction/configuration files to reconcile baseline identities; reading saved outputs is not a reserved experiment rerun.

## Run on the Mac

Download this zip into Downloads. From Terminal:

```bash
cd "$HOME/AdaptationGovernance" &&
python -m zipfile -e "$HOME/Downloads/ARDHI_steps1to4_revision_v1.zip" "$HOME/AdaptationGovernance" &&
cd ardhi_steps1to4_v1 &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error -m unittest discover -s tests -v &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error reference_match.py --check &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error reference_match.py --freeze &&
"$HOME/AdaptationGovernance/.venv/bin/python" -W error reference_match.py --run &&
"$HOME/AdaptationGovernance/.venv/bin/python" collect_review_results.py
```

The two integration tests are skipped by default if their evidence/source environment variables are absent; this is expected on the Mac. They were executed here, alongside ten other tests. The complete reference runner was exercised with the original engine and a deterministic synthetic test adapter, not with your absent model binaries. A successful software test is not an experimental success.

Existing implementations, completed output identities and all required input bytes are checked. `--freeze` records identities and protocol before new control outcomes. `--run` keeps an exclusive attempt marker, including on failure. Do not delete markers, modify dependencies, widen the library or rerun the same protocol to obtain a preferred outcome. Share errors for diagnosis.

New output:
`outputs/diagnostics/matched_reference_audit_v1/`

Upload this evidence zip after completion (including a no-match stopping outcome):
`outputs/research_records/swat_matched_reference_audit_v1_evidence.zip`

The export contains derived tables, predictions, events and manifests only; no source telemetry or model binaries. It excludes generated reference-feature NPZs.

For a separate read-only cohort audit if reference prerequisites are unavailable:

```bash
"$HOME/AdaptationGovernance/.venv/bin/python" reference_match.py --cohort-audit
```

This writes `outputs/diagnostics/reserved_baseline_identity_v1/`. Compare policy active digests, thresholds, endpoint IDs and additional-alarm membership; do not assume the 18-window policy baseline and 19-window static/contextual baseline use the same active configuration. If identical configurations and endpoint cohorts still produce different counts, the audit marks that unresolved rather than inventing an explanation.

## Remaining before submission

Incorporate the local matching outcome and cohort audit only after inspection. Bibliography metadata, public commit/tag availability, official department naming, template publication placeholders and the 2023 footer still need the missing source or author verification. The documented 19 October 2026 acquisition date is unchanged. No general defense, independent governance replication or physically feasible attack has been established. Item 5 remains separate.
