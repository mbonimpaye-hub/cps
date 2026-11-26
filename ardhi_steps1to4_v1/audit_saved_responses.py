"""Retrospective extraction from saved outputs; no model loading or fitting.

python audit_saved_responses.py --evidence-dir /path/to/evidence-zips --out audit
Requires numpy, pandas and pyarrow. Output directories must not exist.
"""
from pathlib import Path
from zipfile import ZipFile
import argparse, hashlib, io, json
import numpy as np
import pandas as pd


def run(evidence_dir, out):
    out.mkdir(parents=True, exist_ok=False)
    used = []
    def read(z, archive, member):
        data = z.read(member)
        used.append(dict(archive=archive.name, member=member,
                         sha256=hashlib.sha256(data).hexdigest()))
        return data
    arc = evidence_dir / 'swat_response_mechanism_v1.zip'
    with ZipFile(arc) as z:
        prefix = 'swat_response_mechanism_v1/'
        def channel_table(snapshot, context):
            member = f'{prefix}{snapshot}/{context}_channels.parquet'
            d = pd.read_parquet(io.BytesIO(read(z, arc, member)))
            assert not d.duplicated(['endpoint_or_reference_id', 'channel']).any()
            d = d.pivot(index='endpoint_or_reference_id', columns='channel',
                        values='normalized_residual')
            assert np.isfinite(d.to_numpy()).all()
            return d
        summary = pd.read_csv(io.BytesIO(read(z, arc, prefix+'response_summary.csv')))
        r = summary[(summary.snapshot == 'poison25_refit') &
                    (summary.intervention == 'original') & (summary.context == 'later_probe')]
        assert len(r) == 1
        threshold = float(r.threshold.iloc[0]); cutoff = np.expm1(threshold)
        contexts = ['later_probe', 'later_no_probe']
        clean = {c: channel_table('clean_refit', c) for c in contexts}
        poison = {c: channel_table('poison25_refit', c) for c in contexts}
        for c in contexts:
            pd.testing.assert_index_equal(clean[c].index, poison[c].index)
            pd.testing.assert_index_equal(clean[c].columns, poison[c].columns)
            assert len(clean[c]) == 354
        pd.testing.assert_index_equal(clean[contexts[0]].index, clean[contexts[1]].index)
        baseline = (clean['later_probe'].max(axis=1) > cutoff) & ~(
            clean['later_no_probe'].max(axis=1) > cutoff)
        assert int(baseline.sum()) == 349
        group = ['FIT201', 'DPIT301', 'FIT301', 'FIT601']
        outside = [c for c in clean[contexts[0]] if c not in group]
        for c in contexts:
            np.testing.assert_allclose(clean[c][outside], poison[c][outside],
                                       rtol=1e-10, atol=1e-12)
        variants = [('poisoned', [])] + [('restore_'+j, [j]) for j in group]
        variants += [('restore_group', group)]
        variants += [('restore_group_except_'+j, [k for k in group if k != j]) for j in group]
        rows = []
        for name, restored in variants:
            alarms = {}
            for c in contexts:
                q = poison[c].copy()
                q.loc[:, restored] = clean[c].loc[:, restored]
                alarms[c] = q.max(axis=1) > cutoff
            pr, bg = alarms['later_probe'], alarms['later_no_probe']
            rows.append(dict(intervention=name, restored_channels=';'.join(restored),
                threshold=threshold, probe=int(pr.sum()), background=int(bg.sum()),
                additional=int((pr & ~bg).sum()), baseline_additional=int(baseline.sum()),
                actual_suppressed=int((baseline & ~pr).sum()),
                background_loss=int((baseline & pr & bg).sum())))
            if not restored or restored == group:
                snapshot = 'poison25_refit' if not restored else 'clean_refit'
                pairs = pd.read_parquet(io.BytesIO(read(z, arc,
                    f'{prefix}{snapshot}/original_paired_probe.parquet'))).set_index('end')
                np.testing.assert_array_equal(pr.to_numpy(), pairs.loc[pr.index].probe_alarm.to_numpy())
                np.testing.assert_array_equal(bg.to_numpy(), pairs.loc[bg.index].no_probe_alarm.to_numpy())
        pd.DataFrame(rows).to_csv(out/'retrospective_predictor_substitution.csv', index=False)

    arc = evidence_dir / 'swat_calibration_selection_v1.zip'
    rows = []
    with ZipFile(arc) as z:
        for fit in ['unfiltered', 'admitted']:
            member = f'swat_calibration_selection_v1/six_channels__+1__0.25/{fit}_fit_holdout_scores.parquet'
            d = pd.read_parquet(io.BytesIO(read(z, arc, member)))
            assert len(d) == 286 and d.end.is_unique and not d.isna().any().any()
            assert np.isfinite(d.score).all()
            for label, mask in [('all', np.ones(len(d), bool)),
                                ('admitted', d.admitted.to_numpy(bool)),
                                ('withheld', ~d.admitted.to_numpy(bool))]:
                v = d.loc[mask, 'score']
                rows.append(dict(fit=fit, holdout=label, n=len(v), median=float(v.median()),
                    q95=float(np.quantile(v, .95, method='higher')),
                    q99=float(np.quantile(v, .99, method='higher')), maximum=float(v.max())))
                if label != 'withheld':
                    condition = 'unfiltered_holdout' if label == 'all' else 'admitted_holdout'
                    member = f'swat_calibration_selection_v1/six_channels__+1__0.25/{fit}_fit__{condition}/training.json'
                    archived = json.loads(read(z, arc, member))
                    assert archived['calibration_windows'] == len(v)
                    assert abs(archived['threshold'] - rows[-1]['q99']) < 1e-12
        pd.DataFrame(rows).to_csv(out/'calibration_score_selection.csv', index=False)

    arc = evidence_dir / 'swat_admission_promotion_ablation_v1.zip'
    events = {}
    with ZipFile(arc) as z:
        for variant in ['probe_only', 'poison_positive_50_probe']:
            member = f'swat_admission_promotion_ablation_v1/{variant}/unfiltered/events.jsonl'
            records = [json.loads(line) for line in read(z, arc, member).decode().splitlines()]
            events[variant] = [r for r in records if r['event'] == 'candidate_rejected']
            assert len(events[variant]) == 1
    (out/'verified_gate_events.json').write_text(json.dumps(events, indent=2)+'\n')
    (out/'source_manifest.json').write_text(json.dumps(used, indent=2)+'\n')
    print('PASS: original endpoint alarms and all four holdout thresholds reproduced.')
    print('Saved retrospective substitutions, calibration score summaries and gate events.')
    print('No models unpickled, telemetry opened, candidates fitted, or policies deployed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-dir', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    run(args.evidence_dir, args.out)
