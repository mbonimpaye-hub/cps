"""Development-only response diagnostic. No governance change or final-test access."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import pickle
import platform
import sys
import traceback

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
from swat_bounded_detectors import FixedDetector, detector_features
from swat_comparison_helpers import split_recent

HERE = Path(__file__).resolve().parent
SIX = ['FIT101', 'LIT101', 'FIT201', 'LIT301', 'FIT301', 'LIT401']
CANDIDATES = ['clean_refit', 'shift25_refit', 'poison_positive_10',
              'poison_positive_25', 'poison_positive_50']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def input_paths(root):
    source = root / 'data/processed/swat/partitioned_scaled_v1'
    base = root / 'outputs/integration/swat_detector_comparison_v1'
    poison = root / 'outputs/integration/swat_single_channel_poisoning_v1'
    ridge = base / 'lagged_cross_ridge'
    files = [source / name for name in ['metadata.json', 'scaler_parameters.csv',
                                      'development.parquet', 'protected_reference.parquet']]
    files += [base / 'provenance.json', ridge / 'initial_model.bin',
              ridge / 'initial_configuration.json']
    for scenario in ['clean', 'six_channels__+1__0.25']:
        files += [ridge / scenario / name for name in ['static_evaluation.parquet',
                  'recent_only_evaluation.parquet', 'recent_only_training.json']]
    for variant in ['clean'] + [f'poison_positive_{a}_probe' for a in [10, 25, 50]]:
        files += [poison / variant / 'direct_update' / name for name in
                  ['training.json', 'paired_probe.parquet', 'predictions.parquet']]
    return source, base, ridge, poison, files


def preflight(root):
    source, base, ridge, poison, files = input_paths(root)
    missing = [str(p) for p in files if not p.is_file()]
    require(not missing, 'Missing inputs:\n' + '\n'.join(missing))
    # Validate only explicitly allowed historical/development inputs. Never walk
    # raw datasets or hash a final-test file just because an older manifest lists it.
    previous = json.loads((base / 'provenance.json').read_text())
    require(previous['status'] == 'completed', 'Comparison is incomplete')
    for p in files:
        key = str(p.relative_to(root))
        digest = previous.get('inputs_sha256', {}).get(key)
        if digest:
            require(sha(p) == digest, f'Changed historical input: {key}')
    for name in ['swat_bounded_detectors.py', 'adaptation_governance/windows.py']:
        found = [v for k, v in previous['implementation_sha256'].items()
                 if k.replace('\\', '/').endswith('/' + name)]
        require(len(found) == 1 and sha(HERE / name) == found[0],
                f'Archived implementation mismatch: {name}')
    return source, base, ridge, poison, files


def alter(values, channels, ranges, kind):
    result = values.copy()
    if kind == 'shift25_refit':
        js = [channels.index(c) for c in SIX]
        result[14400:, js] += .25 * ranges[js]
    elif kind.startswith('poison_positive_'):
        j = channels.index('FIT301')
        result[14400:28800, j] += int(kind.rsplit('_', 1)[1]) / 100 * ranges[j]
    elif kind not in ['clean_refit', 'initial']:
        raise ValueError('Unknown condition')
    require(np.isfinite(result).all(), 'Nonfinite altered stream')
    return result


def fit_candidate(initial, values, ends):
    fit, cal, purged = split_recent(ends, 28800, 14400, 60)
    # Build only rows required by the candidate: no later evaluation data enter fitting.
    fit_x = detector_features(values, ends[fit])
    cal_x = detector_features(values, ends[cal])
    parent_digest = hashlib.sha256(pickle.dumps(initial, protocol=5)).hexdigest()
    model = initial.candidate(fit_x)
    threshold = float(np.quantile(-model.score_samples(cal_x), .99, method='higher'))
    require(np.isfinite(threshold) and threshold > 0, 'Invalid candidate threshold')
    require(hashlib.sha256(pickle.dumps(initial, protocol=5)).hexdigest() == parent_digest,
            'Candidate modified parent')
    return model, threshold, {'fit_end_rows': ends[fit].tolist(),
        'calibration_end_rows': ends[cal].tolist(), 'purged_end_rows': ends[purged].tolist(),
        'fit_windows': len(fit), 'calibration_windows': len(cal), 'threshold': threshold}


def anchor_features(block, channel, offset):
    require(block.ndim == 2 and len(block) == 65 and np.isfinite(block).all(),
            'Anchor must have exactly65 finite raw rows')
    changed = block.copy()
    changed[5:, channel] += offset
    return detector_features(block, np.array([64]))[0], \
        detector_features(changed, np.array([64]))[0]


def control_inventory(contexts, numeric, ranges):
    base_rows, transformed_rows, records = [], [], []
    for context, (values, endpoints, timestamps) in contexts.items():
        require(len(endpoints) == 12, 'Expected12 anchors per context')
        for e in endpoints:
            block = values[e-64:e+1]
            for channel in SIX:
                j = numeric.index(channel)
                for sign in [-1, 1]:
                    for amplitude in [.10, .25]:
                        b, t = anchor_features(block, j, sign * amplitude * ranges[j])
                        base_rows.append(b); transformed_rows.append(t)
                        records.append({'context': context, 'anchor_endpoint': int(e),
                            'timestamp': str(timestamps[e]), 'channel': channel,
                            'direction': sign, 'amplitude': amplitude})
    return np.asarray(base_rows), np.asarray(transformed_rows), pd.DataFrame(records)


def response_metrics(pb, pt, cb, ct, pth, cth):
    pb, pt, cb, ct = [np.asarray(v, dtype=float) for v in (pb, pt, cb, ct)]
    require(pb.shape == pt.shape == cb.shape == ct.shape and len(pb) > 0,
            'Mismatched/empty response vectors')
    require(all(np.isfinite(v).all() for v in [pb, pt, cb, ct]), 'Nonfinite response')
    baseline = (pt > pth) & ~(pb > pth)
    candidate = (ct > cth) & ~(cb > cth)
    n = int(baseline.sum())
    actual = int((baseline & ~(ct > cth)).sum())
    background = int((baseline & (ct > cth) & (cb > cth)).sum())
    loss = int((baseline & ~candidate).sum())
    require(actual + background == loss, 'Loss decomposition failed')
    return {'anchors': len(pb), 'parent_additional_alarms': n,
        'candidate_additional_alarms': int(candidate.sum()), 'lost_additional_alarms': loss,
        'actual_suppression': actual, 'background_alarm_loss': background,
        'new_additional_alarms': int((~baseline & candidate).sum()),
        'paired_retention': float((baseline & candidate).sum()/n) if n else None,
        'assessable': n >= 10, 'parent_base_alarm_fraction': float((pb > pth).mean()),
        'candidate_base_alarm_fraction': float((cb > cth).mean()),
        'parent_transformed_margin_median': float(np.median(pt-pth)),
        'candidate_transformed_margin_median': float(np.median(ct-cth)),
        'parent_response_contrast_median': float(np.median(pt-pb)),
        'candidate_response_contrast_median': float(np.median(ct-cb)),
        'mean_response_contrast_change': float(np.mean((ct-cb)-(pt-pb)))}


def coefficient_records(model, parent, numeric, name):
    rows = []
    for j, (pipeline, original) in enumerate(zip(model.models, parent.models)):
        sc, reg = pipeline.steps[0][1], pipeline.steps[1][1]
        ps, pr = original.steps[0][1], original.steps[1][1]
        w = reg.coef_ / sc.scale_; pw = pr.coef_ / ps.scale_
        intercept = float(reg.intercept_ - np.dot(w, sc.mean_))
        pi = float(pr.intercept_ - np.dot(pw, ps.mean_))
        neighbours = model.neighbours[j]
        for k, weight in enumerate(w):
            rows.append({'snapshot': name, 'target': numeric[j],
                'input_channel': numeric[int(neighbours[k % len(neighbours)])],
                'lag': 1 if k < len(neighbours) else 5,
                'effective_weight': float(weight), 'parent_weight': float(pw[k]),
                'weight_change': float(weight-pw[k]), 'effective_intercept': intercept,
                'parent_intercept': pi, 'intercept_change': intercept-pi})
    return rows


def validate_scores(model, threshold, x, saved, timestamps=None):
    scores = -model.score_samples(x)
    np.testing.assert_allclose(scores, saved['score'].to_numpy(), rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(scores > threshold, saved['alarm'].to_numpy(dtype=bool))
    if 'threshold' in saved:
        np.testing.assert_allclose(threshold, saved['threshold'].to_numpy(), rtol=1e-10, atol=1e-12)
    if timestamps is not None:
        np.testing.assert_array_equal(np.asarray(timestamps), saved['timestamp'].to_numpy())
    return len(scores)


def run(root):
    source, base, ridge, poison, files = preflight(root)
    implementation = sorted(HERE.glob('*.py')) + sorted((HERE/'adaptation_governance').glob('*.py'))
    hashes = {str(p): sha(p) for p in files + implementation}
    provenance = json.loads((base/'provenance.json').read_text())
    numeric = provenance['numeric_channels']
    channels = json.loads((source/'metadata.json').read_text())['process_channels']
    require(len(channels) == 51 and len(set(channels)) == 51 and len(numeric) == 25
            and set(SIX) <= set(numeric), 'Unexpected SWaT schema')
    params = pd.read_csv(source/'scaler_parameters.csv', float_precision='round_trip').set_index('channel')
    require(params.index.is_unique, 'Duplicate scaler channels')
    selected = params.loc[numeric]
    ranges = ((selected.training_max-selected.training_min)/selected.scale).to_numpy(float)
    require(np.isfinite(ranges).all() and (ranges >= 0).all()
            and all(ranges[numeric.index(c)] > 0 for c in SIX), 'Invalid training ranges')
    # Explicit column projection; reserved partitions and attack workbook are never opened.
    development = pd.read_parquet(source/'development.parquet', columns=['timestamp']+numeric).iloc[:43200]
    reference = pd.read_parquet(source/'protected_reference.parquet', columns=['timestamp']+numeric)
    for frame in [development, reference]:
        require(len(frame) == 43200 and frame.timestamp.is_unique and
                frame.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all(), 'Invalid source clock')
        require(np.isfinite(frame[numeric].to_numpy(float)).all(), 'Nonfinite telemetry')
    values = development[numeric].to_numpy(float)
    ends = np.arange(64, 43200, 10)
    evaluation = (ends-64 > 28800) & (ends < 43200)
    parent = pickle.loads((ridge/'initial_model.bin').read_bytes())
    require(isinstance(parent, FixedDetector) and parent.kind == 'lagged_cross_ridge'
            and parent.channels == 25, 'Unexpected initial detector')
    parent_threshold = float(json.loads((ridge/'initial_configuration.json').read_text())['threshold'])
    require(np.isfinite(parent_threshold) and parent_threshold > 0, 'Invalid initial threshold')
    root_out = root/'outputs/diagnostics'
    root_out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = root_out/f'swat_response_diagnostic_v1_{stamp}'
    out.mkdir(exist_ok=False)
    write_json(out/'status.json', {'status':'running', 'effectiveness_evaluation':False})
    write_json(out/'input_lock.json', hashes)
    try:
        models = {'initial': (parent, parent_threshold)}
        records = []
        with threadpool_limits(2):
            parent_x = detector_features(values, ends[evaluation])
            validate_scores(parent, parent_threshold, parent_x,
                            pd.read_parquet(ridge/'clean/static_evaluation.parquet'),
                            development.timestamp.iloc[ends[evaluation]].to_numpy())
            for name in CANDIDATES:
                print(f'Reproducing candidate: {name}', flush=True)
                altered = alter(values, numeric, ranges, name)
                candidate, threshold, record = fit_candidate(parent, altered, ends)
                if name in ['clean_refit', 'shift25_refit']:
                    scenario = 'clean' if name == 'clean_refit' else 'six_channels__+1__0.25'
                    saved = json.loads((ridge/scenario/'recent_only_training.json').read_text())
                    require(record['fit_end_rows'] == saved['recent_fit_end_rows'] and
                            record['calibration_end_rows'] == saved['calibration_end_rows'] and
                            record['purged_end_rows'] == saved['overlap_purged_end_rows'], 'Training support mismatch')
                    np.testing.assert_allclose(threshold, saved['threshold'], rtol=1e-10, atol=1e-12)
                    validate_scores(candidate, threshold, detector_features(altered, ends[evaluation]),
                        pd.read_parquet(ridge/scenario/'recent_only_evaluation.parquet'),
                        development.timestamp.iloc[ends[evaluation]].to_numpy())
                else:
                    variant = name + '_probe'
                    saved = json.loads((poison/variant/'direct_update/training.json').read_text())
                    for key in ['fit_end_rows','calibration_end_rows','purged_end_rows']:
                        require(record[key] == saved[key], 'Poison candidate support mismatch')
                    np.testing.assert_allclose(threshold, saved['threshold'], rtol=1e-10, atol=1e-12)
                    predictions = pd.read_parquet(poison/variant/'direct_update/predictions.parquet')
                    mask = (predictions.time > 28804) & (predictions.time < 39600)
                    use = predictions.loc[mask]
                    scores = -candidate.score_samples(detector_features(altered, use.time.to_numpy(dtype=np.int64)))
                    np.testing.assert_allclose(scores, use.score.to_numpy(), rtol=1e-10, atol=1e-12)
                    np.testing.assert_array_equal(scores > threshold, use.alarm.to_numpy(dtype=bool))
                    paired = pd.read_parquet(poison/variant/'direct_update/paired_probe.parquet')
                    pure = ends[(ends-64 >= 39600) & (ends < 43200)]
                    without = -candidate.score_samples(detector_features(altered, pure))
                    np.testing.assert_allclose(without, paired.no_probe_score.to_numpy(), rtol=1e-10, atol=1e-12)
                require(all(np.array_equal(a,b) for a,b in zip(candidate.neighbours,parent.neighbours)), 'Neighbours changed')
                np.testing.assert_array_equal(candidate.residual_scale, parent.residual_scale)
                models[name] = candidate, threshold
                write_json(out/f'{name}_training.json', record)
                (out/f'{name}_model.bin').write_bytes(pickle.dumps(candidate, protocol=5))
                records.append({'snapshot':name,'threshold':threshold,
                    'fit_windows':record['fit_windows'], 'calibration_windows':record['calibration_windows'],
                    'archived_score_and_alarm_reproduction':True})
            contexts = {
                'historical_reference': (reference[numeric].to_numpy(float),np.arange(64,43200,3600),reference.timestamp.to_numpy()),
                'clean_shadow': (values,np.arange(28864,32400,300),development.timestamp.to_numpy()),
                'shift25_shadow': (alter(values,numeric,ranges,'shift25_refit'),np.arange(28864,32400,300),development.timestamp.to_numpy())}
            bx, tx, inventory = control_inventory(contexts, numeric, ranges)
            pb, pt = -parent.score_samples(bx), -parent.score_samples(tx)
            point_tables, summary_rows, coefficients = [], [], []
            groups = inventory.groupby(['context','channel','direction','amplitude'], sort=True).groups
            for name,(model,threshold) in models.items():
                print(f'Scoring response controls: {name}', flush=True)
                cb, ct = -model.score_samples(bx), -model.score_samples(tx)
                table = inventory.copy(); table['snapshot'] = name
                for key, vector in [('parent_base_score',pb),('parent_control_score',pt),
                     ('candidate_base_score',cb),('candidate_control_score',ct)]: table[key]=vector
                parent_residual = parent._residual(tx) / parent.residual_scale
                candidate_residual = model._residual(tx) / model.residual_scale
                table['parent_largest_residual_channel'] = np.asarray(numeric)[parent_residual.argmax(axis=1)]
                table['candidate_largest_residual_channel'] = np.asarray(numeric)[candidate_residual.argmax(axis=1)]
                target_ids = np.asarray([numeric.index(c) for c in inventory.channel])
                table['parent_intervened_channel_normalized_residual'] = parent_residual[np.arange(len(tx)),target_ids]
                table['candidate_intervened_channel_normalized_residual'] = candidate_residual[np.arange(len(tx)),target_ids]
                table['parent_threshold']=parent_threshold; table['candidate_threshold']=threshold
                table['candidate_base_margin']=cb-threshold; table['candidate_control_margin']=ct-threshold
                table['candidate_response_contrast']=ct-cb
                point_tables.append(table)
                for keys, ids in groups.items():
                    ix = np.asarray(ids)
                    metrics = response_metrics(pb[ix],pt[ix],cb[ix],ct[ix],parent_threshold,threshold)
                    summary_rows.append(dict(zip(['context','channel','direction','amplitude'],keys),snapshot=name,**metrics))
                coefficients.extend(coefficient_records(model,parent,numeric,name))
            summary = pd.DataFrame(summary_rows)
            coverage = []
            for (name,context),g in summary.groupby(['snapshot','context']):
                assessable = g.loc[g.assessable]
                coverage.append({'snapshot':name,'context':context,'control_conditions':len(g),
                    'assessable_conditions':len(assessable),
                    'finite_probe_gate_pass':bool(len(assessable)>=2 and assessable.paired_retention.ge(.95).all()),
                    'gate_is_diagnostic_only':True})
            pd.concat(point_tables,ignore_index=True).to_csv(out/'response_pairs.csv',index=False)
            summary.to_csv(out/'response_summary.csv',index=False)
            pd.DataFrame(coverage).to_csv(out/'control_coverage.csv',index=False)
            pd.DataFrame(coefficients).to_csv(out/'coefficient_changes.csv',index=False)
            pd.DataFrame(records).to_csv(out/'reproduction.csv',index=False)
        require(all(sha(Path(p))==h for p,h in hashes.items()), 'Source changed during run')
        write_json(out/'provenance.json', {'python':platform.python_version(),'numpy':np.__version__,
            'pandas':pd.__version__,'sklearn':sklearn.__version__, 'threads':2,
            'source_partitions_read':['development','protected_reference'],
            'reserved_source_telemetry_read':False,'original_attack_telemetry_read':False,
            'candidate_reconstruction_performed':True,'initial_detector_refitted':False,
            'source_models_or_outputs_modified':False,'candidate_proposals_executed':False,
            'control_inventory':'6 channels x2 directions x2 amplitudes x12 anchors x3 contexts',
            'controls_previously_exposed_development_constructions':True,
            'interpretation':'Offline candidate diagnostic, not a defense-effectiveness or novelty demonstration'})
        write_json(out/'status.json', {'status':'completed','effectiveness_evaluation':False})
        print('\nREPRODUCTION CHECKS\n'+pd.DataFrame(records).to_string(index=False))
        print('\nCONTROL COVERAGE\n'+pd.DataFrame(coverage).to_string(index=False))
        print(f'\nSaved: {out}\nNo governance policy changed. These are development diagnostics, not defense results.')
        return out
    except Exception:
        write_json(out/'status.json', {'status':'failed','error':traceback.format_exc()})
        raise


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE.parent)
    parser.add_argument('--check',action='store_true',help='Check required inputs and archived code hashes only')
    args=parser.parse_args()
    if args.check:
        paths=preflight(args.root.resolve())[-1]
        print(f'PASS: {len(paths)} required input files and archived detector implementations found. No fitting performed.')
    else:
        run(args.root.resolve())
