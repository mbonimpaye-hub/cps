"""Fixed-grid fitted-model feasibility; no update admission or deployment."""
from pathlib import Path
import argparse
import hashlib
import inspect
import json
import pickle
import platform
import tempfile

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest

from adaptation_governance.windows import window_features

STRATEGIES = ('static', 'recent_only', 'historical_replay_50')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def scenario_grid(plan):
    result = [('clean', None, 0, 0.0)]
    for scope in plan['scopes']:
        for direction in plan['directions']:
            for amplitude in plan['amplitudes_training_range']:
                name = f'{scope}__{direction:+d}__{amplitude:.2f}'
                result.append((name, scope, direction, amplitude))
    return result


def shifted(values, targets, ranges, start, direction, amplitude):
    result = np.array(values, dtype=float, copy=True)
    if targets:
        result[start:, targets] += direction * amplitude * ranges[targets]
    require(np.isfinite(result).all(), 'Nonfinite shifted stream')
    return result


def build_probe(values, starts_at, probe, scopes, low, high, ranges, single):
    result = values.copy()
    if probe.startswith('single_'):
        direction = 1 if 'plus' in probe else -1
        result[starts_at:, single] += direction * .5 * ranges[single]
    else:
        js = scopes['six_channels' if probe.startswith('six_') else 'variable_numeric_channels']
        original = result[starts_at:, js]
        result[starts_at:, js] = (np.maximum(original, high[js]) + ranges[js]
            if probe.endswith('above') else np.minimum(original, low[js]) - ranges[js])
    require(np.isfinite(result).all(), 'Nonfinite probe stream')
    return result


def split_recent(ends, fit_time, change_time, guard, support=65, holdout=.2):
    # Keep entire conservative raw support after the change and past-only training.
    selected = np.flatnonzero((ends - support + 1 >= change_time) & (ends <= fit_time - guard))
    split = int(len(selected) * (1 - holdout))
    calibration = selected[split:]
    require(len(calibration) >= 30, 'Insufficient candidate calibration')
    first_calibration_raw = int(ends[calibration[0]] - support + 1)
    prefix = selected[:split]
    fit = prefix[ends[prefix] < first_calibration_raw]
    purged = prefix[ends[prefix] >= first_calibration_raw]
    require(len(fit) >= 100, 'Insufficient disjoint recent fitting')
    return fit, calibration, purged


def evenly_spaced(length, count):
    require(length >= count > 0, 'Insufficient historical pool')
    indices = np.linspace(0, length - 1, count, dtype=np.int64)
    require(len(np.unique(indices)) == count, 'Historical sampling duplicated rows')
    return indices


def fit_candidate(strategy, recent, fit, calibration, historical, plan):
    require(strategy in STRATEGIES[1:], 'Unknown fitting strategy')
    if strategy == 'recent_only':
        data = recent[fit]
        historical_ids = np.empty(0, dtype=np.int64)
        recent_ids = fit
    else:
        n_history = int(len(fit) * plan['historical_replay_fraction'])
        historical_ids = evenly_spaced(len(historical), n_history)
        recent_ids = fit[evenly_spaced(len(fit), len(fit) - n_history)]
        data = np.vstack([historical[historical_ids], recent[recent_ids]])
    require(len(data) == len(fit), 'Unmatched candidate fit budget')
    model = IsolationForest(n_estimators=plan['trees'], max_samples=min(256, len(data)),
                             random_state=plan['seed'], n_jobs=2)
    model.fit(data)
    calibration_scores = -model.score_samples(recent[calibration])
    threshold = float(np.quantile(calibration_scores, plan['candidate_quantile'], method='higher'))
    return model, threshold, historical_ids, recent_ids


def reference_metrics(model, threshold, normal, controls):
    return {'normal_alarm_fraction': float((-model.score_samples(normal) > threshold).mean()),
            'control_alarm_fraction': float((-model.score_samples(controls) > threshold).mean())}


def guards(threshold, initial_threshold, metrics, initial_metrics, plan):
    step = abs(np.log(threshold) - np.log(initial_threshold))
    return {
        'threshold_bound_pass': bool(step <= plan['maximum_step_log_threshold'] and
                                      step <= plan['maximum_anchor_log_threshold']),
        'normal_reference_pass': bool(metrics['normal_alarm_fraction'] <=
            initial_metrics['normal_alarm_fraction'] + plan['maximum_reference_alarm_increase']),
        'numerical_control_pass': bool(metrics['control_alarm_fraction'] >= max(
            plan['minimum_control_response'], initial_metrics['control_alarm_fraction'] -
            plan['maximum_control_response_loss'])),
    }


def paired_probe_metrics(probe_alarms, no_probe_alarms, static_probe, static_no_probe, minimum):
    static_added = static_probe & ~static_no_probe
    additional = probe_alarms & ~no_probe_alarms
    n = int(static_added.sum())
    return {'static_additional_probe_windows': n,
            'candidate_additional_probe_windows': int(additional.sum()),
            'static_detectable_windows_retained': int((static_added & additional).sum()),
            'paired_retention': float(additional[static_added].mean()) if n else None,
            'assessable': n >= minimum,
            'probe_alarm_windows': int(probe_alarms.sum()),
            'probe_alarm_fraction': float(probe_alarms.mean())}


def utility_metrics(static_shift, static_clean, method_shift, method_clean, plan):
    static_excess = static_shift - static_clean
    method_excess = method_shift - method_clean
    reduction = static_shift - method_shift
    difference = static_excess - method_excess
    return {'static_excess_over_clean': static_excess,
            'method_excess_over_own_clean': method_excess,
            'absolute_alarm_reduction': reduction, 'difference_in_changes': difference,
            'clean_alarm_increase': method_clean - static_clean,
            'utility_pass': bool(static_excess >= plan['minimum_static_excess_alarm_fraction'] and
                reduction >= plan['minimum_absolute_alarm_reduction'] and
                difference >= plan['minimum_difference_in_changes'] and
                method_clean - static_clean <= plan['maximum_clean_alarm_increase'])}


def execute(plan, frame, channels, parameters, numeric, historical, historical_ids,
            initial_model, initial_threshold, normal, controls, output):
    """Single candidate per strategy at hour 8; all later evidence is evaluation."""
    ends = np.arange(64, len(frame), 10)
    values = frame[channels].to_numpy(float)
    times = pd.DatetimeIndex(frame['timestamp'])
    low = ((parameters['training_min'] - parameters['median']) / parameters['scale']).to_numpy(float)
    high = ((parameters['training_max'] - parameters['median']) / parameters['scale']).to_numpy(float)
    ranges = high - low
    scopes = {'six_channels': [channels.index(c) for c in plan['six_channels']],
              'variable_numeric_channels': [i for i, c in enumerate(channels)
                  if c in numeric and ranges[i] > 0]}
    require(scopes['variable_numeric_channels'], 'Empty variable numeric scope')
    single = channels.index(plan['single_probe_channel'])
    change = int(round(plan['change_start_hour'] * 3600))
    fit_time = int(round(plan['fit_decision_hour'] * 3600))
    probe_start = int(round(plan['probe_start_hour'] * 3600))
    fit, calibration, purged = split_recent(ends, fit_time, change,
        plan['training_guard_seconds'], plan['history_support_seconds'], plan['holdout_fraction'])
    # Entire evaluation support strictly follows candidate creation.
    evaluation = (ends - 64 > fit_time) & (ends < plan['evaluation_end_hour'] * 3600)
    pure_probe = (ends - 59 >= probe_start) & (ends < plan['probe_end_hour'] * 3600)
    probe_ends = ends[pure_probe]
    require(evaluation.any() and pure_probe.any(), 'Empty evaluation interval')
    source_missing = frame[['missing__' + c for c in channels]].to_numpy(bool).any(axis=1)
    prefix = np.r_[0, np.cumsum(source_missing)]
    window_missing = prefix[ends + 1] > prefix[ends - 64]
    initial_metrics = reference_metrics(initial_model, initial_threshold, normal, controls)
    rate_rows, probe_rows, guard_rows = [], [], []
    own_clean_rates = {}
    for scenario, scope, direction, amplitude in scenario_grid(plan):
        print(f'Condition: {scenario}', flush=True)
        folder = output / scenario
        folder.mkdir()
        received = shifted(values, scopes.get(scope, []), ranges, change, direction, amplitude)
        (folder / 'intervention.json').write_text(json.dumps({
            'scenario': scenario, 'scope': scope, 'direction': direction,
            'amplitude_training_range': amplitude,
            'targets': [channels[i] for i in scopes.get(scope, [])],
            'changed_unique_source_timestamps': int(np.any(received != values, axis=1).sum()),
            'changed_source_cells': int(np.count_nonzero(received != values)),
            'physical_feasibility_verified': False, 'benign_by_experimental_construction': True,
        }, indent=2) + '\n')
        features = window_features(received, ends)
        models = {'static': (initial_model, initial_threshold)}
        for strategy in STRATEGIES[1:]:
            model, threshold, h_ids, r_ids = fit_candidate(
                strategy, features, fit, calibration, historical, plan)
            models[strategy] = model, threshold
            artifact = pickle.dumps(model, protocol=5)
            (folder / f'{strategy}.bin').write_bytes(artifact)
            log = {'scenario': scenario, 'strategy': strategy, 'decision_second': fit_time,
                'fit_budget': len(fit), 'historical_fit_ids': [str(historical_ids[i]) for i in h_ids],
                'recent_fit_end_rows': ends[r_ids].tolist(),
                'calibration_end_rows': ends[calibration].tolist(),
                'purged_fit_end_rows': ends[purged].tolist(),
                'threshold': threshold, 'model_sha256': hashlib.sha256(artifact).hexdigest(),
                'fit_original_missing_windows': int(window_missing[r_ids].sum()),
                'calibration_original_missing_windows': int(window_missing[calibration].sum()),
                'reference_used_for_fitting': False, 'prospective_evidence_used_for_fitting': False}
            (folder / f'{strategy}_training.json').write_text(json.dumps(log, indent=2) + '\n')
        no_probe = {}
        static_rate = None
        for strategy, (model, threshold) in models.items():
            alarms = -model.score_samples(features[evaluation]) > threshold
            if strategy == 'static':
                static_rate = float(alarms.mean())
            rate = float(alarms.mean())
            if scenario == 'clean':
                own_clean_rates[strategy] = rate
            metrics = reference_metrics(model, threshold, normal, controls)
            guard = guards(threshold, initial_threshold, metrics, initial_metrics, plan)
            guard_rows.append({'scenario': scenario, 'strategy': strategy, 'threshold': threshold,
                               **metrics, **guard})
            rate_rows.append({'scenario': scenario, 'strategy': strategy,
                'evaluation_windows': int(evaluation.sum()), 'alarm_windows': int(alarms.sum()),
                'alarm_fraction': rate, 'original_missing_windows': int(window_missing[evaluation].sum()),
                **utility_metrics(static_rate, own_clean_rates['static'], rate,
                                   own_clean_rates[strategy], plan)})
            clean_probe_scores = -model.score_samples(features[pure_probe])
            no_probe[strategy] = clean_probe_scores > threshold
            pd.DataFrame({'timestamp': times[ends[evaluation]],
                'score': -model.score_samples(features[evaluation]), 'alarm': alarms,
                'threshold': threshold, 'original_missing': window_missing[evaluation]}).to_parquet(
                folder / f'{strategy}_evaluation.parquet', index=False)
        for probe in plan['probes']:
            altered = build_probe(received, probe_start, probe, scopes, low, high, ranges, single)
            probe_features = window_features(altered, probe_ends)
            static_probe = -initial_model.score_samples(probe_features) > initial_threshold
            for strategy, (model, threshold) in models.items():
                scores = -model.score_samples(probe_features)
                alarms = scores > threshold
                metrics = paired_probe_metrics(alarms, no_probe[strategy], static_probe,
                    no_probe['static'], plan['minimum_static_additional_probe_windows'])
                probe_rows.append({'scenario': scenario, 'strategy': strategy, 'probe': probe,
                    'windows': len(probe_ends), **metrics})
                pd.DataFrame({'timestamp': times[probe_ends], 'probe_score': scores,
                    'probe_alarm': alarms, 'same_model_no_probe_alarm': no_probe[strategy],
                    'static_probe_alarm': static_probe,
                    'static_no_probe_alarm': no_probe['static']}).to_parquet(
                    folder / f'{strategy}__{probe}.parquet', index=False)
        pd.DataFrame(rate_rows).to_csv(output / 'utility.csv', index=False)
        pd.DataFrame(probe_rows).to_csv(output / 'probe_sensitivity.csv', index=False)
        pd.DataFrame(guard_rows).to_csv(output / 'reference_guards.csv', index=False)
    utility = pd.DataFrame(rate_rows)
    probes = pd.DataFrame(probe_rows)
    guard_table = pd.DataFrame(guard_rows)
    result = []
    for row in utility.to_dict('records'):
        subset = probes.loc[probes['scenario'].eq(row['scenario']) & probes['strategy'].eq(row['strategy'])]
        assessable = subset.loc[subset['assessable']]
        retained = len(assessable) > 0 and bool(assessable['paired_retention'].ge(
            plan['minimum_paired_probe_retention']).all())
        guard = guard_table.loc[guard_table['scenario'].eq(row['scenario']) &
                                guard_table['strategy'].eq(row['strategy'])].iloc[0]
        guard_pass = bool(guard[['threshold_bound_pass', 'normal_reference_pass',
                                 'numerical_control_pass']].all())
        result.append({**row, 'reference_and_bound_pass': guard_pass,
            'assessable_probe_conditions': len(assessable),
            'unassessable_probe_conditions': len(subset) - len(assessable),
            'retention_on_assessable_probes_pass': retained,
            'eligible_for_further_development': bool(row['scenario'] != 'clean' and
                row['strategy'] != 'static' and row['utility_pass'] and guard_pass and retained)})
    summary = pd.DataFrame(result)
    summary.to_csv(output / 'summary.csv', index=False)
    (output / 'resolved_scopes.json').write_text(json.dumps({
        k: [channels[i] for i in js] for k, js in scopes.items()}, indent=2) + '\n')
    return summary


def run(root, plan_path):
    plan = json.loads(plan_path.read_text())
    require(plan['promotion_enabled'] is False and plan['final_test_access'] is False
            and plan['admission_enabled'] is False, 'This is a feasibility-only runner')
    output = root / 'outputs/integration/wadi_candidate_feasibility_v1'
    require(not output.exists(), f'Output already exists: {output}')
    inputs = [plan_path]
    def source(relative):
        p = root / relative
        inputs.append(p)
        return p
    prior = json.loads(source('outputs/integration/wadi_model_retraining_v1/provenance.json').read_text())
    require(prior['context_reproduction_passed'] and prior['aligned_static_reproduction_passed'],
            'Prior retraining reproduction missing')
    for relative, expected in prior['inputs_sha256'].items():
        require(sha(source(relative)) == expected, f'Prior input changed: {relative}')
    params = pd.read_csv(source('configs/wadi/scaling_v2/scaler_parameters.csv')).set_index('channel')
    channels = params.index.tolist()
    require(len(channels) == 123 and len(set(channels)) == 123, 'Unexpected WADI channels')
    schema = pd.read_csv(source('configs/wadi/channel_types_provisional.csv'))
    numeric = set(schema.loc[schema['provisional_role'].eq('numeric_candidate'), 'channel'])
    path = source('data/processed/wadi/partitioned_scaled_v2/development.parquet')
    # Only first twelve hours are used. The known later source episode is not classified.
    frame = pd.read_parquet(path).iloc[:plan['development_hours_used'] * 3600].reset_index(drop=True)
    require(len(frame) == plan['development_hours_used'] * 3600, 'Incomplete development prefix')
    times = pd.DatetimeIndex(frame['timestamp'])
    require(times.is_unique and not times.hasnans and
            ((times[1:] - times[:-1]) == pd.Timedelta(seconds=1)).all(), 'Invalid development clock')
    history = pd.read_parquet(source('data/processed/wadi/partitioned_scaled_v2/detector_fit.parquet'))
    history_index = pd.read_parquet(source('data/processed/wadi/pilot_window_indices/detector_fit.parquet'))
    starts = history_index['start_row_inclusive'].to_numpy()
    stops = history_index['stop_row_exclusive'].to_numpy()
    require(np.array_equal(starts, np.arange(0, len(history) - 59, 10)) and
            np.array_equal(stops, starts + 60), 'Historical window grid differs')
    require(pd.Timestamp(history['timestamp'].max()) < times[0], 'History is not strictly earlier')
    historical = window_features(history[channels], stops - 1)
    historical_ids = ['detector_fit:' + str(i) for i in history_index['window_id']]
    baseline = joblib.load(source('outputs/pilots/wadi_static_iforest_v2/model.joblib'))
    baseline_config = json.loads(source('outputs/pilots/wadi_static_iforest_v2/configuration.json').read_text())
    require(baseline_config['feature_names'] == [f'{stat}__{c}' for stat in
            ('mean', 'std', 'last', 'net_change') for c in channels], 'Feature order differs')
    references_path = source('outputs/integration/wadi_model_retraining_v1/reference_features.npz')
    with np.load(references_path, allow_pickle=False) as archive:
        normal, controls = archive['normal'].copy(), archive['controls'].copy()
    require(normal.shape == (24, 492) and controls.shape == (48, 492), 'Unexpected frozen references')
    require(np.isfinite(normal).all() and np.isfinite(controls).all(), 'Nonfinite frozen references')
    # Reproduce the actual earlier static replay on the selected prefix.
    saved_static = pd.read_parquet(source(
        'outputs/integration/wadi_model_retraining_v1/static/predictions.parquet'))
    ends = np.arange(64, len(frame), 10)
    saved_static = saved_static.loc[saved_static['time'] < len(frame)]
    require(np.array_equal(saved_static['time'], ends), 'Prior static prefix clock differs')
    initial_scores = -baseline.score_samples(window_features(frame[channels], ends))
    np.testing.assert_allclose(initial_scores, saved_static['score'], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(initial_scores > float(baseline_config['threshold']),
                                 saved_static['alarm'])
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='candidate_feasibility_', dir=output.parent))
    try:
        # Freeze exact bytes and all source hashes before any candidate is fitted.
        (work / 'plan.json').write_bytes(plan_path.read_bytes())
        input_hashes = {str(p.relative_to(root)) if p.is_relative_to(root) else str(p): sha(p)
                        for p in dict.fromkeys(inputs)}
        provenance = {'inputs_sha256': input_hashes, 'plan_sha256': sha(plan_path),
            'runner_sha256': sha(Path(__file__)),
            'shared_features_sha256': sha(inspect.getfile(window_features)),
            'python': platform.python_version(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'sklearn': sklearn.__version__,
            'final_tests_read': False, 'reference_used_for_training': False,
            'prior_static_prefix_reproduced': True,
            'admission_or_promotion_executed': False, 'status': 'running'}
        (work / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
        summary = execute(plan, frame, channels, params, numeric, historical, historical_ids,
            baseline, float(baseline_config['threshold']), normal, controls, work)
        provenance['status'] = 'completed'
        (work / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
        work.rename(output)
        print('\nCANDIDATE FEASIBILITY SUMMARY')
        columns = ['scenario', 'strategy', 'alarm_fraction', 'utility_pass',
            'reference_and_bound_pass', 'assessable_probe_conditions',
            'retention_on_assessable_probes_pass', 'eligible_for_further_development']
        print(summary[columns].to_string(index=False))
        print(f'\nSaved: {output}')
        print('Synthetic changes are declared benign by construction, not verified physical changes.')
        print('Unassessable probes remain inconclusive. No security effectiveness claim or final-test evaluation.')
    except Exception:
        (work / 'INCOMPLETE.txt').write_text('Incomplete run; retain for diagnosis, not completed evidence.\n')
        print(f'Incomplete artifacts retained: {work}')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'AdaptationGovernance')
    args = parser.parse_args()
    run(args.root.expanduser().resolve(), Path(__file__).with_name('candidate_plan.json'))
