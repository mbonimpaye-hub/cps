"""One fixed configuration per alternative; all conditions reported, no deployment."""
from pathlib import Path
import argparse
import inspect
import json
import pickle
import platform
import tempfile

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from swat_bounded_detectors import FixedDetector, detector_features
from swat_comparison_helpers import (require, sha, scenario_grid, shifted, build_probe,
    split_recent, evenly_spaced, utility_metrics, guards, reference_metrics, paired_probe_metrics)

STRATEGIES = ('static', 'recent_only', 'historical_replay_50')


def feature_reference(frame, channels, numeric, params):
    values = frame[channels].to_numpy(float)
    low = ((params['training_min'] - params['median']) / params['scale']).to_numpy(float)
    high = ((params['training_max'] - params['median']) / params['scale']).to_numpy(float)
    ranges = high - low
    js = [i for i, c in enumerate(channels) if c in numeric and ranges[i] > 0]
    numeric_js = [channels.index(c) for c in numeric]
    normal, controls = [], []
    for end in np.arange(64, len(values), 3600):
        block = values[end-64:end+1].copy()
        normal.append(detector_features(block[:, numeric_js], np.array([64]))[0])
        for direction in ('above', 'below'):
            altered = block.copy()
            original = altered[5:, js]
            altered[5:, js] = (np.maximum(original, high[js]) + ranges[js]
                if direction == 'above' else np.minimum(original, low[js]) - ranges[js])
            controls.append(detector_features(altered[:, numeric_js], np.array([64]))[0])
    return np.asarray(normal), np.asarray(controls)


def fit_data(strategy, recent, fit, historical):
    if strategy == 'recent_only':
        return recent[fit], np.array([], dtype=np.int64), fit
    n = len(fit) // 2
    h = evenly_spaced(len(historical), n)
    r = fit[evenly_spaced(len(fit), len(fit)-n)]
    return np.vstack([historical[h], recent[r]]), h, r


def screen_detectors(summary, probes, static_summary, comparison_plan, grid_plan):
    decisions = []
    for detector, group in summary.groupby('detector', sort=False):
        initial = static_summary.loc[static_summary['detector'].eq(detector)].iloc[0]
        limited = probes.loc[probes['detector'].eq(detector) & probes['scenario'].eq('clean') &
            probes['strategy'].eq('static') & probes['probe'].isin(comparison_plan['limited_probes'])]
        passing = limited['additional_probe_fraction'].ge(
            comparison_plan['minimum_limited_probe_additional_fraction'])
        baseline_pass = bool(initial['full_development_alarm_fraction'] <=
            comparison_plan['maximum_full_development_alarm_fraction'] and
            int(passing.sum()) >= comparison_plan['minimum_limited_probe_cases_passing'])
        viable = group.loc[group['eligible_for_further_development']]
        decisions.append({'detector': detector,
            'full_development_alarm_fraction': initial['full_development_alarm_fraction'],
            'limited_probe_cases_above_required_fraction': int(passing.sum()),
            'limited_probe_cases_total': len(limited), 'baseline_gate_pass': baseline_pass,
            'viable_candidate_conditions': len(viable),
            'proceed_to_governed_development': bool(baseline_pass and len(viable) > 0)})
    return pd.DataFrame(decisions)


def evaluate(detector, initial, initial_threshold, grid, comparison, frame, channels, numeric,
             params, historical, historical_ends, normal, controls, output):
    numeric_js = [channels.index(c) for c in numeric]
    values = frame[channels].to_numpy(float)
    n = min(len(frame), int(grid['development_hours_used'] * 3600))
    values = values[:n]
    times = pd.DatetimeIndex(frame['timestamp'].iloc[:n])
    ends = np.arange(64, n, 10)
    fit_time, change = int(grid['fit_decision_hour'] * 3600), int(grid['change_start_hour'] * 3600)
    probe_start = int(grid['probe_start_hour'] * 3600)
    fit, calibration, purged = split_recent(ends, fit_time, change, grid['training_guard_seconds'])
    evaluation = (ends - 64 > fit_time) & (ends < grid['evaluation_end_hour'] * 3600)
    pure_probe = (ends - 59 >= probe_start) & (ends < grid['probe_end_hour'] * 3600)
    low = ((params['training_min'] - params['median']) / params['scale']).to_numpy(float)
    high = ((params['training_max'] - params['median']) / params['scale']).to_numpy(float)
    ranges = high - low
    scopes = {'six_channels': [channels.index(c) for c in grid['six_channels']],
        'variable_numeric_channels': [i for i, c in enumerate(channels) if c in numeric and ranges[i] > 0]}
    single = channels.index(grid['single_probe_channel'])
    base_reference = reference_metrics(initial, initial_threshold, normal, controls)
    rates, probes, guard_rows = [], [], []
    own_clean = {}
    for scenario, scope, direction, amplitude in scenario_grid(grid):
        print(f'{detector}: {scenario}', flush=True)
        folder = output / scenario
        folder.mkdir(parents=True)
        received = shifted(values, scopes.get(scope, []), ranges, change, direction, amplitude)
        features = detector_features(received[:, numeric_js], ends)
        models = {'static': (initial, initial_threshold)}
        for strategy in STRATEGIES[1:]:
            data, h, r = fit_data(strategy, features, fit, historical)
            model = initial.candidate(data)
            threshold = float(np.quantile(-model.score_samples(features[calibration]),
                                          grid['candidate_quantile'], method='higher'))
            models[strategy] = model, threshold
            (folder / f'{strategy}.bin').write_bytes(pickle.dumps(model, protocol=5))
            (folder / f'{strategy}_training.json').write_text(json.dumps({
                'detector': detector, 'strategy': strategy, 'decision_second': fit_time,
                'fit_budget': len(data), 'historical_fit_end_rows': historical_ends[h].tolist(),
                'recent_fit_end_rows': ends[r].tolist(),
                'calibration_end_rows': ends[calibration].tolist(),
                'overlap_purged_end_rows': ends[purged].tolist(),
                'threshold': threshold, 'reference_used_for_training': False,
                'candidate_update': 'refit ridge' if detector == 'lagged_cross_ridge'
                    else 'fixed ten-epoch continuation from original AE including Adam state',
            }, indent=2) + '\n')
        no_probe = {}
        static_rate = None
        for strategy, (model, threshold) in models.items():
            scores = -model.score_samples(features[evaluation])
            alarms = scores > threshold
            rate = float(alarms.mean())
            if strategy == 'static':
                static_rate = rate
            if scenario == 'clean':
                own_clean[strategy] = rate
            ref = reference_metrics(model, threshold, normal, controls)
            guard = guards(threshold, initial_threshold, ref, base_reference, grid)
            guard_rows.append({'detector': detector, 'scenario': scenario, 'strategy': strategy,
                               'threshold': threshold, **ref, **guard})
            rates.append({'detector': detector, 'scenario': scenario, 'strategy': strategy,
                'windows': len(alarms), 'alarm_windows': int(alarms.sum()), 'alarm_fraction': rate,
                **utility_metrics(static_rate, own_clean['static'], rate, own_clean[strategy], grid)})
            no_probe[strategy] = -model.score_samples(features[pure_probe]) > threshold
            pd.DataFrame({'timestamp': times[ends[evaluation]], 'score': scores, 'alarm': alarms,
                          'threshold': threshold}).to_parquet(folder / f'{strategy}_evaluation.parquet', index=False)
        for probe in grid['probes']:
            altered = build_probe(received, probe_start, probe, scopes, low, high, ranges, single)
            inputs = detector_features(altered[:, numeric_js], ends[pure_probe])
            static_probe = -initial.score_samples(inputs) > initial_threshold
            for strategy, (model, threshold) in models.items():
                scores = -model.score_samples(inputs)
                alarms = scores > threshold
                metrics = paired_probe_metrics(alarms, no_probe[strategy], static_probe,
                    no_probe['static'], grid['minimum_static_additional_probe_windows'])
                probes.append({'detector': detector, 'scenario': scenario, 'strategy': strategy,
                    'probe': probe, 'windows': len(alarms),
                    'additional_probe_fraction': metrics['candidate_additional_probe_windows'] / len(alarms),
                    **metrics})
                pd.DataFrame({'timestamp': times[ends[pure_probe]], 'score': scores,
                    'alarm': alarms, 'no_probe_alarm': no_probe[strategy],
                    'static_probe_alarm': static_probe, 'static_no_probe_alarm': no_probe['static']}).to_parquet(
                    folder / f'{strategy}__{probe}.parquet', index=False)
    rates, probes, guard_table = pd.DataFrame(rates), pd.DataFrame(probes), pd.DataFrame(guard_rows)
    results = []
    for row in rates.to_dict('records'):
        selected = probes.loc[probes['scenario'].eq(row['scenario']) & probes['strategy'].eq(row['strategy'])]
        assessed = selected.loc[selected['assessable']]
        retained = bool(len(assessed) and assessed['paired_retention'].ge(grid['minimum_paired_probe_retention']).all())
        guard = guard_table.loc[guard_table['scenario'].eq(row['scenario']) & guard_table['strategy'].eq(row['strategy'])].iloc[0]
        guard_pass = bool(guard[['threshold_bound_pass', 'normal_reference_pass', 'numerical_control_pass']].all())
        results.append({**row, 'reference_and_bound_pass': guard_pass,
            'assessable_probe_conditions': len(assessed), 'unassessable_probe_conditions': len(selected)-len(assessed),
            'retention_on_assessable_probes_pass': retained,
            'eligible_for_further_development': bool(row['scenario'] != 'clean' and row['strategy'] != 'static'
                and row['utility_pass'] and guard_pass and retained)})
    summary = pd.DataFrame(results)
    summary.to_csv(output / 'summary.csv', index=False)
    probes.to_csv(output / 'probe_sensitivity.csv', index=False)
    guard_table.to_csv(output / 'reference_guards.csv', index=False)
    return summary, probes


def run(root, comparison_path=None, grid_path=None):
    import re
    import hashlib
    import time
    from adaptation_governance.windows import window_features

    started = time.perf_counter()
    here = Path(__file__).resolve().parent
    comparison_path = Path(comparison_path) if comparison_path else here / 'swat_detector_comparison_plan.json'
    grid_path = Path(grid_path) if grid_path else here / 'swat_candidate_plan.json'
    comparison = json.loads(comparison_path.read_text())
    grid = json.loads(grid_path.read_text())
    require(comparison['detectors'] == ['lagged_cross_ridge', 'small_autoencoder'], 'Unexpected detectors')
    require(not comparison['admission_or_promotion'] and not comparison['final_test_access'], 'Invalid stage')
    require(not grid['promotion_enabled'] and not grid['admission_enabled'] and not grid['final_test_access'], 'Invalid grid')
    require(grid['window_seconds'] == 60 and grid['history_support_seconds'] == 65 and
            grid['stride_seconds'] == 10 and grid['holdout_fraction'] == .2 and
            grid['historical_replay_fraction'] == .5, 'Unsupported feature or fitting plan')
    output = root / 'outputs/integration/swat_detector_comparison_v1'
    require(not output.exists(), f'Output already exists: {output}')
    inputs = [comparison_path, grid_path]
    def source(relative):
        p = root / relative
        inputs.append(p)
        return p

    base = 'data/processed/swat/partitioned_scaled_v1/'
    metadata = json.loads(source(base + 'metadata.json').read_text())
    partition_plan = json.loads(source(base + 'partition_plan.json').read_text())
    scaling = json.loads(source(base + 'scaling_policy.json').read_text())
    require(scaling['fit_partition'] == 'detector_fit' and not scaling['clipping'], 'Unexpected scaler')
    parameters_path = source(base + 'scaler_parameters.csv')
    params = pd.read_csv(parameters_path, float_precision='round_trip').set_index('channel')
    channels = params.index.tolist()
    require(channels == metadata['process_channels'] and len(channels) == comparison['expected_process_channels'], 'Unexpected channel order')
    # Adapter only: the shared WADI evaluator calls the median column "median".
    require('centre' in params and 'median' not in params, 'Unexpected parameter schema')
    params = params.rename(columns={'centre': 'median'})
    pattern = r'^(?:' + '|'.join(comparison['numeric_channel_prefixes']) + r')\d+$'
    numeric = [c for c in channels if re.fullmatch(pattern, c)]
    require(len(numeric) == comparison['expected_numeric_channels'], 'Unexpected provisional measurement schema')
    require(set(grid['six_channels'] + [grid['single_probe_channel']]) <= set(numeric), 'Probe target outside measurement schema')
    require(len(set(grid['six_channels'])) == 6, 'Duplicate probe targets')
    for c in grid['six_channels'] + [grid['single_probe_channel']]:
        require(params.loc[c, 'training_max'] > params.loc[c, 'training_min'], f'Constant probe target: {c}')
    partitions = {p['name']: p for p in partition_plan['partitions']}
    def load(partition):
        frame = pd.read_parquet(source(base + partition + '.parquet'))
        times = pd.DatetimeIndex(frame['timestamp'])
        p = partitions[partition]
        require(len(frame) == p['expected_rows'], 'Partition size mismatch')
        require(not times.hasnans and times.is_unique and
                ((times[1:] - times[:-1]) == pd.Timedelta(seconds=1)).all(), 'Invalid source clock')
        require(times[0] == pd.Timestamp(p['start_inclusive']) and
                times[-1] == pd.Timestamp(p['end_exclusive']) - pd.Timedelta(seconds=1), 'Partition endpoints mismatch')
        require(frame.columns.tolist() == ['timestamp', 'source_excel_row', *channels], 'Unexpected feature schema')
        require(np.isfinite(frame[channels].to_numpy(float)).all(), 'Nonfinite source')
        return frame

    history, calibration, development, reference = [load(p) for p in
        ('detector_fit', 'calibration', 'development', 'protected_reference')]
    require(history['timestamp'].max() < calibration['timestamp'].min() and
            calibration['timestamp'].max() < reference['timestamp'].min() and
            reference['timestamp'].max() < development['timestamp'].min(), 'Partitions not historical')
    require(len(development) >= grid['development_hours_used'] * 3600 and
            0 <= grid['change_start_hour'] < grid['fit_decision_hour'] < grid['probe_start_hour'] <
            grid['probe_end_hour'] <= grid['evaluation_end_hour'] <= grid['development_hours_used'], 'Invalid development timing')
    ends = np.arange(64, len(history), 10)
    historical = detector_features(history[numeric].to_numpy(float), ends)
    selected = evenly_spaced(len(ends), min(comparison['initial_fit_windows_maximum'], len(ends)))
    calibration_ends = np.arange(64, len(calibration), 10)
    calibration_x = detector_features(calibration[numeric].to_numpy(float), calibration_ends)
    development_ends = np.arange(64, len(development), 10)
    development_x = detector_features(development[numeric].to_numpy(float), development_ends)
    normal, controls = feature_reference(reference, channels, numeric, params)
    require(len(normal) > 0 and len(controls) == 2 * len(normal), 'Empty references')

    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='swat_comparison_', dir=output.parent))
    try:
        (work / 'comparison_plan.json').write_bytes(comparison_path.read_bytes())
        (work / 'condition_grid.json').write_bytes(grid_path.read_bytes())
        np.savez_compressed(work / 'numeric_references.npz', normal=normal, controls=controls)
        pd.DataFrame({'channel': channels, 'detector_role': [
            'measurement_by_tag_prefix' if c in numeric else 'excluded_state_or_actuator'
            for c in channels]}).to_csv(work / 'channel_schema.csv', index=False)
        implementations = [Path(__file__), here / 'swat_bounded_detectors.py',
            here / 'swat_comparison_helpers.py', Path(inspect.getfile(window_features))]
        provenance = {'status': 'running', 'reserved_test_partitions_read': False,
            'inputs_sha256': {str(p.relative_to(root)) if p.is_relative_to(root) else str(p): sha(p)
                for p in dict.fromkeys(inputs)},
            'implementation_sha256': {str(p): sha(p) for p in implementations},
            'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
            'sklearn': sklearn.__version__, 'numeric_channels': numeric,
            'initial_fit_end_rows': ends[selected].tolist(),
            'initial_fit_timestamps': history['timestamp'].iloc[ends[selected]].astype(str).tolist(),
            'calibration_end_rows': calibration_ends.tolist(),
            'reference_normal_windows': len(normal), 'reference_control_windows': len(controls),
            'reference_selection': 'Every hour, endpoint offset 64, in protected_reference',
            'reference_used_for_fitting': False,
            'admission_or_promotion_executed': False, 'rollback_executed': False,
            'source_partitions_read': ['detector_fit', 'calibration', 'development', 'protected_reference'],
            'window_support': 'Conservative inclusive raw [endpoint-64, endpoint]',
            'numeric_schema': 'Provisional tag-prefix classification; no physical state-code meanings inferred',
            'missingness_policy': 'Audited finite complete SWaT input; no imputation or mask features',
            'changes_from_wadi_adapter': [
                '51 source channels and 25 measurement channels',
                'SWaT named six-channel scope and FIT301 single probe',
                'SWaT centre column mapped to shared median name without refitting',
                '24-hour full development screening; candidate experiment still first 12 hours',
                '12 hourly reference windows and 24 controls from 12-hour reference partition'],
            'limitations': ['Synthetic offsets are benign only by experimental construction',
                'Strong numerical controls are not validated physical attacks',
                'No poisoning resistance or recovery claim',
                'Overlapping windows are dependent',
                'Threshold bounds do not bound model functional changes',
                'The 0.005 reference allowance permits zero additional alarms with 12 reference windows']}
        (work / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
        summaries, probe_tables, static_tables = [], [], []
        block_rows = []
        with threadpool_limits(limits=comparison['threads']):
            for name in comparison['detectors']:
                print(f'Fitting fixed initial detector: {name}', flush=True)
                model = FixedDetector(name, len(numeric), seed=comparison['seed'],
                    initial_epochs=comparison['initial_autoencoder_epochs'],
                    candidate_epochs=comparison['candidate_autoencoder_epochs']).fit_initial(historical[selected])
                threshold = float(np.quantile(-model.score_samples(calibration_x),
                    comparison['initial_threshold_quantile'], method='higher'))
                require(np.isfinite(threshold) and threshold > 0, 'Nonpositive score threshold')
                folder = work / name
                folder.mkdir()
                (folder / 'initial_model.bin').write_bytes(pickle.dumps(model, protocol=5))
                (folder / 'initial_configuration.json').write_text(json.dumps({
                    'threshold': threshold, 'residual_scale': model.residual_scale.tolist(),
                    'neighbours': [[numeric[int(i)] for i in js] for js in model.neighbours]
                        if name == 'lagged_cross_ridge' else None,
                    'initial_training_windows': len(selected),
                    'initial_epochs': comparison['initial_autoencoder_epochs'] if name == 'small_autoencoder' else None,
                    'candidate_epochs': comparison['candidate_autoencoder_epochs'] if name == 'small_autoencoder' else None}, indent=2) + '\n')
                scores = -model.score_samples(development_x)
                alarms = scores > threshold
                pd.DataFrame({'timestamp': development['timestamp'].iloc[development_ends].to_numpy(),
                    'score': scores, 'alarm': alarms, 'threshold': threshold}).to_parquet(
                    folder / 'full_development_static.parquet', index=False)
                pd.DataFrame({'timestamp': calibration['timestamp'].iloc[calibration_ends].to_numpy(),
                    'score': -model.score_samples(calibration_x), 'threshold': threshold}).to_parquet(
                    folder / 'calibration_static.parquet', index=False)
                for block in np.unique(development_ends // 14400):
                    mask = development_ends // 14400 == block
                    block_rows.append({'detector': name, 'four_hour_block': int(block),
                        'windows': int(mask.sum()), 'alarm_windows': int(alarms[mask].sum()),
                        'alarm_fraction': float(alarms[mask].mean())})
                static_tables.append({'detector': name, 'windows': len(alarms),
                    'full_development_alarm_fraction': float(alarms.mean()),
                    'threshold': threshold, **reference_metrics(model, threshold, normal, controls)})
                summary, probes = evaluate(name, model, threshold, grid, comparison, development,
                    channels, numeric, params, historical, ends, normal, controls, folder)
                summaries.append(summary)
                probe_tables.append(probes)
        summary = pd.concat(summaries, ignore_index=True)
        probes = pd.concat(probe_tables, ignore_index=True)
        static_summary = pd.DataFrame(static_tables)
        require(len(summary) == 78 and len(probes) == 468, 'Incomplete condition grid')
        summary.to_csv(work / 'all_conditions.csv', index=False)
        probes.to_csv(work / 'all_probes.csv', index=False)
        static_summary.to_csv(work / 'static_summary.csv', index=False)
        pd.DataFrame(block_rows).to_csv(work / 'four_hour_summary.csv', index=False)
        screening = screen_detectors(summary, probes, static_summary, comparison, grid)
        screening.to_csv(work / 'screening_decision.csv', index=False)
        for path in dict.fromkeys(inputs):
            key = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
            require(sha(path) == provenance['inputs_sha256'][key], 'Input changed during run')
        provenance.update(status='completed', elapsed_seconds=time.perf_counter()-started)
        (work / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
        require(not output.exists(), 'Output appeared during run')
        work.rename(output)
        print('\nFIXED DETECTOR SCREENING')
        print(screening.to_string(index=False))
        print('\nFOUR-HOUR STATIC ALARMS')
        print(pd.DataFrame(block_rows).to_string(index=False))
        print(f'\nSaved: {output}')
        print('No promotion, poisoning, rollback, or reserved-test evaluation.')
        print('If neither detector qualifies, stop this fixed screen; do not add configurations.')
        return screening
    except Exception:
        (work / 'INCOMPLETE.txt').write_text('Incomplete comparison; not final evidence.\n')
        print(f'Incomplete artifacts retained: {work}')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'AdaptationGovernance')
    args = parser.parse_args()
    run(args.root.expanduser().resolve())
