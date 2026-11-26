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

from bounded_detectors import FixedDetector, detector_features
from run_candidate_feasibility import (require, sha, scenario_grid, shifted, build_probe,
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


def run(root, comparison_path=None):
    here = Path(__file__).resolve().parent
    comparison_path = Path(comparison_path) if comparison_path else here / 'detector_comparison_plan.json'
    comparison = json.loads(comparison_path.read_text())
    require(comparison['detectors'] == ['lagged_cross_ridge', 'small_autoencoder'] and
        not comparison['admission_or_promotion'] and not comparison['final_test_access'], 'Unexpected stage plan')
    grid_path = root / 'governance_delivery/candidate_plan.json'
    grid = json.loads(grid_path.read_text())
    output = root / 'outputs/integration/wadi_detector_comparison_v1'
    require(not output.exists(), f'Output already exists: {output}')
    inputs = [comparison_path, grid_path]
    def source(relative):
        p = root / relative
        inputs.append(p)
        return p
    previous = json.loads(source('outputs/integration/wadi_candidate_feasibility_v1/provenance.json').read_text())
    require(previous['status'] == 'completed' and sha(grid_path) == previous['plan_sha256'],
            'Prior feasibility incomplete or grid changed')
    for relative, expected in previous['inputs_sha256'].items():
        require(sha(source(relative)) == expected, f'Prior input changed: {relative}')
    params = pd.read_csv(source('configs/wadi/scaling_v2/scaler_parameters.csv')).set_index('channel')
    channels = params.index.tolist()
    schema = pd.read_csv(source('configs/wadi/channel_types_provisional.csv'))
    numeric_set = set(schema.loc[schema['provisional_role'].eq('numeric_candidate'), 'channel'])
    numeric = [c for c in channels if c in numeric_set]
    require(len(channels) == 123 and len(numeric) == 69, 'Unexpected WADI channel schema')
    def load(partition):
        frame = pd.read_parquet(source(f'data/processed/wadi/partitioned_scaled_v2/{partition}.parquet'))
        times = pd.DatetimeIndex(frame['timestamp'])
        require(not times.hasnans and times.is_unique and
                ((times[1:]-times[:-1]) == pd.Timedelta(seconds=1)).all(), 'Invalid source clock')
        require(np.isfinite(frame[channels].to_numpy(float)).all(), 'Nonfinite source')
        return frame
    history, calibration, development, reference = [load(p) for p in
        ('detector_fit', 'calibration', 'development', 'protected_reference')]
    require(pd.Timestamp(history['timestamp'].max()) < pd.Timestamp(calibration['timestamp'].min()) and
            pd.Timestamp(calibration['timestamp'].max()) < pd.Timestamp(reference['timestamp'].min()) and
            pd.Timestamp(reference['timestamp'].max()) < pd.Timestamp(development['timestamp'].min()),
            'Partitions are not strictly historical')
    ends = np.arange(64, len(history), 10)
    historical = detector_features(history[numeric].to_numpy(float), ends)
    selected = evenly_spaced(len(ends), min(comparison['initial_fit_windows_maximum'], len(ends)))
    calibration_x = detector_features(calibration[numeric].to_numpy(float), np.arange(64, len(calibration), 10))
    development_ends = np.arange(64, len(development), 10)
    development_x = detector_features(development[numeric].to_numpy(float), development_ends)
    normal, controls = feature_reference(reference, channels, numeric, params)
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='detector_comparison_', dir=output.parent))
    try:
        (work / 'comparison_plan.json').write_bytes(comparison_path.read_bytes())
        (work / 'condition_grid.json').write_bytes(grid_path.read_bytes())
        np.savez_compressed(work / 'numeric_references.npz', normal=normal, controls=controls)
        helpers = [Path(__file__), here / 'bounded_detectors.py',
                   Path(inspect.getfile(scenario_grid)), Path(inspect.getfile(detector_features))]
        provenance = {'status': 'running', 'final_tests_read': False,
            'inputs_sha256': {str(p.relative_to(root)) if p.is_relative_to(root) else str(p): sha(p)
                             for p in dict.fromkeys(inputs)},
            'implementation_sha256': {str(p): sha(p) for p in helpers},
            'python': platform.python_version(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'sklearn': sklearn.__version__, 'numeric_channels': numeric,
            'initial_fit_end_rows': ends[selected].tolist(),
            'missingness_policy': 'Keep previously causally filled observations; no missingness feature',
            'source_missing_cells': {name: int(frame[['missing__'+c for c in channels]].to_numpy(bool).sum())
                for name, frame in [('detector_fit', history), ('calibration', calibration),
                                    ('development', development), ('protected_reference', reference)]},
            'reference_used_for_fitting': False, 'admission_or_promotion_executed': False}
        (work / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
        summaries, probe_tables, static_tables = [], [], []
        with threadpool_limits(limits=comparison['threads']):
            for name in comparison['detectors']:
                print(f'Fitting fixed initial detector: {name}', flush=True)
                model = FixedDetector(name, len(numeric), seed=comparison['seed'],
                    initial_epochs=comparison['initial_autoencoder_epochs'],
                    candidate_epochs=comparison['candidate_autoencoder_epochs']).fit_initial(historical[selected])
                threshold = float(np.quantile(-model.score_samples(calibration_x),
                                             comparison['initial_threshold_quantile'], method='higher'))
                folder = work / name
                folder.mkdir()
                (folder / 'initial_model.bin').write_bytes(pickle.dumps(model, protocol=5))
                (folder / 'initial_configuration.json').write_text(json.dumps({
                    'threshold': threshold, 'residual_scale': model.residual_scale.tolist(),
                    'neighbours': [[numeric[int(i)] for i in js] for js in model.neighbours]
                        if name == 'lagged_cross_ridge' else None,
                    'initial_training_windows': len(selected), 'epochs': comparison['initial_autoencoder_epochs']
                        if name == 'small_autoencoder' else None}, indent=2) + '\n')
                scores = -model.score_samples(development_x)
                alarms = scores > threshold
                pd.DataFrame({'timestamp': development['timestamp'].iloc[development_ends].to_numpy(),
                    'score': scores, 'alarm': alarms, 'threshold': threshold}).to_parquet(
                    folder / 'full_development_static.parquet', index=False)
                static_tables.append({'detector': name, 'windows': len(alarms),
                    'full_development_alarm_fraction': float(alarms.mean()),
                    'threshold': threshold, **reference_metrics(model, threshold, normal, controls)})
                summary, probes = evaluate(name, model, threshold, grid, comparison, development,
                    channels, numeric, params, historical, ends, normal, controls, folder)
                summaries.append(summary)
                probe_tables.append(probes)
        summary, probes, static_summary = pd.concat(summaries, ignore_index=True), pd.concat(probe_tables, ignore_index=True), pd.DataFrame(static_tables)
        summary.to_csv(work / 'all_conditions.csv', index=False)
        probes.to_csv(work / 'all_probes.csv', index=False)
        static_summary.to_csv(work / 'static_summary.csv', index=False)
        screening = screen_detectors(summary, probes, static_summary, comparison, grid)
        screening.to_csv(work / 'screening_decision.csv', index=False)
        # Preserve the previous IF comparison alongside, without rerunning/relabeling it.
        for filename in ('summary.csv', 'probe_sensitivity.csv'):
            p = source('outputs/integration/wadi_candidate_feasibility_v1/' + filename)
            (work / ('previous_if_' + filename)).write_bytes(p.read_bytes())
            provenance['inputs_sha256'][str(p.relative_to(root))] = sha(p)
        provenance['status'] = 'completed'
        (work / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
        work.rename(output)
        print('\nFIXED DETECTOR SCREENING')
        print(screening.to_string(index=False))
        print(f'\nSaved: {output}')
        print('No deployment or final-test evaluation. Stop this screen if neither detector qualifies; do not add configurations.')
    except Exception:
        (work / 'INCOMPLETE.txt').write_text('Incomplete comparison; not final evidence.\n')
        print(f'Incomplete artifacts retained: {work}')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'AdaptationGovernance')
    run(parser.parse_args().root.expanduser().resolve())
