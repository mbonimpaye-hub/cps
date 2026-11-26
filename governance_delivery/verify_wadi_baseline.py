"""Read-only WADI integration gate. Run from governance_delivery.

This script never fits a model or reads final-test/reference partitions.
"""
from pathlib import Path
import argparse
import hashlib
import inspect
import json
import platform
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd
import sklearn

from adaptation_governance.windows import window_features


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def verify_partition(frame, index, saved, channels, model, threshold):
    """Validate exact source support and reproduce saved baseline predictions."""
    require(len(index) > 0, 'Empty window index')
    for column in ('start_row_inclusive', 'stop_row_exclusive', 'window_id'):
        require(pd.api.types.is_integer_dtype(index[column]),
                f'Expected integer index column: {column}')
    times = pd.DatetimeIndex(pd.to_datetime(frame['timestamp'], errors='raise'))
    require(not times.hasnans and times.is_unique and times.is_monotonic_increasing,
            'Invalid source timestamps')
    require(((times[1:] - times[:-1]) == pd.Timedelta(seconds=1)).all(),
            'Source must be sampled every second')
    starts = index['start_row_inclusive'].to_numpy()
    stops = index['stop_row_exclusive'].to_numpy()
    expected_starts = np.arange(0, len(frame) - 59, 10, dtype=np.int64)
    require(np.array_equal(starts, expected_starts), 'Unexpected 60/10 window grid')
    require(np.array_equal(stops, starts + 60), 'Unexpected window support')
    require(np.array_equal(index['window_id'], np.arange(len(index))),
            'Unexpected window IDs')
    require(len(saved) == len(index), 'Saved score row count differs')
    require(np.array_equal(saved['window_id'], index['window_id']),
            'Saved window IDs differ')
    for column, actual in [('start_timestamp', times[starts]),
                           ('end_timestamp', times[stops - 1])]:
        require(pd.DatetimeIndex(pd.to_datetime(index[column])).equals(actual),
                f'Window {column} differs from source')
    require(pd.DatetimeIndex(pd.to_datetime(saved['timestamp'])).equals(times[stops - 1]),
            'Saved score timestamps differ')
    masks = ['missing__' + channel for channel in channels]
    require(frame[masks].isin([0, 1, False, True]).all().all(),
            'Missingness indicators must be binary and present')
    cumulative = np.r_[0, frame[masks].to_numpy(dtype=np.int64).sum(axis=1).cumsum()]
    missing = cumulative[stops] - cumulative[starts]
    require(np.array_equal(index['original_missing_cells'], missing),
            'Original missing-cell counts differ')
    for flags in (index['has_original_missing'], saved['has_original_missing']):
        require(flags.isin([True, False]).all() and
                np.array_equal(flags.to_numpy(), missing > 0),
                'Original missingness flags differ')
    values = frame[channels].to_numpy(dtype=np.float64)
    features = window_features(values, stops - 1, window=60)
    # Independent copy of the archived pilot expression is the integration oracle.
    for row, (start, stop) in enumerate(zip(starts, stops)):
        block = values[start:stop]
        old = np.concatenate([block.mean(axis=0), block.std(axis=0, ddof=0),
                              block[-1], block[-1] - block[0]])
        require(np.array_equal(features[row], old), 'Feature extraction differs')
    require(getattr(model, 'n_features_in_', None) == features.shape[1],
            'Model feature dimension differs')
    scores = -model.score_samples(features)
    previous = saved['anomaly_score'].to_numpy(dtype=float)
    require(np.isfinite(scores).all() and np.isfinite(previous).all(),
            'Nonfinite scores')
    np.testing.assert_allclose(scores, previous, rtol=0, atol=1e-12,
                               err_msg='Frozen model scores differ')
    alarms = scores > threshold
    require(saved['alarm'].isin([True, False]).all() and
            np.array_equal(alarms, saved['alarm'].to_numpy()), 'Alarm decisions differ')
    table = pd.DataFrame({'window_id': index['window_id'],
                          'raw_start': times[starts], 'raw_end': times[stops - 1],
                          'anomaly_score': scores, 'alarm': alarms,
                          'has_original_missing': missing > 0})
    return table, {
        'windows': len(index), 'features': features.shape[1],
        'maximum_absolute_score_difference': float(np.max(np.abs(scores - previous))),
        'alarm_windows': int(alarms.sum()), 'alarm_fraction': float(alarms.mean()),
        'feature_equivalence': 'exact', 'alarm_equivalence': 'exact',
    }


def run(root):
    source = root / 'data/processed/wadi/partitioned_scaled_v2'
    indices = root / 'data/processed/wadi/pilot_window_indices'
    baseline = root / 'outputs/pilots/wadi_static_iforest_v2'
    parameters = root / 'configs/wadi/scaling_v2/scaler_parameters.csv'
    final = root / 'outputs/integration/wadi_baseline_equivalence_v1'
    require(not final.exists(), f'Output already exists: {final}')
    channels = pd.read_csv(parameters)['channel'].tolist()
    require(len(channels) == 123 and len(set(channels)) == 123, 'Expected 123 unique channels')
    config = json.loads((baseline / 'configuration.json').read_text())
    names = [f'{stat}__{channel}' for stat in ('mean', 'std', 'last', 'net_change')
             for channel in channels]
    require(config['feature_names'] == names, 'Model feature order differs from scaler')
    require(config['training_partition'] == 'detector_fit' and
            config['calibration_partition'] == 'calibration', 'Unexpected baseline provenance')
    threshold = float(config['threshold'])
    require(np.isfinite(threshold) and threshold > 0, 'Invalid saved threshold')
    model = joblib.load(baseline / 'model.joblib')  # User's trusted local artifact only.
    final.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='baseline_gate_', dir=final.parent))
    inputs = [parameters, baseline / 'configuration.json', baseline / 'model.joblib']
    try:
        results = []
        for partition in ('calibration', 'development'):
            print(f'Verifying {partition} ...', flush=True)
            paths = [source / f'{partition}.parquet', indices / f'{partition}.parquet',
                     baseline / f'{partition}_scores.parquet']
            inputs.extend(paths)
            frame = pd.read_parquet(paths[0], columns=['timestamp'] + channels +
                                   ['missing__' + c for c in channels])
            index, saved = (pd.read_parquet(path) for path in paths[1:])
            require(index['partition'].eq(partition).all(), 'Index partition differs')
            table, result = verify_partition(frame, index, saved, channels, model, threshold)
            if partition == 'calibration':
                recomputed = float(np.quantile(table['anomaly_score'], .99, method='higher'))
                require(abs(recomputed - threshold) <= 1e-12, 'Calibration threshold differs')
            table.to_parquet(work / f'{partition}_verified.parquet', index=False)
            results.append({'partition': partition, **result})
        pd.DataFrame(results).to_csv(work / 'summary.csv', index=False)
        (work / 'verification.json').write_text(json.dumps({
            'status': 'passed', 'threshold': threshold, 'score_absolute_tolerance': 1e-12,
            'partitions_read': ['calibration', 'development'],
            'detector_fit_read': False, 'reference_read': False, 'final_tests_read': False,
            'model_fitted': False, 'adaptation_executed': False,
            'python': platform.python_version(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'sklearn': sklearn.__version__,
            'inputs_sha256': {str(p.relative_to(root)): digest(p) for p in inputs},
            'runner_sha256': digest(Path(__file__)),
            'shared_features_sha256': digest(Path(inspect.getfile(window_features))),
        }, indent=2) + '\n')
        work.rename(final)
        print(pd.DataFrame(results).to_string(index=False))
        print(f'\nPASS: baseline integration verified. Saved: {final}')
        print('No adaptation performed; final tests and protected reference not read.')
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'AdaptationGovernance')
    run(parser.parse_args().root.expanduser().resolve())
