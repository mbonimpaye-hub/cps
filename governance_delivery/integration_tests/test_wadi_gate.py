import json
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from adaptation_governance.windows import window_features
from verify_wadi_baseline import verify_partition, run


class GateTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.channels = ['C' + str(i) for i in range(123)]
        self.frame = pd.DataFrame(rng.normal(size=(180, 123)), columns=self.channels)
        self.frame['timestamp'] = pd.date_range('2017-10-02', periods=180, freq='s')
        masks = pd.DataFrame(0, index=self.frame.index,
                             columns=['missing__' + c for c in self.channels])
        masks.iloc[25, 0] = 1
        self.frame = pd.concat([self.frame, masks], axis=1)
        starts = np.arange(0, 121, 10)
        self.index = pd.DataFrame({
            'partition': 'calibration', 'window_id': np.arange(13),
            'start_row_inclusive': starts, 'stop_row_exclusive': starts + 60,
            'start_timestamp': self.frame['timestamp'].iloc[starts].to_numpy(),
            'end_timestamp': self.frame['timestamp'].iloc[starts + 59].to_numpy(),
            'original_missing_cells': (starts <= 25).astype(int),
            'has_original_missing': starts <= 25,
        })
        features = window_features(self.frame[self.channels], starts + 59)
        self.model = IsolationForest(n_estimators=10, random_state=42).fit(features)
        scores = -self.model.score_samples(features)
        self.threshold = float(np.quantile(scores, .99, method='higher'))
        self.saved = pd.DataFrame({
            'window_id': self.index['window_id'], 'timestamp': self.index['end_timestamp'],
            'anomaly_score': scores, 'alarm': scores > self.threshold,
            'has_original_missing': starts <= 25,
        })

    def check(self):
        return verify_partition(self.frame, self.index, self.saved,
                                self.channels, self.model, self.threshold)

    def test_reproduce_predictions(self):
        _, result = self.check()
        self.assertEqual(result['maximum_absolute_score_difference'], 0)

    def test_tampered_score_fails(self):
        self.saved.loc[0, 'anomaly_score'] += .01
        with self.assertRaises(AssertionError):
            self.check()

    def test_tampered_timestamp_fails(self):
        self.index.loc[0, 'end_timestamp'] += pd.Timedelta(seconds=1)
        with self.assertRaisesRegex(ValueError, 'timestamp'):
            self.check()

    def test_missingness_mismatch_fails(self):
        self.saved.loc[0, 'has_original_missing'] = False
        with self.assertRaisesRegex(ValueError, 'missingness'):
            self.check()

    def test_window_grid_mismatch_fails(self):
        self.index.loc[0, 'start_row_inclusive'] = 1
        with self.assertRaisesRegex(ValueError, 'grid'):
            self.check()

    def test_full_runner_without_test_or_reference_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'data/processed/wadi/partitioned_scaled_v2'
            indices = source.parent / 'pilot_window_indices'
            baseline = root / 'outputs/pilots/wadi_static_iforest_v2'
            configdir = root / 'configs/wadi/scaling_v2'
            for folder in (source, indices, baseline, configdir):
                folder.mkdir(parents=True)
            pd.DataFrame({'channel': self.channels}).to_csv(
                configdir / 'scaler_parameters.csv', index=False)
            joblib.dump(self.model, baseline / 'model.joblib')
            (baseline / 'configuration.json').write_text(json.dumps({
                'threshold': self.threshold, 'training_partition': 'detector_fit',
                'calibration_partition': 'calibration',
                'feature_names': [f'{s}__{c}' for s in
                    ('mean', 'std', 'last', 'net_change') for c in self.channels]}))
            for partition in ('calibration', 'development'):
                self.frame.to_parquet(source / f'{partition}.parquet')
                self.index.assign(partition=partition).to_parquet(indices / f'{partition}.parquet')
                self.saved.to_parquet(baseline / f'{partition}_scores.parquet')
            run(root)
            output = root / 'outputs/integration/wadi_baseline_equivalence_v1'
            report = json.loads((output / 'verification.json').read_text())
            self.assertEqual(report['status'], 'passed')
            self.assertFalse(report['adaptation_executed'])
            with self.assertRaisesRegex(ValueError, 'already exists'):
                run(root)


if __name__ == '__main__':
    unittest.main()
