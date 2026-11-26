from pathlib import Path
import contextlib
import io
import json
import pickle
import tempfile
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from swat_bounded_detectors import FixedDetector, detector_features
from swat_comparison_helpers import split_recent, paired_probe_metrics
from run_swat_detector_comparison import run, screen_detectors

HERE = Path(__file__).resolve().parents[1]

class ComparisonTests(unittest.TestCase):
    def test_purging_and_past_only_support(self):
        ends = np.arange(64, 7200, 10)
        fit, cal, purged = split_recent(ends, 3600, 900, 60)
        self.assertTrue((ends[fit] < ends[cal[0]]-64).all())
        self.assertTrue((ends[cal] <= 3540).all())
        self.assertTrue((ends[fit]-64 >= 900).all())
        self.assertGreater(len(purged), 0)

    def test_frozen_candidate_does_not_mutate_parent(self):
        rng = np.random.default_rng(42)
        values = rng.normal(size=(600, 6))
        ends = np.arange(64, 500, 10)
        x = detector_features(values, ends)
        altered = values.copy()
        altered[500:] += 100
        np.testing.assert_array_equal(x, detector_features(altered, ends))
        with threadpool_limits(2):
            for kind in ('lagged_cross_ridge', 'small_autoencoder'):
                model = FixedDetector(kind, 6, initial_epochs=1, candidate_epochs=1).fit_initial(x)
                original = pickle.dumps(model)
                candidate = model.candidate(x + .1)
                self.assertEqual(original, pickle.dumps(model))
                np.testing.assert_array_equal(candidate.residual_scale, model.residual_scale)
                self.assertTrue(np.isfinite(candidate.score_samples(x)).all())

    def test_retention_requires_additional_alarms(self):
        metrics = paired_probe_metrics(np.ones(12, bool), np.ones(12, bool),
            np.ones(12, bool), np.zeros(12, bool), 10)
        self.assertTrue(metrics['assessable'])
        self.assertEqual(metrics['paired_retention'], 0)

    def test_complete_runner_without_reserved_test_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'data/processed/swat/partitioned_scaled_v1'
            base.mkdir(parents=True)
            numeric = ['FIT101', 'LIT101', 'FIT201', 'LIT301', 'FIT301', 'LIT401'] + [f'AIT{700+i}' for i in range(19)]
            channels = numeric + [f'P{700+i}' for i in range(26)]
            (base / 'metadata.json').write_text(json.dumps({'process_channels': channels}))
            (base / 'scaling_policy.json').write_text(json.dumps({'fit_partition': 'detector_fit', 'clipping': False}))
            pd.DataFrame({'channel': channels, 'centre': np.zeros(51), 'scale': np.ones(51),
                'training_min': np.zeros(51), 'training_max': np.ones(51)}).to_csv(base/'scaler_parameters.csv', index=False)
            rng = np.random.default_rng(42)
            definitions = [('detector_fit', 2400), ('calibration', 1800), ('protected_reference', 3600), ('development', 7200)]
            cursor = pd.Timestamp('2015-12-22')
            partitions = []
            for name, n in definitions:
                times = pd.date_range(cursor, periods=n, freq='s')
                signal = np.sin(np.arange(n)/100)[:, None]
                matrix = signal + rng.normal(0, .02, (n, 51))
                frame = pd.DataFrame(matrix, columns=channels)
                frame.insert(0, 'source_excel_row', np.arange(n)+3)
                frame.insert(0, 'timestamp', times)
                frame.to_parquet(base/f'{name}.parquet', index=False)
                end = cursor + pd.Timedelta(seconds=n)
                partitions.append({'name': name, 'start_inclusive': str(cursor), 'end_exclusive': str(end), 'expected_rows': n})
                cursor = end
            (base/'partition_plan.json').write_text(json.dumps({'partitions': partitions}))
            comparison = json.loads((HERE/'swat_detector_comparison_plan.json').read_text())
            comparison.update(initial_fit_windows_maximum=100, initial_autoencoder_epochs=1, candidate_autoencoder_epochs=1)
            grid = json.loads((HERE/'swat_candidate_plan.json').read_text())
            grid.update(development_hours_used=2, change_start_hour=.25, fit_decision_hour=1,
                probe_start_hour=1.5, probe_end_hour=2, evaluation_end_hour=2)
            cp, gp = root/'comparison.json', root/'grid.json'
            cp.write_text(json.dumps(comparison)); gp.write_text(json.dumps(grid))
            with contextlib.redirect_stdout(io.StringIO()):
                run(root, cp, gp)
            output = root/'outputs/integration/swat_detector_comparison_v1'
            summary = pd.read_csv(output/'all_conditions.csv')
            probes = pd.read_csv(output/'all_probes.csv')
            self.assertEqual(len(summary), 78); self.assertEqual(len(probes), 468)
            self.assertEqual(len(list(output.rglob('*.parquet'))), 550)
            provenance = json.loads((output/'provenance.json').read_text())
            self.assertFalse(provenance['reserved_test_partitions_read'])
            for path in output.rglob('*_training.json'):
                log = json.loads(path.read_text())
                self.assertTrue(max(log['calibration_end_rows']) <= 3540)
                self.assertTrue(max(log['recent_fit_end_rows']) < min(log['calibration_end_rows'])-64)
            for path in output.rglob('*_evaluation.parquet'):
                data = pd.read_parquet(path)
                self.assertTrue((data['alarm'] == (data['score'] > data['threshold'])).all())
            with self.assertRaises(ValueError):
                run(root, cp, gp)

    def test_broad_probes_cannot_satisfy_limited_gate(self):
        comparison = json.loads((HERE/'swat_detector_comparison_plan.json').read_text())
        summary = pd.DataFrame([{'detector':'x', 'eligible_for_further_development': True}])
        probes = pd.DataFrame([{'detector':'x','scenario':'clean','strategy':'static',
            'probe':p,'additional_probe_fraction':1.0} for p in ['broad_above','broad_below']])
        static = pd.DataFrame([{'detector':'x','full_development_alarm_fraction':0.0}])
        result = screen_detectors(summary, probes, static, comparison, {})
        self.assertFalse(result.iloc[0]['baseline_gate_pass'])

if __name__ == '__main__':
    unittest.main()
