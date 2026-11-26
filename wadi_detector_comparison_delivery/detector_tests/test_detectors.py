from copy import deepcopy
import contextlib
import io
import json
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from bounded_detectors import FixedDetector, detector_features
from run_detector_comparison import fit_data, evaluate, screen_detectors, feature_reference, run, sha

GRID = json.loads(Path(__file__).resolve().parents[2].joinpath(
    'wadi_feasibility_delivery/candidate_plan.json').read_text()) if Path(__file__).resolve().parents[2].joinpath(
    'wadi_feasibility_delivery/candidate_plan.json').exists() else json.loads(
    Path(__file__).resolve().parents[1].joinpath('candidate_plan.json').read_text())
COMPARISON = json.loads(Path(__file__).resolve().parents[1].joinpath('detector_comparison_plan.json').read_text())


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.limit = threadpool_limits(limits=2)
        self.limit.__enter__()
        self.rng = np.random.default_rng(42)

    def tearDown(self):
        self.limit.__exit__(None, None, None)

    def matrix(self, n=180, c=3):
        return detector_features(self.rng.normal(size=(n*10+100, c)), np.arange(64, n*10+64, 10))

    def test_causal_feature_support_and_order(self):
        raw = np.arange(300, dtype=float).reshape(100, 3)
        x = detector_features(raw, np.array([64]))
        np.testing.assert_array_equal(x[0, 6:9], raw[64])
        np.testing.assert_array_equal(x[0, 12:15], raw[63])
        np.testing.assert_array_equal(x[0, 24:27], raw[59])
        raw[65:] += 10000
        np.testing.assert_array_equal(x, detector_features(raw, np.array([64])))
        with self.assertRaises(ValueError):
            detector_features(raw, np.array([63]))

    def test_temporal_neighbours_exclude_target_and_stay_frozen(self):
        x = self.matrix()
        model = FixedDetector('lagged_cross_ridge', 3).fit_initial(x)
        for target, neighbours in enumerate(model.neighbours):
            self.assertNotIn(target, neighbours)
        candidate = model.candidate(x[:120])
        for a, b in zip(model.neighbours, candidate.neighbours):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(model.residual_scale, candidate.residual_scale)

    def test_both_detectors_return_finite_scores_with_fixed_residual_floor(self):
        x = self.matrix()
        x[:, 2] = 0
        for name in COMPARISON['detectors']:
            model = FixedDetector(name, 3, initial_epochs=2, candidate_epochs=1).fit_initial(x)
            score = model.score_samples(x)
            self.assertEqual(score.shape, (len(x),))
            self.assertTrue(np.isfinite(score).all())
            self.assertTrue((model.residual_scale >= .01).all())
            with self.assertRaises(ValueError):
                model.score_samples(np.full((1, 27), np.nan))

    def test_candidate_does_not_modify_initial_detector(self):
        x = self.matrix()
        for name in COMPARISON['detectors']:
            model = FixedDetector(name, 3, initial_epochs=2, candidate_epochs=1).fit_initial(x)
            before = model.score_samples(x)
            candidate = model.candidate(x[:120] + .2)
            np.testing.assert_array_equal(before, model.score_samples(x))
            self.assertIsNot(model, candidate)
            np.testing.assert_array_equal(model.residual_scale, candidate.residual_scale)
            if name == 'small_autoencoder':
                np.testing.assert_array_equal(model.feature_scale, candidate.feature_scale)
                self.assertEqual(candidate.network.t_, model.network.t_ + 120)

    def test_seed_reproducibility_and_pickle_roundtrip(self):
        x = self.matrix()
        for name in COMPARISON['detectors']:
            a = FixedDetector(name, 3, initial_epochs=2, candidate_epochs=1).fit_initial(x)
            b = FixedDetector(name, 3, initial_epochs=2, candidate_epochs=1).fit_initial(x)
            np.testing.assert_array_equal(a.score_samples(x), b.score_samples(x))
            np.testing.assert_array_equal(a.score_samples(x), pickle.loads(pickle.dumps(a)).score_samples(x))

    def test_equal_fitting_budgets_and_no_calibration_rows_in_fit(self):
        x, historical = self.matrix(300), self.matrix(500)
        fit, calibration = np.arange(200), np.arange(220, 280)
        for strategy in ('recent_only', 'historical_replay_50'):
            data, h, r = fit_data(strategy, x, fit, historical)
            self.assertEqual(len(data), 200)
            self.assertFalse(set(r).intersection(calibration))
            if strategy == 'historical_replay_50':
                self.assertEqual(len(h), 100)
                self.assertEqual(len(r), 100)

    def test_future_values_do_not_change_fitted_candidates(self):
        x = self.matrix(300)
        altered = x.copy()
        altered[200:] += 100
        for name in COMPARISON['detectors']:
            initial = FixedDetector(name, 3, initial_epochs=2, candidate_epochs=1).fit_initial(x[:100])
            a = initial.candidate(x[100:200])
            b = initial.candidate(altered[100:200])
            np.testing.assert_array_equal(a.score_samples(x), b.score_samples(x))

    def test_reference_inputs_are_separate_and_include_both_directions(self):
        n = 7200
        frame = pd.DataFrame({'x': np.ones(n), 'y': np.ones(n)*2, 'state': np.zeros(n)})
        params = pd.DataFrame({'channel': ['x','y','state'], 'median': 0, 'scale': 1,
                              'training_min': 0, 'training_max': [3,4,0]}).set_index('channel')
        normal, control = feature_reference(frame, ['x','y','state'], ['x','y'], params)
        self.assertEqual(normal.shape, (2,18))
        self.assertEqual(control.shape, (4,18))
        self.assertTrue((control[0,4:6] > normal[0,4:6]).all())
        self.assertTrue((control[1,4:6] < normal[0,4:6]).all())

    def test_baseline_gate_cannot_pass_from_broad_probes_alone(self):
        summary = pd.DataFrame({'detector': ['x'], 'eligible_for_further_development': [True]})
        probes = pd.DataFrame({'detector': ['x']*6, 'scenario': ['clean']*6, 'strategy': ['static']*6,
            'probe': GRID['probes'], 'additional_probe_fraction': [0,0,0,0,1,1]})
        static = pd.DataFrame({'detector': ['x'], 'full_development_alarm_fraction': [.01]})
        result = screen_detectors(summary, probes, static, COMPARISON, GRID)
        self.assertFalse(result.iloc[0]['proceed_to_governed_development'])

    def test_full_small_grid_saves_all_conditions_and_real_candidates(self):
        values = self.rng.normal(size=(5000,3))
        frame = pd.DataFrame(values, columns=['x','y','z'])
        frame['timestamp'] = pd.date_range('2017-01-01', periods=len(frame), freq='s')
        params = pd.DataFrame({'channel': ['x','y','z'], 'median': 0, 'scale': 1,
                              'training_min': -3, 'training_max': 3}).set_index('channel')
        history = self.matrix(500)
        grid = {**GRID, 'scopes': ['six_channels'], 'directions': [1],
            'amplitudes_training_range': [.25], 'six_channels': ['x'], 'single_probe_channel': 'y',
            'development_hours_used': 5000//3600 + 1,
            'change_start_hour': 0, 'fit_decision_hour': 1,
            'evaluation_end_hour': 5000/3600, 'probe_start_hour': 1,
            'probe_end_hour': 5000/3600}
        # evaluate() uses a slice, allowing a shorter synthetic development source.
        for name in COMPARISON['detectors']:
            model = FixedDetector(name, 3, initial_epochs=2, candidate_epochs=1).fit_initial(history[:200])
            threshold = float(np.quantile(-model.score_samples(history[200:300]), .99, method='higher'))
            with tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary)
                with contextlib.redirect_stdout(io.StringIO()):
                    summary, probes = evaluate(name, model, threshold, grid, COMPARISON, frame,
                        ['x','y','z'], ['x','y','z'], params, history, np.arange(len(history))*10+64,
                        history[:24], history[24:72], output)
                self.assertEqual(len(summary), 6)
                self.assertEqual(len(probes), 36)
                self.assertEqual(len(list(output.glob('*/*.bin'))), 4)
                for path in output.glob('*/*_training.json'):
                    record = json.loads(path.read_text())
                    self.assertLess(max(record['recent_fit_end_rows']), min(record['calibration_end_rows'])-64)
                    self.assertFalse(record['reference_used_for_training'])

    def test_complete_project_runner_without_final_test_files(self):
        channels = [f'C{i}' for i in range(123)]
        numeric = channels[:69]
        grid = {**GRID, 'scopes': ['six_channels'], 'directions': [1],
            'amplitudes_training_range': [.25], 'six_channels': numeric[:6],
            'single_probe_channel': numeric[2], 'development_hours_used': 2,
            'change_start_hour': 0, 'fit_decision_hour': 1,
            'evaluation_end_hour': 2, 'probe_start_hour': 1, 'probe_end_hour': 2}
        comparison = {**COMPARISON, 'initial_fit_windows_maximum': 200,
                      'initial_autoencoder_epochs': 2, 'candidate_autoencoder_epochs': 1}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def path(name):
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                return p
            grid_path = path('governance_delivery/candidate_plan.json')
            grid_path.write_text(json.dumps(grid))
            comparison_path = path('detector_comparison_plan.json')
            comparison_path.write_text(json.dumps(comparison))
            for name, n, date in [('detector_fit', 10000, '2017-01-01'),
                    ('calibration', 2000, '2017-01-02'), ('protected_reference', 7200, '2017-01-03'),
                    ('development', 7200, '2017-01-04')]:
                frame = pd.DataFrame(self.rng.normal(size=(n,123)), columns=channels)
                frame['timestamp'] = pd.date_range(date, periods=n, freq='s')
                frame = pd.concat([frame, pd.DataFrame(False, index=frame.index,
                    columns=['missing__'+c for c in channels])], axis=1)
                frame.to_parquet(path(f'data/processed/wadi/partitioned_scaled_v2/{name}.parquet'))
            pd.DataFrame({'channel': channels, 'median': 0, 'scale': 1,
                          'training_min': -3, 'training_max': 3}).to_csv(path(
                'configs/wadi/scaling_v2/scaler_parameters.csv'), index=False)
            pd.DataFrame({'channel': channels, 'provisional_role': ['numeric_candidate']*69 +
                ['state_candidate']*54}).to_csv(path('configs/wadi/channel_types_provisional.csv'), index=False)
            path('outputs/integration/wadi_candidate_feasibility_v1/provenance.json').write_text(json.dumps({
                'status': 'completed', 'plan_sha256': sha(grid_path),
                'inputs_sha256': {'governance_delivery/candidate_plan.json': sha(grid_path)}}))
            for name in ('summary.csv','probe_sensitivity.csv'):
                path('outputs/integration/wadi_candidate_feasibility_v1/'+name).write_text('prior_if_result\n0\n')
            with contextlib.redirect_stdout(io.StringIO()):
                run(root, comparison_path)
            output = root / 'outputs/integration/wadi_detector_comparison_v1'
            self.assertEqual(len(pd.read_csv(output/'all_conditions.csv')), 12)
            self.assertEqual(len(pd.read_csv(output/'all_probes.csv')), 72)
            provenance = json.loads((output/'provenance.json').read_text())
            self.assertEqual(provenance['status'], 'completed')
            self.assertFalse(provenance['final_tests_read'])
            self.assertFalse(provenance['admission_or_promotion_executed'])
            self.assertEqual(len(pd.read_csv(output/'screening_decision.csv')), 2)
            self.assertEqual((output/'condition_grid.json').read_bytes(), grid_path.read_bytes())
            with self.assertRaisesRegex(ValueError, 'already exists'):
                run(root, comparison_path)


if __name__ == '__main__':
    unittest.main()
