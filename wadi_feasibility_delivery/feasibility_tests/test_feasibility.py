import contextlib
import io
import json
import inspect
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest

from run_candidate_feasibility import (scenario_grid, shifted, build_probe, split_recent,
    evenly_spaced, fit_candidate, guards, paired_probe_metrics, utility_metrics, execute, run, sha)
from adaptation_governance.windows import window_features

PLAN = json.loads(Path(__file__).resolve().parents[1].joinpath('candidate_plan.json').read_text())


class FeasibilityTests(unittest.TestCase):
    def test_complete_fixed_grid(self):
        grid = scenario_grid(PLAN)
        self.assertEqual(len(grid), 13)
        self.assertEqual(len({row[0] for row in grid}), 13)
        self.assertEqual(grid[0][0], 'clean')
        self.assertEqual(len(PLAN['probes']), 6)

    def test_shift_is_causal_and_does_not_modify_source(self):
        values = np.ones((10, 3))
        result = shifted(values, [1], np.array([1, 2, 3]), 5, -1, .25)
        np.testing.assert_array_equal(values, 1)
        np.testing.assert_array_equal(result[:5], 1)
        np.testing.assert_array_equal(result[5:, 1], .5)
        np.testing.assert_array_equal(result[:, [0, 2]], 1)

    def test_all_probe_constructions_are_causal_and_keep_untargeted_values(self):
        values = np.ones((10, 3))
        scopes = {'six_channels': [0], 'variable_numeric_channels': [0, 1]}
        for name in PLAN['probes']:
            result = build_probe(values, 5, name, scopes, np.zeros(3), np.ones(3) * 2,
                                 np.ones(3) * 2, 0)
            np.testing.assert_array_equal(result[:5], values[:5])
            np.testing.assert_array_equal(result[:, 2], values[:, 2])
        np.testing.assert_array_equal(values, 1)

    def test_recent_fit_calibration_disjoint_and_before_decision(self):
        ends = np.arange(64, 43200, 10)
        fit, calibration, purged = split_recent(ends, 28800, 14400, 60)
        self.assertGreaterEqual(ends[fit].min() - 64, 14400)
        self.assertLessEqual(ends[calibration].max(), 28740)
        self.assertLess(ends[fit].max(), ends[calibration].min() - 64)
        self.assertGreater(len(purged), 0)

    def test_historical_sampler_is_unique_and_covers_pool(self):
        ids = evenly_spaced(1000, 100)
        self.assertEqual(len(np.unique(ids)), 100)
        self.assertEqual(ids[0], 0)
        self.assertEqual(ids[-1], 999)
        with self.assertRaises(ValueError):
            evenly_spaced(20, 100)

    def test_mixed_fit_exactly_matches_declared_budget_and_calibration(self):
        rng = np.random.default_rng(42)
        historical = rng.normal(size=(1000, 4))
        recent = rng.normal(size=(500, 4))
        fit, calibration = np.arange(300), np.arange(350, 450)
        plan = {**PLAN, 'trees': 10}
        for strategy in ('recent_only', 'historical_replay_50'):
            model, threshold, h, r = fit_candidate(strategy, recent, fit, calibration, historical, plan)
            self.assertEqual(len(h) + len(r), len(fit))
            self.assertFalse(set(r).intersection(calibration))
            data = np.vstack([historical[h], recent[r]]) if len(h) else recent[r]
            oracle = IsolationForest(n_estimators=10, max_samples=256, random_state=42, n_jobs=2)
            oracle.fit(data)
            np.testing.assert_array_equal(model.score_samples(recent), oracle.score_samples(recent))
            self.assertEqual(threshold, float(np.quantile(-oracle.score_samples(recent[calibration]),
                                                         .99, method='higher')))
            if strategy == 'historical_replay_50':
                self.assertEqual(len(h), 150)
                self.assertEqual(len(r), 150)
                self.assertEqual(r[0], fit[0])
                self.assertEqual(r[-1], fit[-1])

    def test_future_features_do_not_affect_candidate(self):
        rng = np.random.default_rng(42)
        matrix = rng.normal(size=(500, 4))
        altered = matrix.copy()
        altered[450:] += 100
        historical = rng.normal(size=(1000, 4))
        for strategy in ('recent_only', 'historical_replay_50'):
            a, ta, _, _ = fit_candidate(strategy, matrix, np.arange(300), np.arange(350, 450),
                                       historical, {**PLAN, 'trees': 10})
            b, tb, _, _ = fit_candidate(strategy, altered, np.arange(300), np.arange(350, 450),
                                       historical, {**PLAN, 'trees': 10})
            self.assertEqual(ta, tb)
            np.testing.assert_array_equal(a.score_samples(matrix), b.score_samples(matrix))

    def test_weak_probe_is_inconclusive(self):
        zero = np.zeros(20, bool)
        result = paired_probe_metrics(zero, zero, zero, zero, 10)
        self.assertFalse(result['assessable'])
        self.assertIsNone(result['paired_retention'])

    def test_probe_retention_does_not_credit_existing_alarms(self):
        static = np.ones(20, bool)
        zero = np.zeros(20, bool)
        result = paired_probe_metrics(static, static, static, zero, 10)
        self.assertTrue(result['assessable'])
        self.assertEqual(result['paired_retention'], 0)

    def test_reduced_alarms_without_static_change_burden_fail_utility(self):
        self.assertFalse(utility_metrics(.005, .005, 0, 0, PLAN)['utility_pass'])
        self.assertTrue(utility_metrics(.2, .005, .01, .005, PLAN)['utility_pass'])
        self.assertFalse(utility_metrics(.2, .005, .02, .05, PLAN)['utility_pass'])

    def test_guards_remain_fixed(self):
        initial = {'normal_alarm_fraction': 0, 'control_alarm_fraction': 14 / 48}
        result = guards(.58, .58, {'normal_alarm_fraction': 1 / 24,
                                   'control_alarm_fraction': 0}, initial, PLAN)
        self.assertTrue(result['threshold_bound_pass'])
        self.assertFalse(result['normal_reference_pass'])
        self.assertFalse(result['numerical_control_pass'])
        self.assertFalse(guards(.8, .58, initial, initial, PLAN)['threshold_bound_pass'])

    def test_complete_reduced_grid_saves_all_pairs_and_training(self):
        rng = np.random.default_rng(42)
        values = rng.normal(size=(5000, 2))
        frame = pd.DataFrame(values, columns=['x', 'y'])
        frame['timestamp'] = pd.date_range('2017-01-01', periods=len(frame), freq='s')
        frame['missing__x'], frame['missing__y'] = False, False
        history = rng.normal(size=(1000, 8))
        model = IsolationForest(n_estimators=10, random_state=42).fit(history[:300])
        threshold = float(np.quantile(-model.score_samples(history[:300]), .99, method='higher'))
        params = pd.DataFrame({'channel': ['x', 'y'], 'median': 0, 'scale': 1,
                              'training_min': -3, 'training_max': 3}).set_index('channel')
        plan = {**PLAN, 'trees': 10, 'scopes': ['six_channels'], 'directions': [1],
            'amplitudes_training_range': [.25], 'six_channels': ['x'],
            'single_probe_channel': 'y', 'change_start_hour': 0,
            'fit_decision_hour': 1, 'evaluation_end_hour': 5000 / 3600,
            'probe_start_hour': 4500 / 3600, 'probe_end_hour': 5000 / 3600}
        original = frame.copy()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with contextlib.redirect_stdout(io.StringIO()):
                summary = execute(plan, frame, ['x', 'y'], params, {'x', 'y'}, history,
                    [str(i) for i in range(len(history))], model, threshold,
                    history[:24], history[24:72], output)
            self.assertEqual(len(summary), 6)
            probes = pd.read_csv(output / 'probe_sensitivity.csv')
            self.assertEqual(len(probes), 2 * 3 * 6)
            self.assertEqual(len(list(output.glob('*/*_training.json'))), 4)
            self.assertEqual(len(list(output.glob('*/*.bin'))), 4)
            for path in output.glob('*/*_training.json'):
                record = json.loads(path.read_text())
                self.assertLess(max(record['recent_fit_end_rows']), min(record['calibration_end_rows']) - 64)
                self.assertLessEqual(max(record['calibration_end_rows']), 3540)
                self.assertFalse(record['reference_used_for_fitting'])
            pd.testing.assert_frame_equal(frame, original)

    def test_project_runner_uses_existing_provenance_and_saves_completed_grid(self):
        rng = np.random.default_rng(42)
        channels = [f'C{i}' for i in range(123)]
        def make_frame(n, date):
            result = pd.DataFrame(rng.normal(size=(n, 123)), columns=channels)
            result['timestamp'] = pd.date_range(date, periods=n, freq='s')
            return pd.concat([result, pd.DataFrame(False, index=result.index,
                columns=['missing__' + c for c in channels])], axis=1)
        frame = make_frame(43200, '2017-01-02')
        history = make_frame(10000, '2017-01-01')
        starts = np.arange(0, len(history) - 59, 10)
        hist_features = window_features(history[channels], starts + 59)
        baseline = IsolationForest(n_estimators=10, random_state=42).fit(hist_features[:200])
        threshold = float(np.quantile(-baseline.score_samples(hist_features[:200]), .99, method='higher'))
        ends = np.arange(64, len(frame), 10)
        scores = -baseline.score_samples(window_features(frame[channels], ends))
        plan = {**PLAN, 'trees': 10, 'scopes': ['six_channels'], 'directions': [1],
                'amplitudes_training_range': [.25], 'six_channels': channels[:6],
                'single_probe_channel': channels[2]}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def target(name):
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                return p
            development = target('data/processed/wadi/partitioned_scaled_v2/development.parquet')
            frame.to_parquet(development)
            history.to_parquet(target('data/processed/wadi/partitioned_scaled_v2/detector_fit.parquet'))
            pd.DataFrame({'start_row_inclusive': starts, 'stop_row_exclusive': starts + 60,
                          'window_id': np.arange(len(starts))}).to_parquet(target(
                'data/processed/wadi/pilot_window_indices/detector_fit.parquet'))
            pd.DataFrame({'channel': channels, 'median': 0, 'scale': 1,
                          'training_min': -3, 'training_max': 3}).to_csv(target(
                'configs/wadi/scaling_v2/scaler_parameters.csv'), index=False)
            pd.DataFrame({'channel': channels, 'provisional_role': 'numeric_candidate'}).to_csv(target(
                'configs/wadi/channel_types_provisional.csv'), index=False)
            joblib.dump(baseline, target('outputs/pilots/wadi_static_iforest_v2/model.joblib'))
            target('outputs/pilots/wadi_static_iforest_v2/configuration.json').write_text(json.dumps({
                'threshold': threshold, 'feature_names': [f'{s}__{c}' for s in
                    ('mean', 'std', 'last', 'net_change') for c in channels]}))
            np.savez_compressed(target('outputs/integration/wadi_model_retraining_v1/reference_features.npz'),
                                 normal=hist_features[:24], controls=hist_features[24:72])
            target('outputs/integration/wadi_model_retraining_v1/provenance.json').write_text(json.dumps({
                'context_reproduction_passed': True, 'aligned_static_reproduction_passed': True,
                'inputs_sha256': {str(development.relative_to(root)): sha(development)}}))
            pd.DataFrame({'time': ends, 'score': scores, 'alarm': scores > threshold}).to_parquet(target(
                'outputs/integration/wadi_model_retraining_v1/static/predictions.parquet'))
            plan_path = target('candidate_plan.json')
            plan_path.write_text(json.dumps(plan))
            with contextlib.redirect_stdout(io.StringIO()):
                run(root, plan_path)
            output = root / 'outputs/integration/wadi_candidate_feasibility_v1'
            result = json.loads((output / 'provenance.json').read_text())
            self.assertEqual(result['status'], 'completed')
            self.assertTrue(result['prior_static_prefix_reproduced'])
            self.assertFalse(result['final_tests_read'])
            self.assertEqual(len(pd.read_csv(output / 'summary.csv')), 6)
            self.assertEqual((output / 'plan.json').read_bytes(), plan_path.read_bytes())
            with self.assertRaisesRegex(ValueError, 'already exists'):
                run(root, plan_path)


if __name__ == '__main__':
    unittest.main()
