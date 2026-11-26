import json
import contextlib
import io
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest

from adaptation_governance.engine import Admission, Config, Observation, Reference, Snapshot
from run_wadi_retraining import (POLICIES, ReplayScorer, references_from_frame, replay, run, sha)
from adaptation_governance.windows import window_features
import inspect
from wadi_context_bridge import numeric_scores, state_scores, reproduce_context


class LagIdentity:
    def predict(self, inputs):
        return inputs[:, 0]


class RetrainingTests(unittest.TestCase):
    def fixture(self, n=650):
        rng = np.random.default_rng(4)
        matrix = rng.normal(size=(n, 4))
        model = IsolationForest(n_estimators=10, random_state=42).fit(matrix[:200])
        threshold = float(np.quantile(-model.score_samples(matrix[:200]), .99, method='higher'))
        initial = Snapshot(pickle.dumps(model, protocol=5), threshold)
        observations = [Observation(str(i), i * 10, i * 10 + 64, tuple(x))
                        for i, x in enumerate(matrix)]
        references = (Reference(tuple(matrix[0]), False),
                      Reference(tuple(np.ones(4) * 20), True))
        return matrix, initial, observations, references

    def test_all_four_policies_retrain_and_log_causal_data(self):
        matrix, initial, observations, refs = self.fixture()
        scorer = ReplayScorer(np.vstack([matrix, np.ones(4) * 20]))
        config = Config(min_training_windows=200, history_ticks=3000,
                        max_training_windows=300, cooldown_ticks=0,
                        max_step_log_threshold=10, max_anchor_log_threshold=10,
                        minimum_control_recall=0, max_control_recall_loss=1,
                        shadow_ticks=500, probation_ticks=500,
                        min_shadow_windows=30, min_probation_windows=30)
        admissions = [Admission('admit') for _ in observations]
        with tempfile.TemporaryDirectory() as temporary:
            attempts = {}
            for policy in POLICIES:
                folder = Path(temporary) / policy
                result, summary = replay(policy, initial, observations, admissions,
                    scorer, refs, folder, config, update_seconds=2500, trees=10)
                self.assertEqual(len(result), len(observations))
                logs = [json.loads(line) for line in
                        (folder / 'candidates/training.jsonl').read_text().splitlines()]
                attempts[policy] = len(logs)
                used = set()
                for log in logs:
                    self.assertEqual(log['status'], 'fitted')
                    self.assertLessEqual(log['training_last_end'], log['decision_time'] - 60)
                    self.assertFalse(used.intersection(log['training_ids']))
                    used.update(log['training_ids'])
                    fit = [observations[int(i)] for i in log['fit_ids']]
                    holdout = [observations[int(i)] for i in log['calibration_ids']]
                    self.assertLess(max(o.end for o in fit), min(o.start for o in holdout))
                if policy == 'static':
                    np.testing.assert_allclose(result['score'], -pickle.loads(initial.artifact).score_samples(matrix))
                    self.assertEqual(summary['applied_updates'], 0)
                else:
                    self.assertGreater(summary['fitted_candidates'], 0)
            self.assertEqual(attempts['unconditional_retrain'], attempts['admission_only_retrain'])

    def test_unavailable_admission_blocks_training_only_when_required(self):
        matrix, initial, observations, refs = self.fixture(n=330)
        scorer = ReplayScorer(np.vstack([matrix, np.ones(4) * 20]))
        admissions = [Admission('admit', False) for _ in observations]
        with tempfile.TemporaryDirectory() as temporary:
            for policy, expected in [('admission_only_retrain', 0), ('unconditional_retrain', 1)]:
                _, summary = replay(policy, initial, observations, admissions, scorer,
                    refs, Path(temporary) / policy, update_seconds=2500, trees=10)
                self.assertEqual(summary['fit_attempts'], expected)

    def test_future_changes_do_not_change_earlier_predictions_or_training(self):
        matrix, initial, observations, refs = self.fixture(n=650)
        changed = matrix.copy()
        changed[400:] += 50
        alternative = [Observation(str(i), i * 10, i * 10 + 64, tuple(x))
                       for i, x in enumerate(changed)]
        admissions = [Admission('admit') for _ in observations]
        with tempfile.TemporaryDirectory() as temporary:
            for policy in POLICIES:
                outputs, records = [], []
                for label, values, obs in [('a', matrix, observations), ('b', changed, alternative)]:
                    folder = Path(temporary) / (policy + label)
                    result, _ = replay(policy, initial, obs, admissions,
                        ReplayScorer(np.vstack([values, np.ones(4) * 20])), refs,
                        folder, update_seconds=2500, trees=10)
                    outputs.append(result.iloc[:400].reset_index(drop=True))
                    logs = [json.loads(s) for s in (folder / 'candidates/training.jsonl').read_text().splitlines()]
                    records.append([(r['training_ids'], r.get('candidate_digest')) for r in logs
                                    if r['decision_time'] < observations[400].end])
                pd.testing.assert_frame_equal(*outputs)
                self.assertEqual(*records)

    def test_duplicate_feature_cache_is_safe(self):
        _, initial, _, _ = self.fixture()
        x = np.zeros((3, 4))
        score = ReplayScorer(x)
        self.assertEqual(score(initial, tuple(x[0])), score(initial, tuple(x[2])))

    def test_source_support_includes_context_lags(self):
        _, _, observations, _ = self.fixture(n=3)
        self.assertEqual(observations[0].end - observations[0].start, 64)

    def test_control_construction_keeps_both_directions_and_source_unchanged(self):
        frame = pd.DataFrame({'a': np.ones(7200), 'b': np.ones(7200) * 9})
        original = frame.copy()
        parameters = pd.DataFrame({'channel': ['a', 'b'], 'median': [0, 0],
            'scale': [1, 1], 'training_min': [0, 0], 'training_max': [2, 20]}).set_index('channel')
        refs, normal, controls, meta = references_from_frame(frame, ['a', 'b'], parameters, {'a'})
        pd.testing.assert_frame_equal(frame, original)
        self.assertEqual(meta['direction'].tolist(), ['above', 'below', 'above', 'below'])
        self.assertEqual(len(refs), 6)
        self.assertTrue((controls[:, [1, 5]] == 9).all())  # mean/last unchanged state-like channel
        self.assertEqual(controls[0, 0], 4)
        self.assertEqual(controls[1, 0], -2)

    def test_complete_project_runner_with_actual_refitting_and_no_test_files(self):
        rng = np.random.default_rng(42)
        channels = [f'C{i}' for i in range(123)]
        values = rng.normal(size=(16000, 123))
        values[:, -1] = 1
        frame = pd.DataFrame(values, columns=channels)
        frame['timestamp'] = pd.date_range('2017-10-05', periods=len(frame), freq='s')
        frame = pd.concat([frame, pd.DataFrame(False, index=frame.index,
                               columns=['missing__' + c for c in channels])], axis=1)
        ends = np.arange(64, len(frame), 10)
        features = window_features(values, ends)
        model = IsolationForest(n_estimators=10, random_state=42).fit(features[:200])
        scores = -model.score_samples(features)
        threshold = float(np.quantile(scores[:200], .99, method='higher'))
        config = {'supported_channels': ['C0'], 'neighbour_sets': {'C0': ['C1']},
                  'admit_threshold': .95, 'reject_threshold': .995}
        artifact = {'models': {'C0': LagIdentity()},
                    'residual_references': {'C0': np.linspace(0, 5, 100)},
                    'neighbour_sets': {'C0': ['C1']}}
        states = {'C122': {'states': [1], 'transitions': [(1, 1)]}}
        timestamps = frame['timestamp'].iloc[ends].to_numpy()
        mismatch_t, available_t, decision_t = numeric_scores(frame, artifact, config)
        mismatch_c, available_c, decision_c = numeric_scores(frame, artifact, config, True)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def target(name):
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                return p
            source = target('data/processed/wadi/partitioned_scaled_v2/development.parquet')
            frame.to_parquet(source)
            frame[['timestamp', 'C122', 'missing__C122']].to_parquet(target(
                'data/processed/wadi/partitioned_filled/development.parquet'))
            reference = frame.iloc[:7200].copy()
            reference['timestamp'] = pd.date_range('2017-10-04', periods=len(reference), freq='s')
            reference.to_parquet(target('data/processed/wadi/partitioned_scaled_v2/protected_reference.parquet'))
            pd.DataFrame({'channel': channels, 'median': 0, 'scale': 1,
                          'training_min': -3, 'training_max': 3}).to_csv(
                target('configs/wadi/scaling_v2/scaler_parameters.csv'), index=False)
            pd.DataFrame({'channel': channels, 'provisional_role':
                          ['numeric_candidate'] * 122 + ['state_candidate']}).to_csv(
                target('configs/wadi/channel_types_provisional.csv'), index=False)
            for name, mismatch, available, decision, column in [
                ('wadi_temporal_checker_v3', mismatch_t, available_t, decision_t, 'temporal_mismatch'),
                ('wadi_cross_channel_checker_v2', mismatch_c, available_c, decision_c, 'cross_channel_mismatch')]:
                joblib.dump(artifact, target(f'outputs/pilots/{name}/checker.joblib'))
                target(f'outputs/pilots/{name}/configuration.json').write_text(json.dumps(config))
                pd.DataFrame({'timestamp': timestamps, column: mismatch,
                    'evidence_available': available, 'pilot_decision': decision}).to_parquet(
                    target(f'outputs/pilots/{name}/development_scores.parquet'))
            joblib.dump(states, target('outputs/pilots/wadi_state_checker_v1/state_checker.joblib'))
            pd.DataFrame({'timestamp': timestamps, 'unseen_state_samples': 0,
                'unseen_transition_samples': 0, 'unavailable_evidence_samples': 0,
                'provisional_quarantine': False}).to_parquet(target(
                'outputs/pilots/wadi_state_checker_v1/development_scores.parquet'))
            decision = np.select([(decision_t == 'reject') | (decision_c == 'reject'),
                (decision_t == 'admit') & (decision_c == 'admit')], ['reject', 'admit'],
                default='quarantine')
            pd.DataFrame({'timestamp': timestamps, 'combined_decision': decision}).to_parquet(
                target('outputs/pilots/wadi_combined_context_v1/development_decisions.parquet'))
            joblib.dump(model, target('outputs/pilots/wadi_static_iforest_v2/model.joblib'))
            target('outputs/pilots/wadi_static_iforest_v2/configuration.json').write_text(
                json.dumps({'threshold': threshold}))
            pd.DataFrame({'timestamp': timestamps, 'policy': 'static', 'score': scores}).to_parquet(
                target('outputs/pilots/wadi_threshold_adaptation_v2/predictions.parquet'))
            target('outputs/integration/wadi_baseline_equivalence_v1/verification.json').write_text(
                json.dumps({'status': 'passed', 'inputs_sha256': {str(source.relative_to(root)): sha(source)},
                            'shared_features_sha256': sha(inspect.getfile(window_features))}))
            with contextlib.redirect_stdout(io.StringIO()):
                run(root)
            output = root / 'outputs/integration/wadi_model_retraining_v1'
            summary = pd.read_csv(output / 'summary.csv').set_index('policy')
            self.assertEqual(summary.loc['unconditional_retrain', 'fit_attempts'], 1)
            self.assertEqual(summary.loc['admission_only_retrain', 'fit_attempts'], 1)
            self.assertEqual(summary.loc['full_lifecycle', 'fit_attempts'], 1)
            self.assertTrue((output / 'full_lifecycle/lifecycle/events.jsonl').exists())
            self.assertFalse(json.loads((output / 'provenance.json').read_text())['final_tests_read'])
            with self.assertRaisesRegex(ValueError, 'already exists'):
                run(root)


class ContextTests(unittest.TestCase):
    def frame(self):
        n = 200
        return pd.DataFrame({'timestamp': pd.date_range('2017-01-01', periods=n, freq='s'),
                             'x': np.ones(n), 'y': np.ones(n),
                             'missing__x': np.zeros(n, bool), 'missing__y': np.zeros(n, bool)})

    def config(self):
        return {'supported_channels': ['x'], 'neighbour_sets': {'x': ['y']},
                'admit_threshold': .6, 'reject_threshold': .9}

    def artifact(self):
        return {'models': {'x': LagIdentity()}, 'residual_references': {'x': np.zeros(10)},
                'neighbour_sets': {'x': ['y']}}

    def test_midpoint_ties_and_missing_lag_coverage(self):
        frame = self.frame()
        for cross in (False, True):
            mismatch, available, decision = numeric_scores(frame, self.artifact(), self.config(), cross)
            np.testing.assert_array_equal(mismatch, .5)
            self.assertTrue(available.all())
            self.assertTrue((decision == 'admit').all())
        frame.loc[0, 'missing__x'] = True
        _, available, _ = numeric_scores(frame, self.artifact(), self.config())
        self.assertFalse(available[0])

    def test_cross_neighbour_current_and_previous_missingness(self):
        frame = self.frame()
        frame.loc[4, 'missing__y'] = True
        _, available, decision = numeric_scores(frame, self.artifact(), self.config(), True)
        self.assertFalse(available[0])
        self.assertEqual(decision[0], 'quarantine')

    def test_categorical_unseen_transition_and_missingness(self):
        frame = self.frame()
        frame.loc[30, 'x'] = 2
        frame.loc[31, 'missing__x'] = True
        a, b, c = state_scores(frame, {'x': {'states': [1], 'transitions': [(1, 1)]}})
        self.assertEqual(a[0], 1)
        self.assertGreater(b[0], 0)
        self.assertGreater(c[0], 0)

    def test_context_reproduces_and_rejects_timestamp_misalignment(self):
        frame = self.frame()
        artifact, config = self.artifact(), self.config()
        timestamps = frame['timestamp'].iloc[64::10].to_numpy()
        t = pd.DataFrame({'timestamp': timestamps, 'temporal_mismatch': .5,
                          'evidence_available': True, 'pilot_decision': 'admit'})
        c = t.rename(columns={'temporal_mismatch': 'cross_channel_mismatch'})
        s = pd.DataFrame({'timestamp': timestamps, 'unseen_state_samples': 0,
                          'unseen_transition_samples': 0, 'unavailable_evidence_samples': 0,
                          'provisional_quarantine': False})
        combined = pd.DataFrame({'timestamp': timestamps, 'combined_decision': 'admit'})
        states = {'x': {'states': [1], 'transitions': [(1, 1)]}}
        result = reproduce_context(frame, frame, artifact, config, artifact, config,
                                   states, t, c, s, combined)
        self.assertTrue((result['decision'] == 'admit').all())
        combined.loc[0, 'timestamp'] += pd.Timedelta(seconds=1)
        with self.assertRaisesRegex(ValueError, 'alignment'):
            reproduce_context(frame, frame, artifact, config, artifact, config,
                              states, t, c, s, combined)


if __name__ == '__main__':
    unittest.main()
