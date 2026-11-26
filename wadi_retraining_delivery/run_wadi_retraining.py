"""First fitted-model WADI replay: unchanged development stream, four policies."""
from collections import Counter, deque
from dataclasses import asdict
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import pickle
import platform
import shutil
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
import sklearn

from adaptation_governance.engine import Admission, Config, Governance, Observation, Reference, Snapshot
from adaptation_governance.adapters import iforest_trainer
from adaptation_governance.windows import window_features
from wadi_context_bridge import reproduce_context


POLICIES = ('static', 'unconditional_retrain', 'admission_only_retrain', 'full_lifecycle')
UPDATE_SECONDS = 14400


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


class ReplayScorer:
    """Offline vectorization of row-independent scores; never passed to trainer.

    Future rows are scored in batches but only the current row is exposed by the
    governance callback. No future aggregates, fitting or threshold estimation.
    This optimization is for event-time replay, not a real-time latency measure.
    """
    def __init__(self, features):
        self.features = np.asarray(features, dtype=float)
        self.rows = {tuple(row): i for i, row in enumerate(self.features)}
        self.cache = {}

    def __call__(self, snapshot, features):
        key = hashlib.sha256(snapshot.artifact).hexdigest()
        if key not in self.cache:
            model = pickle.loads(snapshot.artifact)
            scores = -model.score_samples(self.features)
            require(np.isfinite(scores).all(), 'Nonfinite model scores')
            # Two generations suffice for active/parent/candidate with bounded cache.
            if len(self.cache) >= 4:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = scores
        return float(self.cache[key][self.rows[tuple(features)]])


class LoggedTrainer:
    def __init__(self, folder, scorer, references, trees=200):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True)
        self.train = iforest_trainer(seed=42, trees=trees)
        self.scorer, self.references = scorer, references
        self.records = []
        self.decision_time = None

    def metrics(self, snapshot):
        normals = [r for r in self.references if not r.expected_alarm]
        controls = [r for r in self.references if r.expected_alarm]
        return {
            'normal_reference_alarm_fraction': float(np.mean([
                self.scorer(snapshot, r.features) > snapshot.threshold for r in normals])),
            'numerical_control_alarm_fraction': float(np.mean([
                self.scorer(snapshot, r.features) > snapshot.threshold for r in controls])),
        }

    def __call__(self, parent, observations):
        number = len(self.records) + 1
        split = int(len(observations) * .8)
        calibration = observations[split:]
        boundary = min(o.start for o in calibration)
        fit = [o for o in observations[:split] if o.end < boundary]
        record = {'attempt': number, 'decision_time': self.decision_time,
                  'parent_digest': parent.digest,
                  'training_ids': [o.sample_id for o in observations],
                  'fit_ids': [o.sample_id for o in fit],
                  'calibration_ids': [o.sample_id for o in calibration],
                  'overlap_purged_ids': [o.sample_id for o in observations[:split]
                                         if o.end >= boundary],
                  'training_last_end': max(o.end for o in observations)}
        started = time.perf_counter()
        try:
            candidate = self.train(parent, observations)
            record.update(status='fitted', candidate_digest=candidate.digest,
                          candidate_threshold=candidate.threshold,
                          fit_wall_seconds=time.perf_counter() - started)
            # Save every fitted candidate, including subsequently rejected ones.
            (self.folder / f'candidate_{number}.bin').write_bytes(candidate.artifact)
            record['parent_reference'] = self.metrics(parent)
            record['candidate_reference'] = self.metrics(candidate)
            return candidate
        except Exception as error:
            record.update(status='error', error=repr(error))
            raise
        finally:
            self.records.append(record)

    def export(self):
        (self.folder / 'training.jsonl').write_text(''.join(
            json.dumps(r, allow_nan=False) + '\n' for r in self.records))


def replay(policy, initial, observations, admissions, scorer, references, folder,
           config=None, update_seconds=UPDATE_SECONDS, trees=200):
    """Matched proposal opportunities; lifecycle can defer actual fitting."""
    require(policy in POLICIES, 'Unknown policy')
    require(len(observations) == len(admissions) and len(observations) > 0,
            'Missing aligned admissions')
    require(all(b.end > a.end for a, b in zip(observations, observations[1:])),
            'Observations must be chronological')
    config = config or Config(min_training_windows=200, minimum_control_recall=.25)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    trainer = LoggedTrainer(folder / 'candidates', scorer, references, trees)
    engine = Governance(initial, scorer, references, config) if policy == 'full_lifecycle' else None
    active, version = initial, 0
    consumed, history = set(), deque()
    predictions, schedule = [], []
    next_due = observations[0].end + update_seconds
    for observation, admission in zip(observations, admissions):
        if engine:
            prediction = engine.observe(observation, admission)
        else:
            score = scorer(active, observation.features)
            effective = ('admit' if policy == 'unconditional_retrain' else
                         admission.decision if admission.evidence_available else 'quarantine')
            prediction = {'sample_id': observation.sample_id, 'time': observation.end,
                          'score': score, 'alarm': score > active.threshold,
                          'version_used': version, 'threshold_used': active.threshold,
                          'admission': effective, 'state_after': 'active'}
            if effective == 'admit':
                history.append(observation)
            cutoff = observation.end - config.training_guard_ticks
            while history and history[0].end <= cutoff - config.history_ticks:
                history.popleft()
            while len(history) > config.max_training_windows * 2:
                history.popleft()
        predictions.append(prediction)
        if observation.end >= next_due:
            trainer.decision_time = observation.end
            opportunity = {'time': observation.end, 'scheduled_at': next_due,
                           'policy': policy}
            next_due += update_seconds
            if engine:
                opportunity['entered_shadow'] = engine.propose(trainer)
                opportunity['state_after'] = engine.state.value
            elif policy == 'static':
                opportunity['action'] = 'static_no_update'
            else:
                training = tuple(o for o in history
                    if cutoff - config.history_ticks < o.end <= cutoff
                    and o.sample_id not in consumed)[-config.max_training_windows:]
                opportunity['training_windows'] = len(training)
                if len(training) < config.min_training_windows:
                    opportunity['action'] = 'insufficient_training'
                else:
                    consumed.update(o.sample_id for o in training)
                    history = deque(o for o in history if o.sample_id not in consumed)
                    try:
                        active = trainer(active, training)
                        version += 1
                        opportunity.update(action='deployed', version=version,
                                           threshold=active.threshold, digest=active.digest)
                    except Exception as error:
                        opportunity.update(action='fit_failed_parent_retained', error=repr(error))
            schedule.append(opportunity)
    trainer.export()
    pd.DataFrame(schedule).to_csv(folder / 'schedule.csv', index=False)
    result = pd.DataFrame(predictions)
    result.to_parquet(folder / 'predictions.parquet', index=False, compression='zstd')
    if engine:
        engine.export(folder / 'lifecycle')
        counts = Counter(e['event'] for e in engine.events)
        active = engine.active
        terminal_state = engine.state.value
        updates = counts['promoted']
    else:
        counts = Counter()
        terminal_state = 'active'
        updates = version
        (folder / 'final_model.bin').write_bytes(active.artifact)
    alarms = result['alarm'].to_numpy(bool)
    summary = {'policy': policy, 'windows': len(result), 'fit_attempts': len(trainer.records),
               'fitted_candidates': sum(r['status'] == 'fitted' for r in trainer.records),
               'applied_updates': updates, 'rollbacks': counts['rolled_back'],
               'probation_completed': counts['probation_completed'],
               'candidate_rejections': counts['candidate_rejected'],
               'terminal_state': terminal_state, 'alarm_windows': int(alarms.sum()),
               'alarm_fraction': float(alarms.mean()),
               'alarm_runs': int((alarms & ~np.r_[False, alarms[:-1]]).sum()),
               'final_threshold': active.threshold, 'final_digest': active.digest,
               **trainer.metrics(active)}
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return result, summary


def references_from_frame(frame, channels, parameters, numeric_channels):
    """Fixed hourly 60-second source windows; retain both numerical directions."""
    require(len(frame) >= 65, 'Reference too short')
    values = frame[channels].to_numpy(float)
    ends = np.arange(64, len(frame), 3600)
    normal = window_features(values, ends)
    js = [i for i, c in enumerate(channels) if c in numeric_channels and
          parameters.loc[c, 'training_max'] > parameters.loc[c, 'training_min']]
    require(len(js) > 0, 'No variable numeric control channels')
    p = parameters.loc[[channels[i] for i in js]]
    low = ((p['training_min'] - p['median']) / p['scale']).to_numpy(float)
    high = ((p['training_max'] - p['median']) / p['scale']).to_numpy(float)
    span = high - low
    rows, metadata = [], []
    for i, end in enumerate(ends):
        for direction in ('above', 'below'):
            block = values[end - 59:end + 1].copy()
            block[:, js] = (np.maximum(block[:, js], high) + span if direction == 'above'
                            else np.minimum(block[:, js], low) - span)
            rows.append(window_features(block, np.array([59]))[0])
            metadata.append({'reference_window': i, 'direction': direction,
                             'source_end_row': int(end), 'controlled_channels': len(js)})
    controls = np.asarray(rows)
    references = tuple([Reference(tuple(x), False) for x in normal] +
                       [Reference(tuple(x), True) for x in controls])
    return references, normal, controls, pd.DataFrame(metadata)


def run(root):
    started = time.perf_counter()
    pilots = root / 'outputs/pilots'
    base = root / 'data/processed/wadi'
    output = root / 'outputs/integration/wadi_model_retraining_v1'
    require(not output.exists(), f'Output already exists: {output}')
    inputs = []
    def path(relative):
        p = root / relative
        inputs.append(p)
        return p
    def read_json(relative):
        return json.loads(path(relative).read_text())
    gate = read_json('outputs/integration/wadi_baseline_equivalence_v1/verification.json')
    require(gate['status'] == 'passed', 'Baseline gate has not passed')
    for relative, expected in gate['inputs_sha256'].items():
        require(sha(path(relative)) == expected, f'Input changed since baseline gate: {relative}')
    feature_path = Path(inspect.getfile(window_features))
    require(sha(feature_path) == gate['shared_features_sha256'], 'Shared features changed since gate')
    params = pd.read_csv(path('configs/wadi/scaling_v2/scaler_parameters.csv')).set_index('channel')
    channels = params.index.tolist()
    require(len(channels) == 123 and len(set(channels)) == 123, 'Unexpected WADI schema')
    schema = pd.read_csv(path('configs/wadi/channel_types_provisional.csv'))
    numeric = set(schema.loc[schema['provisional_role'].eq('numeric_candidate'), 'channel'])
    masks = ['missing__' + c for c in channels]
    frame = pd.read_parquet(path('data/processed/wadi/partitioned_scaled_v2/development.parquet'))
    times = pd.DatetimeIndex(frame['timestamp'])
    require(times.is_unique and times.is_monotonic_increasing and
            ((times[1:] - times[:-1]) == pd.Timedelta(seconds=1)).all(), 'Invalid development clock')
    require(frame[masks].isin([True, False]).all().all(), 'Invalid missingness flags')
    t_art = joblib.load(path('outputs/pilots/wadi_temporal_checker_v3/checker.joblib'))
    c_art = joblib.load(path('outputs/pilots/wadi_cross_channel_checker_v2/checker.joblib'))
    s_art = joblib.load(path('outputs/pilots/wadi_state_checker_v1/state_checker.joblib'))
    t_cfg = read_json('outputs/pilots/wadi_temporal_checker_v3/configuration.json')
    c_cfg = read_json('outputs/pilots/wadi_cross_channel_checker_v2/configuration.json')
    state_columns = ['timestamp'] + list(s_art) + ['missing__' + c for c in s_art]
    unscaled = pd.read_parquet(path('data/processed/wadi/partitioned_filled/development.parquet'),
                               columns=state_columns)
    saved = [pd.read_parquet(path('outputs/pilots/' + name + '/development_scores.parquet'))
             for name in ('wadi_temporal_checker_v3', 'wadi_cross_channel_checker_v2',
                          'wadi_state_checker_v1')]
    combined = pd.read_parquet(path('outputs/pilots/wadi_combined_context_v1/development_decisions.parquet'))
    print('Recomputing and reproducing frozen contextual evidence ...', flush=True)
    decisions = reproduce_context(frame, unscaled, t_art, t_cfg, c_art, c_cfg, s_art,
                                  *saved, combined)
    ends = np.arange(64, len(frame), 10)
    features = window_features(frame[channels], ends)
    baseline_cfg = read_json('outputs/pilots/wadi_static_iforest_v2/configuration.json')
    baseline_model = joblib.load(path('outputs/pilots/wadi_static_iforest_v2/model.joblib'))
    initial = Snapshot(pickle.dumps(baseline_model, protocol=5), float(baseline_cfg['threshold']))
    # Existing aligned static replay is the oracle for the offset-by-five grid.
    aligned = pd.read_parquet(path('outputs/pilots/wadi_threshold_adaptation_v2/predictions.parquet'))
    aligned = aligned.loc[aligned['policy'].eq('static')]
    require(pd.DatetimeIndex(pd.to_datetime(aligned['timestamp'])).equals(times[ends]),
            'Aligned static timestamps differ')
    np.testing.assert_allclose(-baseline_model.score_samples(features), aligned['score'], rtol=0, atol=1e-12)
    reference_frame = pd.read_parquet(path('data/processed/wadi/partitioned_scaled_v2/protected_reference.parquet'))
    reference_times = pd.DatetimeIndex(reference_frame['timestamp'])
    require(reference_times.is_unique and reference_times.is_monotonic_increasing and
            ((reference_times[1:] - reference_times[:-1]) == pd.Timedelta(seconds=1)).all()
            and reference_times[-1] < times[0], 'Invalid or nonhistorical reference clock')
    require(not reference_frame[masks].to_numpy(bool).any(), 'Missing reference data')
    refs, normal, controls, control_meta = references_from_frame(reference_frame, channels, params, numeric)
    scorer = ReplayScorer(np.vstack([features, normal, controls]))
    # All source support includes the five earlier seconds used by temporal checks.
    origin = times[0]
    observations = [Observation(f'development:{int(end)}', int(end - 64), int(end), tuple(x))
                    for end, x in zip(ends, features)]
    admissions = [Admission(row.decision, bool(row.evidence_available), 'frozen_context_reproduced')
                  for row in decisions.itertuples(index=False)]
    config = Config(min_training_windows=200, minimum_control_recall=.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='retraining_', dir=output.parent))
    try:
        protocol = {
            'status': 'fixed exploratory original-development retraining pilot',
            'policies': POLICIES, 'governance': asdict(config), 'seed': 42, 'trees': 200,
            'update_every_seconds': UPDATE_SECONDS, 'candidate_quantile': .99,
            'candidate_holdout_fraction': .20, 'fit_holdout_raw_overlap_purged': True,
            'clock_origin': str(origin), 'clock_units': 'integer seconds from development origin',
            'raw_support': '[end_row - 64, end_row], includes five contextual lag samples',
            'detector_window': '[end_row - 59, end_row]', 'prediction_stride_seconds': 10,
            'normal_reference': 'hourly 60-second windows from protected_reference; 24 for 86400 rows',
            'positive_controls': 'both above and below variable numeric training envelope by one training range',
            'positive_control_selection_by_detector_response': False,
            'minimum_control_response_fraction': .25, 'allowed_parent_control_loss': 0,
            'reference_contains_final_test_attacks': False, 'final_tests_read': False,
            'context_models_refitted': False, 'scaler_refitted': False,
            'admission_requires_no_alarm': False, 'evaluation_flags_supplied_to_policy': False,
            'scoring': 'offline vectorized per-row frozen-model scores; only current row exposed to lifecycle',
            'reference_access': 'promotion guard and diagnostic audit; never candidate fitting',
            'limitations': ['No poisoning scenarios in this run', 'No established benign adaptation benefit',
                'Synthetic broad controls do not validate limited-channel physical attacks',
                'Threshold bounds do not bound fitted-model parameter drift',
                'Probation observes alarm changes, not hidden ground-truth harm',
                'Replayed event time is not production latency'],
        }
        (work / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
        decisions.to_parquet(work / 'recomputed_context.parquet', index=False)
        np.savez_compressed(work / 'reference_features.npz', normal=normal, controls=controls)
        control_meta['initial_score'] = -baseline_model.score_samples(controls)
        control_meta['initial_alarm'] = control_meta['initial_score'] > initial.threshold
        control_meta.to_csv(work / 'control_inventory.csv', index=False)
        summaries, block_summaries = [], []
        for policy in POLICIES:
            print(f'Replaying {policy} ...', flush=True)
            predictions, summary = replay(policy, initial, observations, admissions, scorer, refs,
                                           work / policy, config)
            summaries.append(summary)
            if policy == 'static':
                np.testing.assert_allclose(predictions['score'], aligned['score'], rtol=0, atol=1e-12)
                np.testing.assert_array_equal(predictions['alarm'],
                                             aligned['score'].to_numpy() > initial.threshold)
            predictions['four_hour_block'] = predictions['time'] // UPDATE_SECONDS
            for block, subset in predictions.groupby('four_hour_block'):
                block_summaries.append({'policy': policy, 'four_hour_block': int(block),
                    'windows': len(subset), 'alarm_windows': int(subset['alarm'].sum()),
                    'alarm_fraction': float(subset['alarm'].mean())})
        pd.DataFrame(summaries).to_csv(work / 'summary.csv', index=False)
        pd.DataFrame(block_summaries).to_csv(work / 'four_hour_summary.csv', index=False)
        source_files = [Path(__file__), Path(__file__).with_name('wadi_context_bridge.py'),
                        feature_path, Path(inspect.getfile(Governance)), Path(inspect.getfile(iforest_trainer))]
        (work / 'provenance.json').write_text(json.dumps({
            'inputs_sha256': {str(p.relative_to(root)): sha(p) for p in dict.fromkeys(inputs)},
            'implementation_sha256': {p.name: sha(p) for p in source_files},
            'python': platform.python_version(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'sklearn': sklearn.__version__,
            'wall_seconds': time.perf_counter() - started, 'final_tests_read': False,
            'context_reproduction_passed': True, 'aligned_static_reproduction_passed': True,
        }, indent=2) + '\n')
        work.rename(output)
        print('\nACTUAL MODEL RETRAINING SUMMARY')
        print(pd.DataFrame(summaries).drop(columns=['final_digest']).to_string(index=False))
        print(f'\nSaved: {output}')
        print('Alarm fractions are not attack recall. No poisoning or final-test evaluation performed.')
    except Exception:
        # Keep partial artifacts for diagnosis under a clearly incomplete path.
        (work / 'INCOMPLETE.txt').write_text('Run failed. Do not report these as completed results.\n')
        print(f'Incomplete diagnostic artifacts retained: {work}', flush=True)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'AdaptationGovernance')
    run(parser.parse_args().root.expanduser().resolve())
