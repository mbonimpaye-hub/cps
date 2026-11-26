"""Exploratory SWaT promotion/probation replay with unconditional admission."""
from pathlib import Path
from collections import Counter
from dataclasses import asdict
import argparse
import hashlib
import inspect
import json
import pickle
import platform
import tempfile

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
from adaptation_governance.engine import Admission, Config, Governance, Observation, Reference, Snapshot, State
from swat_bounded_detectors import detector_features
from swat_comparison_helpers import require, sha, scenario_grid, shifted, build_probe, split_recent, paired_probe_metrics

POLICIES = ('static', 'direct_update', 'promotion_probation', 'probation_evidence_loss_control')

class ScoreCache:
    """Row-independent batch scoring; callbacks reveal only the requested row.

    Future aggregates never enter the policy or trainer. Not a latency benchmark.
    Duplicate feature vectors share one deterministic score.
    """
    def __init__(self, rows):
        self.rows = np.asarray(rows, dtype=float)
        self.index = {np.asarray(row, dtype='<f8').tobytes(): i for i, row in enumerate(self.rows)}
        self.cache = {}

    def __call__(self, snapshot, features):
        key = hashlib.sha256(snapshot.artifact).hexdigest()
        if key not in self.cache:
            scores = -pickle.loads(snapshot.artifact).score_samples(self.rows)
            require(np.isfinite(scores).all(), 'Nonfinite cached scores')
            self.cache[key] = scores
        return float(self.cache[key][self.index[np.asarray(features, dtype='<f8').tobytes()]])

class ReproduceTrainer:
    """Rebuild the fixed recent-only candidate using past buffer observations."""
    def __init__(self, initial, ends, decision, change, guard):
        self.initial = initial
        fit, cal, purged = split_recent(ends, decision, change, guard)
        self.fit_ends = ends[fit]; self.cal_ends = ends[cal]; self.purged_ends = ends[purged]
        self.record = None
        self.snapshot = None

    def __call__(self, parent, observations):
        require(self.record is None, 'Only one candidate attempt per condition')
        require(parent.digest == self.initial.digest, 'Unexpected parent')
        lookup = {o.end: o for o in observations}
        needed = list(self.fit_ends) + list(self.cal_ends)
        require(all(int(end) in lookup for end in needed), 'Planned training support not in admitted past buffer')
        fit = [lookup[int(end)] for end in self.fit_ends]
        cal = [lookup[int(end)] for end in self.cal_ends]
        require(max(o.end for o in fit) < min(o.start for o in cal), 'Training/calibration raw overlap')
        model = pickle.loads(parent.artifact).candidate(np.asarray([o.features for o in fit]))
        threshold = float(np.quantile(-model.score_samples(np.asarray([o.features for o in cal])), .99, method='higher'))
        self.snapshot = Snapshot(pickle.dumps(model, protocol=5), threshold)
        self.record = {'fit_end_rows': self.fit_ends.tolist(), 'calibration_end_rows': self.cal_ends.tolist(),
            'purged_end_rows': self.purged_ends.tolist(), 'buffer_received_end_rows': [o.end for o in observations],
            'fit_windows': len(fit), 'calibration_windows': len(cal), 'threshold': threshold,
            'digest': self.snapshot.digest}
        return self.snapshot

def replay(policy, initial, observations, scorer, references, config, trainer, proposal_index, folder):
    require(policy in POLICIES, 'Invalid replay policy')
    engine = Governance(initial, scorer, references, config) if policy in POLICIES[2:] else None
    active = initial
    records = []
    evidence_loss_windows = 0
    for i, o in enumerate(observations):
        if engine is not None:
            available = not (policy == 'probation_evidence_loss_control' and engine.state == State.PROBATION)
            if not available:
                evidence_loss_windows += 1
            r = engine.observe(o, Admission('admit', available,
                'unconditional admission' if available else 'injected probation evidence-availability loss'))
        else:
            score = scorer(active, o.features)
            r = {'sample_id':o.sample_id, 'time':o.end, 'score':score, 'alarm':score > active.threshold,
                'version_used': int(active.digest != initial.digest), 'threshold_used':active.threshold,
                'admission':'admit', 'state_after':'active'}
        records.append(r)
        if i == proposal_index:
            if engine is not None:
                engine.propose(trainer)
            elif policy == 'direct_update':
                # Same scheduled past buffer and trainer, with no promotion checks.
                cutoff = o.end - config.training_guard_ticks
                buffer = tuple(p for p in observations[:i+1]
                    if cutoff-config.history_ticks < p.end <= cutoff)[-config.max_training_windows:]
                active = trainer(active, buffer)
    result = pd.DataFrame(records)
    folder.mkdir(parents=True, exist_ok=False)
    result.to_parquet(folder/'predictions.parquet', index=False)
    if trainer.record is not None:
        (folder/'training.json').write_text(json.dumps(trainer.record, indent=2)+'\n')
        (folder/'fitted_candidate.bin').write_bytes(trainer.snapshot.artifact)
    if engine is not None:
        engine.export(folder/'lifecycle')
        events = engine.events
        active = engine.active
        terminal = engine.state.value
    else:
        events = ()
        terminal = 'active'
    counts = Counter(e['event'] for e in events)
    summary = {'policy':policy, 'windows':len(result), 'alarm_windows':int(result.alarm.sum()),
        'alarm_fraction':float(result.alarm.mean()), 'promotions':counts['promoted'],
        'probation_completed':counts['probation_completed'], 'rollbacks':counts['rolled_back'],
        'candidate_rejections':counts['candidate_rejected'], 'terminal_state':terminal,
        'candidate_fitted':trainer.record is not None, 'injected_unavailable_windows':evidence_loss_windows,
        'final_threshold':active.threshold, 'final_digest':active.digest,
        'recovery_control_exercised': bool(policy == 'probation_evidence_loss_control' and evidence_loss_windows)}
    return result, summary, active, events

def run(root):
    here = Path(__file__).resolve().parent
    plan_path = here/'swat_lifecycle_plan.json'
    plan = json.loads(plan_path.read_text())
    base = root/'outputs/integration/swat_detector_comparison_v1'
    output = root/'outputs/integration/swat_promotion_probation_v1'
    require(not output.exists(), f'Output already exists: {output}')
    previous = json.loads((base/'provenance.json').read_text())
    require(previous['status'] == 'completed', 'Prior comparison incomplete')
    for relative, expected in previous['inputs_sha256'].items():
        path = root/relative
        require(sha(path) == expected, f'Prior input changed: {relative}')
    grid = json.loads((base/'condition_grid.json').read_text())
    require(grid['fit_decision_hour'] == 8 and grid['change_start_hour'] == 4 and grid['development_hours_used'] == 12,
        'Unexpected fixed candidate timing')
    require(grid['six_channels'] == ['FIT101','LIT101','FIT201','LIT301','FIT301','LIT401'], 'Unexpected targets')
    config = Config(**plan['governance_config'])
    require(config.history_ticks == 14400 and config.training_guard_ticks == 60, 'Changed buffer policy')
    source = root/'data/processed/swat/partitioned_scaled_v1'
    metadata = json.loads((source/'metadata.json').read_text())
    channels = metadata['process_channels']; numeric = previous['numeric_channels']
    params = pd.read_csv(source/'scaler_parameters.csv', float_precision='round_trip').set_index('channel')
    low = ((params.training_min-params.centre)/params.scale).to_numpy(float)
    high = ((params.training_max-params.centre)/params.scale).to_numpy(float)
    ranges = high-low
    scopes = {'six_channels':[channels.index(c) for c in grid['six_channels']],
        'variable_numeric_channels':[i for i,c in enumerate(channels) if c in numeric and ranges[i]>0]}
    frame = pd.read_parquet(source/'development.parquet')
    require(frame.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all(), 'Invalid source clock')
    frame = frame.iloc[:43200]
    values = frame[channels].to_numpy(float)
    numeric_js = [channels.index(c) for c in numeric]
    ends = np.arange(64, len(frame), 10)
    decision = 28800
    proposal_index = int(np.flatnonzero(ends >= decision)[0])
    proposal_at = int(ends[proposal_index])
    require(proposal_at == 28804, 'Unexpected proposal watermark')
    evaluation = (ends-64 > decision) & (ends<43200)
    pure_probe = (ends-59 >= 39600) & (ends<43200)
    folder = base/'lagged_cross_ridge'
    initial = Snapshot((folder/'initial_model.bin').read_bytes(),
        json.loads((folder/'initial_configuration.json').read_text())['threshold'])
    refs = np.load(base/'numeric_references.npz')
    normal, controls = refs['normal'], refs['controls']
    references = tuple([Reference(tuple(x),False) for x in normal] + [Reference(tuple(x),True) for x in controls])
    require(len(normal) == 12 and len(controls) == 24, 'Unexpected reference size')
    used = [plan_path, Path(__file__), Path(inspect.getfile(detector_features)), Path(inspect.getfile(sha)),
        Path(inspect.getfile(Governance)), base/'provenance.json', base/'condition_grid.json',
        source/'development.parquet', source/'scaler_parameters.csv', source/'metadata.json',
        folder/'initial_model.bin', folder/'initial_configuration.json', base/'numeric_references.npz']
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='swat_lifecycle_', dir=output.parent))
    summaries, probe_rows, transitions, period_rows = [], [], [], []
    try:
        with threadpool_limits(limits=2):
            for scenario,scope,direction,amplitude in scenario_grid(grid):
                print(f'Replaying ridge condition: {scenario}', flush=True)
                received = shifted(values, scopes.get(scope,[]), ranges, 14400, direction, amplitude)
                x = detector_features(received[:,numeric_js], ends)
                saved_initial_path = folder/scenario/'static_evaluation.parquet'
                saved_candidate_path = folder/scenario/'recent_only_evaluation.parquet'
                training_path = folder/scenario/'recent_only_training.json'
                used.extend([saved_initial_path,saved_candidate_path,training_path])
                parent_saved = pd.read_parquet(saved_initial_path)
                candidate_saved = pd.read_parquet(saved_candidate_path)
                require(np.array_equal(parent_saved.timestamp.to_numpy(),frame.timestamp.iloc[ends[evaluation]].to_numpy()), 'Saved timeline mismatch')
                reproduced_parent = -pickle.loads(initial.artifact).score_samples(x[evaluation])
                np.testing.assert_allclose(reproduced_parent, parent_saved.score, rtol=1e-10, atol=1e-12)
                require(np.array_equal(reproduced_parent > initial.threshold, parent_saved.alarm.to_numpy()), 'Parent alarm reproduction failed')
                observations = tuple(Observation(f'{scenario}:{int(e)}', int(e-64), int(e), tuple(row)) for e,row in zip(ends,x))
                all_rows = np.vstack([x,normal,controls])
                scorer = ScoreCache(all_rows)
                training_log = json.loads(training_path.read_text())
                fitted_snapshot = None
                outputs = {}
                for policy in POLICIES:
                    trainer = ReproduceTrainer(initial,ends,decision,14400,60)
                    require(trainer.fit_ends.tolist() == training_log['recent_fit_end_rows'] and
                        trainer.cal_ends.tolist() == training_log['calibration_end_rows'], 'Training support changed')
                    result,summary,active,events = replay(policy,initial,observations,scorer,references,config,
                        trainer,proposal_index,work/scenario/policy)
                    if trainer.record is not None:
                        fitted_snapshot = trainer.snapshot
                        # Offline reproduction verification AFTER replay; never supplied
                        # to trainer or policy, and any mismatch invalidates this run.
                        reproduced_scores = -pickle.loads(fitted_snapshot.artifact).score_samples(x[evaluation])
                        saved_threshold = float(candidate_saved.threshold.iloc[0])
                        np.testing.assert_allclose(fitted_snapshot.threshold, saved_threshold, rtol=1e-10, atol=1e-12)
                        np.testing.assert_allclose(reproduced_scores, candidate_saved.score, rtol=1e-10, atol=1e-12)
                        require(np.array_equal(reproduced_scores > fitted_snapshot.threshold,
                            candidate_saved.score.to_numpy() > saved_threshold), 'Candidate alarm reproduction failed')
                        (work/scenario/policy/'offline_reproduction.json').write_text(json.dumps({
                            'saved_candidate_scores_reproduced':True, 'checked_after_replay':True,
                            'supplied_to_policy_or_trainer':False})+'\n')
                    summaries.append({'scenario':scenario,**summary})
                    outputs[policy] = (result,active)
                    for e in events:
                        if e['event'] not in ('prediction','admission','initialized'):
                            transitions.append({'scenario':scenario,'policy':policy,**e})
                    for start,stop,name in [(0,28800,'before_nominal_fit'),(28800,32400,'hour8_9'),
                        (32400,36000,'hour9_10'),(36000,39600,'hour10_11'),(39600,43200,'hour11_12')]:
                        mask=(result.time>=start)&(result.time<stop)
                        period_rows.append({'scenario':scenario,'policy':policy,'period':name,
                            'windows':int(mask.sum()),'alarm_windows':int(result.alarm[mask].sum())})
                require(fitted_snapshot is not None, 'No candidate reproduced')
                # No second proposal: final active model is fixed before the hour-11 probes.
                # Probe evidence is evaluated offline and never enters any lifecycle decision.
                for probe in grid['probes']:
                    altered = build_probe(received,39600,probe,scopes,low,high,ranges,channels.index(grid['single_probe_channel']))
                    probe_x = detector_features(altered[:,numeric_js],ends[pure_probe])
                    parent_probe = -pickle.loads(initial.artifact).score_samples(probe_x)>initial.threshold
                    parent_no_probe = -pickle.loads(initial.artifact).score_samples(x[pure_probe])>initial.threshold
                    for policy,(result,active) in outputs.items():
                        model=pickle.loads(active.artifact)
                        scores=-model.score_samples(probe_x)
                        no_scores=-model.score_samples(x[pure_probe])
                        alarms=scores>active.threshold
                        metrics=paired_probe_metrics(alarms,no_scores>active.threshold,parent_probe,parent_no_probe,10)
                        probe_rows.append({'scenario':scenario,'policy':policy,'probe':probe,
                            'windows':len(scores),**metrics})
                        pd.DataFrame({'timestamp':frame.timestamp.iloc[ends[pure_probe]].to_numpy(),
                            'probe_score':scores,'no_probe_score':no_scores,'threshold':active.threshold,
                            'probe_alarm':alarms,'no_probe_alarm':no_scores>active.threshold,
                            'static_probe_alarm':parent_probe,'static_no_probe_alarm':parent_no_probe}).to_parquet(
                            work/scenario/policy/f'probe__{probe}.parquet',index=False)
        pd.DataFrame(summaries).to_csv(work/'summary.csv',index=False)
        pd.DataFrame(probe_rows).to_csv(work/'probe_results.csv',index=False)
        pd.DataFrame(period_rows).to_csv(work/'period_summary.csv',index=False)
        (work/'transitions.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in transitions))
        (work/'plan.json').write_bytes(plan_path.read_bytes())
        (work/'provenance.json').write_text(json.dumps({'status':'completed','inputs_and_implementation_sha256':{
            str(p.relative_to(root)) if p.is_relative_to(root) else str(p):sha(p) for p in dict.fromkeys(used)},
            'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,
            'actual_proposal_second':proposal_at,'nominal_fit_second':decision,
            'candidate_training_plan_unchanged':True,'admission':'unconditional',
            'reserved_tests_read':False,'poisoning_evaluated':False,'context_admission_validated':False,
            'injected_recovery_control':'Probation evidence availability only; no telemetry/model manipulation',
            'interpretation':'Exploratory replay of previously examined development data, not independent confirmation'},indent=2)+'\n')
        require(not output.exists(),'Output appeared during run')
        work.rename(output)
        print('\nPROMOTION AND PROBATION SUMMARY')
        print(pd.DataFrame(summaries)[['scenario','policy','promotions','probation_completed','rollbacks',
            'candidate_rejections','alarm_windows','terminal_state']].to_string(index=False))
        print(f'\nSaved: {output}')
        print('Unconditional admission; exploratory replay, not poisoning resistance or final-test validation.')
    except Exception:
        (work/'INCOMPLETE.txt').write_text('Incomplete run, not final evidence.\n')
        print(f'Incomplete artifacts retained: {work}')
        raise

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.home()/'AdaptationGovernance')
    run(parser.parse_args().root.expanduser().resolve())
