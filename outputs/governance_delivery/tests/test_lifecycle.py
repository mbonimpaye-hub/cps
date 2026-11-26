import json
import math
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from adaptation_governance import Admission, Config, Governance, Observation, Reference, Snapshot, State
from adaptation_governance.adapters import threshold_trainer


def scorer(snapshot, features):
    return abs(features[0] - float(snapshot.artifact.decode()))


def observation(end, value=0.0, start=None, identity=None):
    return Observation(identity or str(end), end if start is None else start,
                       end, (value,))


def config(**kwargs):
    return replace(Config(history_ticks=100, training_guard_ticks=1,
                          min_training_windows=2, max_training_windows=10,
                          shadow_ticks=4, probation_ticks=4,
                          min_shadow_windows=3, min_probation_windows=3,
                          cooldown_ticks=0, max_step_log_threshold=0.2,
                          max_anchor_log_threshold=0.3,
                          max_shadow_disagreement=1.0,
                          max_probation_disagreement=1.0,
                          min_shadow_alarm_reduction=0.1), **kwargs)


def engine(**kwargs):
    return Governance(Snapshot(b'0', 1.0), scorer,
                      (Reference((0.0,), False), Reference((2.0,), True)),
                      config(**kwargs))


def prime(g):
    for t in range(4):
        g.observe(observation(t), Admission('admit'))


def propose_shift(g):
    return g.propose(lambda parent, records: Snapshot(b'0.5', 1.0))


def promote(g):
    prime(g)
    assert propose_shift(g)
    for t in range(4, 8):
        g.observe(observation(t, 1.2), Admission('admit'))
    assert g.state == State.PROBATION


class LifecycleTests(unittest.TestCase):
    def test_training_guard_and_admission(self):
        g = engine()
        for t, a in enumerate(('admit','quarantine','admit','reject','admit')):
            g.observe(observation(t), Admission(a))
        capture=[]
        g.propose(lambda p, rows: capture.extend(rows) or Snapshot(b'0.5',1))
        self.assertEqual([o.end for o in capture], [0,2])

    def test_unavailable_evidence_quarantines(self):
        g = engine()
        result = g.observe(observation(0), Admission('admit',False))
        self.assertEqual(result['admission'], 'quarantine')

    def test_duplicate_time_rejected(self):
        g = engine(); prime(g)
        with self.assertRaises(ValueError):
            g.observe(observation(3, identity='new'), Admission('admit'))

    def test_duplicate_id_rejected(self):
        g = engine(); prime(g)
        with self.assertRaises(ValueError):
            g.observe(observation(4, identity='0'), Admission('admit'))

    def test_dimension_change_rejected(self):
        g=engine(); prime(g)
        with self.assertRaises(ValueError):
            g.observe(Observation('d',4,4,(0.,1.)),Admission('admit'))

    def test_nonfinite_feature_rejected(self):
        with self.assertRaises(ValueError): observation(0,math.nan)

    def test_bad_config_rejected(self):
        with self.assertRaises(ValueError): config(min_shadow_windows=0)

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError): Snapshot(b'0',0)

    def test_missing_reference_blocks(self):
        g=Governance(Snapshot(b'0',1.),scorer,(),config()); prime(g)
        self.assertFalse(propose_shift(g))
        self.assertEqual(g.events[-1]['reason'],'reference_guard')

    def test_threshold_bound(self):
        g=engine(); prime(g)
        self.assertFalse(g.propose(lambda p,r: Snapshot(b'0',5.)))
        self.assertEqual(g.events[-1]['reason'],'threshold_bound')

    def test_normal_reference_rejects(self):
        g=engine(); prime(g)
        self.assertFalse(g.propose(lambda p,r: Snapshot(b'3',1.)))

    def test_control_reference_rejects_blind_candidate(self):
        g=engine(); prime(g)
        self.assertFalse(g.propose(lambda p,r: Snapshot(b'1.1',1.)))

    def test_no_change_rejected(self):
        g=engine(); prime(g)
        self.assertFalse(g.propose(lambda p,r:p))

    def test_training_error_does_not_change_active(self):
        g=engine(); prime(g)
        def fail(p,r): raise RuntimeError('fit failed')
        self.assertFalse(g.propose(fail))
        self.assertEqual(g.active,Snapshot(b'0',1.))

    def test_parent_active_through_shadow_decision(self):
        g=engine(); prime(g); propose_shift(g)
        for t in range(4,8):
            result=g.observe(observation(t,1.2),Admission('admit'))
            self.assertEqual(result['version_used'],0)
            self.assertTrue(result['alarm'])
        self.assertEqual(g.state,State.PROBATION)
        result=g.observe(observation(8,1.2),Admission('admit'))
        self.assertFalse(result['alarm'])
        self.assertEqual(result['version_used'],1)

    def test_shadow_overlap_excluded(self):
        g=engine(); prime(g); propose_shift(g)
        for t in range(4,8):
            g.observe(observation(t,1.2,start=3),Admission('admit'))
        self.assertEqual(g.state,State.ACTIVE)
        self.assertEqual(g.active.artifact,b'0')
        self.assertEqual(g.events[-2]['reason'],'shadow_guard')

    def test_shadow_requires_benefit(self):
        g=engine(); prime(g); propose_shift(g)
        for t in range(4,8):g.observe(observation(t,0.),Admission('admit'))
        self.assertEqual(g.active.artifact,b'0')

    def test_shadow_unavailable_blocks_promotion(self):
        g=engine(); prime(g); propose_shift(g)
        for t in range(4,8):g.observe(observation(t,1.2),Admission('admit',t!=5))
        self.assertEqual(g.active.artifact,b'0')

    def test_no_second_candidate_during_shadow(self):
        g=engine(); prime(g); propose_shift(g)
        self.assertFalse(propose_shift(g))

    def test_no_second_promotion_during_probation(self):
        g=engine(); promote(g)
        self.assertFalse(propose_shift(g))

    def test_probation_success(self):
        g=engine(); promote(g)
        for t in range(8,12):g.observe(observation(t,0.),Admission('admit'))
        self.assertEqual(g.state,State.ACTIVE)
        self.assertEqual(g.active.artifact,b'0.5')
        self.assertTrue(any(e['event']=='probation_completed' for e in g.events))

    def test_probation_harm_restores_parent(self):
        g=engine(); promote(g)
        for t in range(8,12):
            result=g.observe(observation(t,-.7),Admission('admit'))
        self.assertTrue(result['alarm']) # rollback is AFTER this prediction
        self.assertEqual(g.active,Snapshot(b'0',1.))
        result=g.observe(observation(12,-.7),Admission('admit'))
        self.assertFalse(result['alarm'])
        self.assertEqual(result['version_used'],0)

    def test_rollback_purges_and_blocks_raw_overlap(self):
        g=engine(); promote(g)
        for t in range(8,12):g.observe(observation(t,-.7),Admission('admit'))
        result=g.observe(observation(12,0.,start=10),Admission('admit'))
        self.assertEqual(result['admission'],'quarantine')
        self.assertFalse(propose_shift(g))
        for t in range(13,17):g.observe(observation(t),Admission('admit'))
        captured=[]
        g.propose(lambda p,r:captured.extend(r) or Snapshot(b'.5',1.))
        self.assertTrue(all(o.start>11 for o in captured))

    def test_no_reuse_after_failed_training(self):
        g=engine(); prime(g)
        g.propose(lambda p,r:p)
        self.assertFalse(propose_shift(g))

    def test_cooldown(self):
        g=engine(cooldown_ticks=100); prime(g)
        g.propose(lambda p,r:p)
        for t in range(4,8):g.observe(observation(t),Admission('admit'))
        self.assertFalse(propose_shift(g))

    def test_insufficient_probation_rolls_back(self):
        g=engine(); promote(g)
        g.observe(observation(11,0.),Admission('admit'))
        self.assertEqual(g.active.artifact,b'0')

    def test_threshold_trainer_uses_buffer_only(self):
        trainer=threshold_trainer(scorer,.5)
        snap=trainer(Snapshot(b'0',1.),tuple(observation(i,float(i+1)) for i in range(3)))
        self.assertEqual(snap.threshold,2.)
        self.assertEqual(snap.artifact,b'0')

    def test_anchor_bound_prevents_cumulative_threshold_drift(self):
        g=engine(max_step_log_threshold=1.,max_anchor_log_threshold=.1)
        prime(g)
        self.assertFalse(g.propose(lambda p,r:Snapshot(b'0',1.2)))
        self.assertEqual(g.events[-1]['reason'],'threshold_bound')

    def test_shadow_scorer_failure_keeps_active_detection(self):
        def fragile(s,x):
            if s.artifact==b'.5' and x[0]==1.2:return float('nan')
            return scorer(s,x)
        g=Governance(Snapshot(b'0',1.),fragile,
                     (Reference((0.,),False),Reference((2.,),True)),config())
        prime(g)
        self.assertTrue(g.propose(lambda p,r:Snapshot(b'.5',1.)))
        for t in range(4,8):
            result=g.observe(observation(t,1.2),Admission('admit'))
            self.assertTrue(result['alarm'])
        self.assertEqual(g.active.artifact,b'0')
        self.assertTrue(any(e['event']=='evaluation_error' for e in g.events))

    def test_no_fit_receives_shadow_samples(self):
        g=engine();prime(g)
        captured=[]
        g.propose(lambda p,r:captured.extend(r) or Snapshot(b'.5',1.))
        for t in range(4,8):g.observe(observation(t,1.2),Admission('admit'))
        self.assertTrue(all(o.end<=2 for o in captured))

    def test_missing_probation_evidence_restores_parent(self):
        g=engine();promote(g)
        for t in range(8,12):g.observe(observation(t),Admission('admit',t!=9))
        self.assertEqual(g.active.artifact,b'0')

    def test_event_sequence_export(self):
        g=engine(); promote(g)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'run';g.export(path)
            rows=[json.loads(s) for s in (path/'events.jsonl').read_text().splitlines()]
            self.assertEqual([r['sequence'] for r in rows],list(range(len(rows))))
            self.assertEqual((path/'model_0.bin').read_bytes(),b'0')
            self.assertFalse(json.loads((path/'status.json').read_text())['resumable'])
            with self.assertRaises(FileExistsError):g.export(path)

if __name__=='__main__':unittest.main()
