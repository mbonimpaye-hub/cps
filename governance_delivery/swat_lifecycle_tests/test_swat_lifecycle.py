from pathlib import Path
from dataclasses import replace
import json
import pickle
import tempfile
import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from adaptation_governance.engine import Config, Governance, Observation, Reference, Snapshot
from swat_bounded_detectors import FixedDetector, detector_features
from swat_comparison_helpers import split_recent
from run_swat_lifecycle import ScoreCache, ReproduceTrainer, replay

class LifecycleTests(unittest.TestCase):
    def test_real_candidate_reproduces_archived_split_and_scores(self):
        rng=np.random.default_rng(42)
        ends=np.arange(64,7200,10)
        x=detector_features(rng.normal(size=(7200,6)),ends)
        with threadpool_limits(2):
            model=FixedDetector('lagged_cross_ridge',6).fit_initial(x[:100])
            initial=Snapshot(pickle.dumps(model),2.)
            fit,cal,_=split_recent(ends,3600,900,60)
            expected=model.candidate(x[fit])
            threshold=float(np.quantile(-expected.score_samples(x[cal]),.99,method='higher'))
            evaluation=ends-64>3600
            trainer=ReproduceTrainer(initial,ends,3600,900,60)
            observations=tuple(Observation(str(e),int(e-64),int(e),tuple(row)) for e,row in zip(ends,x) if e<=3544)
            candidate=trainer(initial,observations)
            self.assertEqual(candidate.threshold,threshold)
            np.testing.assert_allclose(-pickle.loads(candidate.artifact).score_samples(x[evaluation]), -expected.score_samples(x[evaluation]), rtol=1e-10,atol=1e-12)
            self.assertLess(max(trainer.record['fit_end_rows']),min(trainer.record['calibration_end_rows'])-64)
            with self.assertRaises(ValueError):trainer(initial,observations)

    def test_future_rows_do_not_change_candidate_training(self):
        rng=np.random.default_rng(43); values=rng.normal(size=(7200,6));ends=np.arange(64,7200,10)
        x=detector_features(values,ends); altered=values.copy();altered[3605:]+=100
        y=detector_features(altered,ends);fit,cal,_=split_recent(ends,3600,900,60)
        np.testing.assert_array_equal(x[fit],y[fit]);np.testing.assert_array_equal(x[cal],y[cal])

    def test_score_cache_duplicate_vectors_match_real_model(self):
        rng=np.random.default_rng(44);x=rng.normal(size=(40,54));x[1]=x[0]
        with threadpool_limits(2):
            model=FixedDetector('lagged_cross_ridge',6).fit_initial(x)
            snapshot=Snapshot(pickle.dumps(model),1.)
            cache=ScoreCache(x)
            scores=-model.score_samples(x)
            for i,row in enumerate(x):self.assertEqual(cache(snapshot,tuple(row)),scores[i])

    def fixture(self):
        initial=Snapshot(b'parent',1.);candidate=Snapshot(b'candidate',1.)
        # Parent alarms on score .6; candidate removes them. Both detect controls.
        def scorer(snapshot,features):
            value=features[0]
            return (2. if value>.5 else 0.) if snapshot.artifact==b'parent' else (2. if value>1.5 else 0.)
        refs=(Reference((0.,),False),Reference((2.,),True))
        config=Config(history_ticks=200,training_guard_ticks=0,min_training_windows=2,max_training_windows=20,
            shadow_ticks=50,probation_ticks=50,min_shadow_windows=3,min_probation_windows=3,
            cooldown_ticks=0,minimum_control_recall=.25,max_shadow_disagreement=1.)
        observations=tuple(Observation(str(e),e-2,e,(.6 if e in [30,60] else 0.,)) for e in range(10,161,10))
        class Trainer:
            record=None; snapshot=None
            def __call__(self,parent,observations):
                self.record={'past_ends':[o.end for o in observations]};self.snapshot=candidate;return candidate
        return initial,scorer,refs,config,observations,Trainer

    def test_parent_active_through_promotion_and_probation_success(self):
        initial,scorer,refs,config,observations,Trainer=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            data,summary,active,events=replay('promotion_probation',initial,observations,scorer,refs,config,Trainer(),1,Path(tmp)/'run')
            self.assertEqual(summary['promotions'],1);self.assertEqual(summary['probation_completed'],1)
            promotion=next(e['time'] for e in events if e['event']=='promoted')
            self.assertTrue((data.loc[data.time<=promotion,'version_used']==0).all())
            self.assertTrue((data.loc[data.time>promotion,'version_used']==1).all())
            self.assertEqual(active.artifact,b'candidate')

    def test_probation_evidence_loss_rolls_back_and_restores_parent_next_prediction(self):
        initial,scorer,refs,config,observations,Trainer=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            data,summary,active,events=replay('probation_evidence_loss_control',initial,observations,scorer,refs,config,Trainer(),1,Path(tmp)/'run')
            self.assertEqual(summary['promotions'],1);self.assertEqual(summary['rollbacks'],1)
            self.assertTrue(summary['recovery_control_exercised']);self.assertEqual(active.digest,initial.digest)
            rollback=next(e['time'] for e in events if e['event']=='rolled_back')
            self.assertTrue((data.loc[data.time>rollback,'version_used']==0).all())
            self.assertTrue((data.loc[(data.time>70)&(data.time<=120),'admission']=='quarantine').all())

    def test_evidence_loss_control_does_not_force_promotion(self):
        initial,scorer,refs,config,observations,Trainer=self.fixture()
        config=replace(config,min_shadow_alarm_reduction=1.)
        with tempfile.TemporaryDirectory() as tmp:
            _,summary,active,_=replay('probation_evidence_loss_control',initial,observations,scorer,refs,config,Trainer(),1,Path(tmp)/'run')
            self.assertEqual(summary['promotions'],0);self.assertEqual(summary['rollbacks'],0)
            self.assertFalse(summary['recovery_control_exercised']);self.assertEqual(active.digest,initial.digest)

    def test_shadow_windows_not_in_training_callback(self):
        initial,scorer,refs,config,observations,Trainer=self.fixture();trainer=Trainer()
        with tempfile.TemporaryDirectory() as tmp:
            replay('promotion_probation',initial,observations,scorer,refs,config,trainer,1,Path(tmp)/'run')
            self.assertLessEqual(max(trainer.record['past_ends']),20)

if __name__=='__main__':unittest.main()
