from pathlib import Path
from copy import deepcopy
import contextlib,io,json,pickle,sys,tempfile,unittest,shutil
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'current_sources/governance_delivery'))
import run_mechanism as r
sys.path.insert(0,str(HERE.parent/'swat_ablation_delivery/tests'))
from test_ablation import make_project

class MechanismTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(17);v=rng.normal(size=(700,6));self.x=r.a.detector_features(v,np.arange(64,700,10))
        self.parent=r.a.FixedDetector('lagged_cross_ridge',6).fit_initial(self.x[:30])
        changed=self.x.copy();changed[:,2*6+2]+=.4
        self.candidate=self.parent.candidate(changed[:40])
    def test_components_exactly_reproduce_detector(self):
        _,s,n,score=r.components(self.parent,self.x)
        np.testing.assert_allclose(n,np.abs(s)/self.parent.residual_scale)
        np.testing.assert_allclose(score,-self.parent.score_samples(self.x),rtol=1e-12,atol=1e-12)
    def test_effective_coefficients_reproduce_pipeline(self):
        pred=r.components(self.parent,self.x)[0]
        for j,(w,b) in enumerate(r.coefficients(self.parent)):
            np.testing.assert_allclose(self.parent._ridge_input(self.x,j)@w+b,pred[:,j],rtol=1e-12,atol=1e-12)
    def test_restore_all_predictors_recovers_reference(self):
        hybrid=r.restored(self.candidate,self.parent,list(range(6)))
        np.testing.assert_array_equal(hybrid.score_samples(self.x),self.parent.score_samples(self.x))
    def test_target_restoration_changes_only_target_residual(self):
        h=r.restored(self.candidate,self.parent,[2]);p=r.components(self.parent,self.x)[1];c=r.components(self.candidate,self.x)[1];x=r.components(h,self.x)[1]
        np.testing.assert_array_equal(x[:,2],p[:,2]);np.testing.assert_array_equal(x[:,[0,1,3,4,5]],c[:,[0,1,3,4,5]])
    def test_affected_includes_target_and_all_input_users(self):
        expected=[j for j in range(6) if j==2 or 2 in self.parent.neighbours[j]]
        self.assertEqual(r.affected_indices(self.parent,2),expected)
    def test_threshold_intervention_keeps_scores_identical(self):
        states=list(r.interventions(self.candidate,2.,self.parent,3.,self.parent,4.,2))
        self.assertEqual(len(states),9)
        np.testing.assert_array_equal(states[0][1].score_samples(self.x),states[1][1].score_samples(self.x))
        self.assertEqual(states[1][2],3.);self.assertEqual(states[2][2],4.)
    def test_sources_not_mutated_and_restoration_isolated(self):
        before=pickle.dumps((self.parent,self.candidate),protocol=5)
        h=r.restored(self.candidate,self.parent,[2]);h.models[2].steps[1][1].coef_[:]=42
        self.assertEqual(before,pickle.dumps((self.parent,self.candidate),protocol=5))
    def test_changed_scales_or_neighbours_fail(self):
        h=deepcopy(self.candidate);h.residual_scale[0]*=2
        with self.assertRaises(AssertionError):r.compatible(self.parent,h)
        h=deepcopy(self.candidate);h.neighbours[0]=h.neighbours[0][::-1]
        with self.assertRaises(AssertionError):r.compatible(self.parent,h)
    def test_batch_scoring_is_independent_of_later_rows(self):
        old=r.components(self.candidate,self.x[:10])[3]
        changed=self.x.copy();changed[10:]+=100
        np.testing.assert_array_equal(old,r.components(self.candidate,changed[:10])[3])
    def test_tied_maxima_are_all_recorded(self):
        n=np.array([[1.,1.,0.],[0.,0.,0.]])
        self.assertEqual((n==n.max(axis=1)[:,None]).sum(axis=1).tolist(),[2,3])
    def test_loss_is_decomposed_and_small_cohort_unassessable(self):
        b=pd.DataFrame({'probe_alarm':[True]*12,'no_probe_alarm':[False]*12})
        c=pd.DataFrame({'probe_alarm':[False]*3+[True]*9,'no_probe_alarm':[False]*3+[True]*4+[False]*5})
        m=r.a.pair_loss(b,c);self.assertEqual(m['actual_suppressed_windows'],3);self.assertEqual(m['background_loss_windows'],4)
        self.assertIsNone(r.a.pair_loss(b.iloc[:2],c.iloc[:2])['actual_suppression_fraction'])

class IntegrationTests(unittest.TestCase):
    def test_complete_saved_artifact_runner_no_reserved_data_and_tamper_guards(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(2),contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp);shutil.copytree(HERE.parent/'swat_ablation_delivery',root/'swat_ablation_delivery',ignore=shutil.ignore_patterns('__pycache__'));make_project(root)
            cfg=root/'configs/swat/admission_promotion_ablation_v1';cfg.mkdir(parents=True)
            r.a.dump(cfg/'lock.json',r.a.lock_payload(root));r.a.execute(root)
            frozen=r.payload(root);mc=root/'configs/swat'/r.RUN;mc.mkdir(parents=True);r.a.dump(mc/'lock.json',frozen)
            model=root/'outputs/integration/swat_admission_promotion_ablation_v1/clean/unfiltered/candidate.bin'
            original=model.read_bytes();model.write_bytes(original+b'changed')
            with self.assertRaises(ValueError):r.execute(root)
            self.assertFalse((mc/'attempt.json').exists());model.write_bytes(original)
            before={str(p.relative_to(root)):r.a.sha(p) for p in r.paths(root)}
            r.execute(root);out=root/'outputs/diagnostics'/r.RUN
            decision=json.loads((out/'decision.json').read_text());self.assertEqual(decision['policy_deployments'],0)
            self.assertEqual(decision['snapshots'],4);self.assertEqual(decision['interventions_per_snapshot'],9)
            self.assertEqual(len(pd.read_csv(out/'response_summary.csv')),288)
            self.assertEqual(len(pd.read_csv(out/'paired_attribution.csv')),72)
            self.assertEqual(len(pd.read_csv(out/'reproduction.csv')),4)
            self.assertTrue(pd.read_csv(out/'reproduction.csv').archived_trajectory_reproduced.all())
            self.assertEqual(json.loads((out/'status.json').read_text())['status'],'completed')
            for name,digest in before.items():self.assertEqual(r.a.sha(root/name),digest)
            with self.assertRaises(ValueError):r.execute(root)
            self.assertFalse((root/'data/raw').exists());self.assertFalse((root/'data/processed/swat/partitioned_scaled_v1/benign_test.parquet').exists())

if __name__=='__main__':unittest.main()
