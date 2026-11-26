from pathlib import Path
import contextlib, hashlib, io, json, os, pickle, subprocess, sys, tempfile, unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'governance_delivery'))
import run_ablation as r
from swat_context import Context

class AffineFixture:
    def __init__(self,bias=0.):self.bias=bias
    def candidate(self,x):return AffineFixture(.1)
    def score_samples(self,x):return -(np.abs(x[:,0])+self.bias+.01)

def simple_stream():
    ends=np.arange(64,43200,10);x=np.zeros((len(ends),1))
    observations=tuple(r.Observation(str(int(e)),int(e-64),int(e),tuple(row)) for e,row in zip(ends,x))
    evidence=pd.DataFrame({'end':ends,'evidence_available':True,'decision':'admit'})
    return ends,x,observations,evidence

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.initial=r.Snapshot(pickle.dumps(AffineFixture()),.5)
        self.config=r.Config(min_training_windows=200,minimum_control_recall=0.)
    def test_candidate_uses_only_past_and_purges_overlap(self):
        ends,x,obs,e=simple_stream();candidate,record=r.train_candidate(self.initial,obs,e,False,self.config)
        self.assertIsNotNone(candidate);self.assertEqual(record['fit_windows'],1136);self.assertEqual(record['calibration_windows'],286)
        self.assertEqual(len(record['purged_end_rows']),6)
        self.assertLess(max(record['fit_end_rows']),min(record['calibration_end_rows'])-64)
        self.assertLessEqual(max(record['selected_end_rows']),28740)
    def test_future_inputs_do_not_change_candidate_or_selection(self):
        ends,x,obs,e=simple_stream();a,ra=r.train_candidate(self.initial,obs,e,False,self.config)
        changed=tuple(o if o.end<=r.PROPOSAL else r.Observation(o.sample_id,o.start,o.end,(100.,)) for o in obs)
        b,rb=r.train_candidate(self.initial,changed,e,False,self.config)
        self.assertEqual(a.digest,b.digest);self.assertEqual(ra,rb)
    def test_unavailable_and_rejected_data_excluded(self):
        ends,x,obs,e=simple_stream();e.loc[e.end.between(18000,23000),'decision']='reject'
        e.loc[e.end.between(24000,25000),'evidence_available']=False
        a,ra=r.train_candidate(self.initial,obs,e,True,self.config)
        excluded=set(e.loc[~e.evidence_available | e.decision.eq('reject'),'end'])
        self.assertFalse(set(ra['selected_end_rows']) & excluded)
        b,rb=r.train_candidate(self.initial,obs,e,False,self.config)
        self.assertFalse(set(rb['selected_end_rows']) & set(e.loc[~e.evidence_available,'end']))
        self.assertGreater(len(rb['selected_end_rows']),len(ra['selected_end_rows']))
    def test_insufficient_admission_does_not_expand_horizon(self):
        _,_,obs,e=simple_stream();e['decision']='quarantine'
        a,record=r.train_candidate(self.initial,obs,e,True,self.config)
        self.assertIsNone(a);self.assertEqual(record['status'],'insufficient_data')
    def test_parent_candidate_artifact_not_mutated(self):
        _,_,obs,e=simple_stream();before=self.initial.artifact
        r.train_candidate(self.initial,obs,e,False,self.config)
        self.assertEqual(before,self.initial.artifact)
    def test_equal_deployment_time_and_transition_prediction(self):
        ends,x,_,_=simple_stream();c=r.Snapshot(pickle.dumps(AffineFixture(2.)),.5)
        p=r.predictions(self.initial,c,x,ends)
        self.assertFalse(p.loc[ends<=32404,'candidate_active'].any())
        self.assertTrue(p.loc[ends>32404,'candidate_active'].all())
        self.assertFalse(p.loc[ends==32404,'alarm'].iloc[0]);self.assertTrue(p.loc[ends==32414,'alarm'].iloc[0])
    def test_no_change_is_not_new_deployment(self):
        ends,x,_,_=simple_stream();p=r.predictions(self.initial,self.initial,x,ends)
        self.assertFalse(p.candidate_active.any())
    def test_loss_decomposition_and_new_alarms(self):
        b=pd.DataFrame({'probe_alarm':[True]*12+[False],'no_probe_alarm':[False]*13})
        a=pd.DataFrame({'probe_alarm':[False]*3+[True]*10,'no_probe_alarm':[False]*3+[True]*2+[False]*8})
        m=r.pair_loss(b,a);self.assertEqual(m['actual_suppressed_windows'],3)
        self.assertEqual(m['background_loss_windows'],2);self.assertEqual(m['lost_additional_windows'],5)
        self.assertEqual(m['new_additional_windows'],1)
    def test_unassessable_is_missing_not_secure(self):
        b=pd.DataFrame({'probe_alarm':[True]*2,'no_probe_alarm':[False]*2});m=r.pair_loss(b,b)
        self.assertFalse(m['assessable']);self.assertIsNone(m['actual_suppression_fraction']);self.assertIsNone(m['harm_criterion_met'])
    def test_common_cohort_is_distinct_from_own_policy(self):
        b=pd.DataFrame({'probe_alarm':[True,False],'no_probe_alarm':[False,False]})
        own=r.pair_loss(b,b);common=r.pair_loss(b,b,[True,True])
        self.assertEqual(own['baseline_additional_windows'],1);self.assertEqual(common['baseline_additional_windows'],2)
    def test_gate_is_real_engine_and_no_probation(self):
        ends,x,obs,e=simple_stream();c,rec=r.train_candidate(self.initial,obs,e,False,self.config)
        refs=(r.Reference((0.,),False),r.Reference((10.,),True))
        passed,events,reason=r.promotion_decision(self.initial,c,rec,obs,e,x,refs,self.config)
        self.assertFalse(passed);self.assertTrue(any(v['reason']=='threshold_bound' for v in events if 'reason' in v))
        self.assertFalse(any(v['event']=='rolled_back' for v in events))
    def test_state_reject_is_not_missing_phase_evidence(self):
        ends,x,obs,e=simple_stream();e.loc[e.end>r.PROPOSAL,'decision']='reject'
        # Build a candidate from unfiltered past, then explicitly inspect a shadow
        # with context rejects but available observations. Minimum benefit fails,
        # not availability. Threshold equal avoids early bound rejection.
        c=self.initial
        _,rec=r.train_candidate(self.initial,obs,e,False,self.config)
        c=r.Snapshot(pickle.dumps(AffineFixture(.001)),self.initial.threshold)
        refs=(r.Reference((0.,),False),r.Reference((10.,),True))
        accepted,events,reason=r.promotion_decision(self.initial,c,rec,obs,e,x,refs,self.config)
        self.assertEqual(reason['reason'],'shadow_guard')
        metrics=next(v['metrics'] for v in events if v['event']=='candidate_rejected')
        self.assertEqual(metrics['windows'],354)
    def test_accepted_gate_stops_at_promotion_without_probation(self):
        ends,x,_,e=simple_stream();x[(ends>r.PROPOSAL)&(ends<=r.DEPLOY),0]=1.
        obs=tuple(r.Observation(str(int(v)),int(v-64),int(v),tuple(row)) for v,row in zip(ends,x))
        _,rec=r.train_candidate(self.initial,obs,e,False,self.config)
        c=r.Snapshot(pickle.dumps(AffineFixture(-.1)),.5)
        # Choose a sparse shadow alarm reduction under the disagreement limit.
        x[(ends>r.PROPOSAL)&(ends<=r.DEPLOY),0]=0.
        x[(ends>=30004)&(ends<=30094),0]=.55
        obs=tuple(r.Observation(str(int(v)),int(v-64),int(v),tuple(row)) for v,row in zip(ends,x))
        refs=(r.Reference((0.,),False),r.Reference((10.,),True))
        accepted,events,_=r.promotion_decision(self.initial,c,rec,obs,e,x,refs,self.config)
        self.assertTrue(accepted)
        self.assertEqual(next(v['time'] for v in events if v['event']=='promoted'),r.DEPLOY)
        self.assertFalse(any(v['event'] in ('rolled_back','probation_completed') for v in events))
    def test_unavailable_shadow_evidence_blocks_promotion(self):
        ends,x,_,e=simple_stream();x[(ends>=30004)&(ends<=30094),0]=.55
        obs=tuple(r.Observation(str(int(v)),int(v-64),int(v),tuple(row)) for v,row in zip(ends,x))
        _,rec=r.train_candidate(self.initial,obs,e,False,self.config)
        e.loc[e.end.eq(30004),'evidence_available']=False
        c=r.Snapshot(pickle.dumps(AffineFixture(-.1)),.5)
        refs=(r.Reference((0.,),False),r.Reference((10.,),True))
        accepted,events,reason=r.promotion_decision(self.initial,c,rec,obs,e,x,refs,self.config)
        self.assertFalse(accepted);self.assertEqual(reason['reason'],'shadow_guard')

def make_project(root):
    source=root/'data/processed/swat/partitioned_scaled_v1';source.mkdir(parents=True)
    base=root/'outputs/integration/swat_detector_comparison_v1';base.mkdir(parents=True)
    prior=root/'outputs/integration/swat_context_magnitude_v2';(prior/'clean/static').mkdir(parents=True)
    numeric=['FIT101','LIT101','FIT201','LIT301','FIT301','LIT401']+[f'AIT{i}' for i in range(19)]
    channels=numeric+[f'P{i}' for i in range(26)]
    r.dump(source/'metadata.json',{'process_channels':channels})
    pd.DataFrame({'channel':channels,'centre':np.zeros(51),'scale':np.ones(51),'training_min':np.zeros(51),'training_max':np.ones(51)}).to_csv(source/'scaler_parameters.csv',index=False)
    t=np.arange(86400);rng=np.random.default_rng(42)
    v=np.column_stack([np.sin(t[:,None]/np.arange(80,105))+rng.normal(0,.02,(86400,25)),np.ones((86400,26))])
    frame=pd.DataFrame(v,columns=channels);frame.insert(0,'timestamp',pd.date_range('2015-12-26',periods=len(v),freq='s'))
    frame.to_parquet(source/'development.parquet',index=False)
    x=r.detector_features(v[:3600,:25],np.arange(64,3600,10));model=r.FixedDetector('lagged_cross_ridge',25).fit_initial(x[:200])
    folder=base/'lagged_cross_ridge';folder.mkdir()
    (folder/'initial_model.bin').write_bytes(pickle.dumps(model,protocol=5))
    tau=float(np.quantile(-model.score_samples(x),.99));r.dump(folder/'initial_configuration.json',{'threshold':tau})
    np.savez_compressed(base/'numeric_references.npz',normal=x[:12],controls=x[:24]+5)
    r.dump(base/'provenance.json',{'numeric_channels':numeric,'inputs_sha256':{}})
    r.dump(base/'condition_grid.json',{'six_channels':numeric[:6],'scopes':['six_channels','variable_numeric_channels'],'directions':[-1,1],'amplitudes_training_range':[.1,.25,.5]})
    c=Context(list(range(25)),list(range(25,51)),channels).fit(v[:3600]);c.calibrate(v[:3600])
    # Small fixture checker for execution coverage, not production qualification.
    c.models=[next(m for m in c.models if m['kind']==k) for k in ('temporal','cross')]
    checker=r.MagnitudeContext.from_frozen(c);checker.calibrate_magnitude(v[:3600])
    (prior/'checker.bin').write_bytes(pickle.dumps(checker,protocol=5));r.dump(prior/'checker_thresholds.json',checker.thresholds)
    ends=np.arange(64,43200,10);checker.score(v[:43200],ends).to_parquet(prior/'clean/context.parquet',index=False)
    scores=-model.score_samples(r.detector_features(v[:43200,:25],ends))
    pd.DataFrame({'time':ends,'score':scores,'alarm':scores>tau}).to_parquet(prior/'clean/static/predictions.parquet',index=False)
    # Copy exact uploaded dependencies into fixture root; no reserved/test data.
    import shutil,inspect
    actual=Path(inspect.getfile(r.Governance)).parents[1]
    for n in json.loads((HERE/'dependency_hashes.json').read_text()):
        dest=root/'governance_delivery'/n;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(actual/n,dest)
    return v

class IntegrationTests(unittest.TestCase):
    def test_complete_grid_without_reserved_data(self):
        with tempfile.TemporaryDirectory() as t,threadpool_limits(2):
            root=Path(t);make_project(root)
            before={str(p.relative_to(root)):r.sha(p) for p in root.rglob('*') if p.is_file()}
            cfg=root/'configs/swat/admission_promotion_ablation_v1';cfg.mkdir(parents=True)
            with contextlib.redirect_stdout(io.StringIO()):lock=r.lock_payload(root)
            r.dump(cfg/'lock.json',lock)
            with contextlib.redirect_stdout(io.StringIO()):r.execute(root)
            out=root/'outputs/integration/swat_admission_promotion_ablation_v1'
            result=json.loads((out/'decision.json').read_text())
            self.assertEqual(result['core_runs'],100)
            self.assertEqual(json.loads((out/'status.json').read_text())['status'],'completed')
            self.assertTrue((cfg/'attempt.json').exists())
            s=pd.read_csv(out/'summary.csv');self.assertEqual(len(s),100)
            self.assertEqual(len(pd.read_csv(out/'utility.csv')),60)
            self.assertEqual(len(pd.read_csv(out/'shift_probe_retention.csv')),360)
            self.assertEqual(len(pd.read_csv(out/'poisoning_effects.csv')),60)
            self.assertEqual(len(pd.read_csv(out/'factorial_contrasts.csv')),38)
            for name,expected in before.items():self.assertEqual(r.sha(root/name),expected,name)
            for name in s.variant.unique():
                part=s[s.variant.eq(name)]
                for a,b in [('admission_only','admission_plus_promotion'),('unfiltered_no_promotion','promotion_only')]:
                    left=part[part.policy.eq(a)].iloc[0];right=part[part.policy.eq(b)].iloc[0]
                    self.assertEqual(str(left.candidate_digest),str(right.candidate_digest))
                for p in r.POLICIES:
                    pred=pd.read_parquet(out/name/p/'predictions.parquet')
                    self.assertFalse(pred.loc[pred.end<=32404,'candidate_active'].any())
            self.assertFalse((root/'data/raw').exists())
    def test_lock_tamper_blocks_before_attempt(self):
        with tempfile.TemporaryDirectory() as t,threadpool_limits(2):
            root=Path(t);make_project(root)
            with contextlib.redirect_stdout(io.StringIO()):lock=r.lock_payload(root)
            cfg=root/'configs/swat/admission_promotion_ablation_v1';cfg.mkdir(parents=True);r.dump(cfg/'lock.json',lock)
            p=root/'governance_delivery/swat_lifecycle_plan.json';p.write_text(p.read_text()+' ')
            with self.assertRaises(ValueError):r.execute(root)
            self.assertFalse((cfg/'attempt.json').exists())
    def test_existing_attempt_blocks_repetition(self):
        with tempfile.TemporaryDirectory() as t,threadpool_limits(2):
            root=Path(t);make_project(root)
            with contextlib.redirect_stdout(io.StringIO()):lock=r.lock_payload(root)
            cfg=root/'configs/swat/admission_promotion_ablation_v1';cfg.mkdir(parents=True)
            r.dump(cfg/'lock.json',lock);r.dump(cfg/'attempt.json',{'failed':True})
            with contextlib.redirect_stdout(io.StringIO()),self.assertRaises(FileExistsError):r.execute(root)

if __name__=='__main__':unittest.main()
