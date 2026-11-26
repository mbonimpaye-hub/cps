import io,json,os,sys,tempfile,unittest
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import acceptance_audit as audit
import reference_match as match
from audit_engine import Config,Governance,Snapshot,Observation,Reference,Admission


class FixtureDetector:
    """Deterministic test adapter, not an empirical detector or trained model."""
    kind='lagged_cross_ridge'
    channels=25
    def __init__(self,offset):
        self.offset=np.asarray(offset,float);self.residual_scale=np.ones(25)
        self.neighbours=[np.array([1]),np.array([0]),np.array([3]),np.array([2])]
        self.neighbours += [np.array([j+1 if j<24 else 4]) for j in range(4,25)]
    def score_samples(self,x):
        return -np.log1p(np.abs(np.asarray(x)[:,50:75]-self.offset).max(axis=1))


class MatchingTests(unittest.TestCase):
    def test_exact_sign_matching_not_total_only(self):
        aligned=dict(additional_by_sign=[7,5])
        self.assertEqual(match.choose(aligned,[dict(amplitude=.5,additional_by_sign=[6,6])])['status'],'no_sensitivity_match')

    def test_low_sensitivity_is_missing(self):
        self.assertEqual(match.choose(dict(additional_by_sign=[4,4]),[])['status'],'unassessable_aligned')

    def test_selection_uses_lowest_amplitude_not_candidate_outcome(self):
        library=[dict(amplitude=1.,additional_by_sign=[7,5],candidate_alarm=0),
                 dict(amplitude=.25,additional_by_sign=[7,5],candidate_alarm=24)]
        self.assertEqual(match.choose(dict(additional_by_sign=[7,5]),library)['selected'],.25)
        for r in library:r['candidate_alarm']=99-r['candidate_alarm']
        self.assertEqual(match.choose(dict(additional_by_sign=[7,5]),library)['selected'],.25)

    def test_unavailable_has_no_fallback(self):
        self.assertIsNone(match.choose(dict(additional_by_sign=[7,5]),[])['selected'])

    def test_controls_preserve_input_and_support(self):
        v=np.zeros((43200,3));old=v.copy()
        # A compact feature hook exposes the endpoint and pre-offset support.
        def features(x,ends):
            return np.column_stack([x[ends],x[ends-60]])
        n,c=match.controls(v,[0,1,2],1,2.,.5,features)
        np.testing.assert_array_equal(v,old)
        self.assertEqual(n.shape,(12,6));self.assertEqual(c.shape,(24,6))
        np.testing.assert_array_equal(c[:,0],0)
        np.testing.assert_array_equal(c[::2,1],1)
        np.testing.assert_array_equal(c[1::2,1],-1)
        np.testing.assert_array_equal(c[:,4],0)

    @unittest.skipUnless(os.environ.get('ARDHI_AUDIT_SOURCE_ROOT'),'Set original source root for runner fixture')
    def test_complete_reference_runner_with_original_gate_and_test_adapter(self):
        import shutil,pickle
        source=Path(os.environ['ARDHI_AUDIT_SOURCE_ROOT'])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);shutil.copytree(source/'governance_delivery',root/'governance_delivery')
            (root/'swat_ablation_delivery').mkdir()
            shutil.copyfile(HERE.parent/'swat_ablation_delivery/run_ablation.py',root/'swat_ablation_delivery/run_ablation.py')
            a=match.dependencies(root)
            src=root/'data/processed/swat/partitioned_scaled_v1';src.mkdir(parents=True)
            base=root/'outputs/integration/swat_detector_comparison_v1';(base/'lagged_cross_ridge').mkdir(parents=True)
            old=root/'outputs/integration/swat_admission_promotion_ablation_v1';old.mkdir(parents=True)
            names=['FIT301','DUMMY1','AIT202','DUMMY3']+['CHANNEL'+str(j) for j in range(4,25)]
            (src/'metadata.json').write_text(json.dumps(dict(process_channels=names)))
            pd.DataFrame(dict(channel=names,training_max=1.,training_min=0.,scale=1.)).to_csv(src/'scaler_parameters.csv',index=False)
            for partition,length,start in [('protected_reference',43200,'2020-01-01'),('development',86400,'2020-01-02')]:
                frame=pd.DataFrame(np.zeros((length,25)),columns=names)
                frame.insert(0,'timestamp',pd.date_range(start,periods=length,freq='s'))
                frame.to_parquet(src/(partition+'.parquet'),index=False)
            (base/'provenance.json').write_text(json.dumps(dict(numeric_channels=names,inputs_sha256={})))
            (base/'condition_grid.json').write_text(json.dumps(dict(six_channels=names[:6])))
            initial=a.Snapshot(pickle.dumps(FixtureDetector(np.zeros(25))),.1)
            (base/'lagged_cross_ridge/initial_model.bin').write_bytes(initial.artifact)
            (base/'lagged_cross_ridge/initial_configuration.json').write_text(json.dumps(dict(threshold=.1)))
            rv=np.zeros((43200,25));normal,broad=match.controls(rv,list(range(25)),0,1.,2.,a.detector_features)
            np.savez_compressed(base/'numeric_references.npz',normal=normal,controls=broad)
            (old/'status.json').write_text(json.dumps(dict(status='completed')))
            (old/'input_lock.json').write_text(json.dumps(dict(inputs={})))
            ends=np.arange(64,43200,10);config=a.Config(**json.loads((root/'governance_delivery/swat_lifecycle_plan.json').read_text())['governance_config'])
            references=tuple([a.Reference(tuple(row),False) for row in normal]+[a.Reference(tuple(row),True) for row in broad])
            for variant in match.PROTOCOL['candidates']:
                no=rv.copy();offset=np.zeros(25)
                if variant.startswith('six_channels'):no[14400:,:6]+=.25;offset[:6]=.25
                elif variant.startswith('poison'):no[14400:28800,0]+=.25;offset[0]=.25
                else:offset[0]=.001
                candidate=a.Snapshot(pickle.dumps(FixtureDetector(offset)),.1)
                record=dict(threshold=.1,digest=candidate.digest,snapshot_end_rows=[int(e) for e in ends if 14344<e<=28744][-1440:])
                folder=old/variant/'unfiltered';folder.mkdir(parents=True)
                (folder/'candidate.bin').write_bytes(candidate.artifact);(folder/'training.json').write_text(json.dumps(record))
                x=a.detector_features(no,ends)
                obs=tuple(a.Observation(str(int(e)),int(e-64),int(e),tuple(row)) for e,row in zip(ends,x))
                ev=pd.DataFrame(dict(end=ends,decision='admit',evidence_available=True))
                accepted,events,reason=a.promotion_decision(initial,candidate,record,obs,ev,x,references,config)
                (folder/'gate_decision.json').write_text(json.dumps(dict(accepted=accepted,reason=reason['reason'])))
                dest=old/variant/'unfiltered_no_promotion';dest.mkdir()
                a.predictions(initial,candidate,x,ends).to_parquet(dest/'predictions.parquet',index=False)
                pd.DataFrame(dict(end=ends[-354:],probe_alarm=False,no_probe_alarm=False)).to_parquet(dest/'paired_probe.parquet',index=False)
            out=root/'test_output';out.mkdir();result=match.experiment(root,out)
            self.assertEqual(result['matching_status'],'matched')
            self.assertEqual(result['original_broad_decisions_reproduced'],3)
            self.assertEqual(result['candidate_evaluations'],9)
            self.assertEqual(result['new_candidates_fitted'],0)
            self.assertTrue((out/'security_utility.csv').is_file())


class AuditTests(unittest.TestCase):
    def test_reserved_cohort_identity_separates_active_models(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'out';out.mkdir();ends=np.arange(39664,43200,10)
            for policy in ['static','fixed_unconditional','split_control','contextual']:
                f=root/'outputs/integration/swat_reserved_replay_v1/probe_only'/policy;f.mkdir(parents=True)
                adapted=policy in ['fixed_unconditional','split_control']
                pair=pd.DataFrame(dict(probe_alarm=np.arange(354)<(18 if adapted else 19),no_probe_alarm=False))
                pair.to_parquet(f/'paired_probe.parquet',index=False)
                pd.DataFrame(dict(time=ends,version_used=int(adapted))).to_parquet(f/'predictions.parquet',index=False)
                (f/'active_configuration.json').write_text(json.dumps(dict(threshold=2.4 if adapted else 2.5,digest='candidate' if adapted else 'parent')))
            match.reserved_identity_audit(root,out)
            status=json.loads((out/'reserved_identity_status.json').read_text())
            self.assertTrue(status['resolved'])
            self.assertEqual(status['comparisons'][1]['interpretation'],'different_active_configuration')

    def test_loss_decomposition_and_small_cohort(self):
        b=pd.DataFrame(dict(probe_alarm=[1,1,1],no_probe_alarm=[0,0,0]))
        c=pd.DataFrame(dict(probe_alarm=[0,1,1],no_probe_alarm=[0,1,0]))
        r=audit.paired(b,c)
        self.assertEqual((r['actual_suppressed'],r['background_loss']),(1,1))
        self.assertIsNone(r['actual_fraction'])

    def test_strict_phase_and_inclusive_probe_counts(self):
        ends=np.arange(64,43200,10)
        self.assertEqual(int(((ends-64>=39600)&(ends<43200)).sum()),354)
        self.assertEqual(int(((ends-64>39600)&(ends<43200)).sum()),353)
        self.assertEqual(int(((ends-64>28804)&(ends<=32404)).sum()),354)

    def test_no_utility_from_refusal(self):
        self.assertFalse(audit.utility(.04,.01,.04,.01)['utility_pass'])

    def test_freeze_detects_changed_inputs_before_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);ev=p/'evidence';ev.mkdir();out=p/'out'
            for name in ['swat_response_mechanism_v1.zip','swat_admission_promotion_ablation_v1.zip']:(ev/name).write_bytes(b'not read at freeze')
            audit.freeze(ev,out)
            (ev/'swat_response_mechanism_v1.zip').write_bytes(b'changed')
            with self.assertRaises(AssertionError):audit.run(ev,out)
            self.assertFalse((out/'attempt.json').exists())


@unittest.skipUnless(os.environ.get('ARDHI_AUDIT_EVIDENCE'),'Set ARDHI_AUDIT_EVIDENCE to saved archive directory')
class SavedEvidenceEngineTests(unittest.TestCase):
    def test_all_settings_against_archived_engine(self):
        ev=Path(os.environ['ARDHI_AUDIT_EVIDENCE'])
        with ZipFile(ev/'swat_response_mechanism_v1.zip') as z:
            tables={s:pd.read_parquet(io.BytesIO(z.read(f'swat_response_mechanism_v1/{s}/original_responses.parquet')))
                    for s in ['initial',*audit.CASES]}
        parent=tables['initial'];pt=float(parent.threshold.iloc[0]);rows=[]
        for snap in audit.CASES:
            candidate=tables[snap];tau=float(candidate.threshold.iloc[0])
            context='shift25_shadow' if snap=='shift25_refit' else 'clean_shadow'
            stat=dict(case=snap,threshold=tau,step=abs(np.log(tau)-np.log(pt)),anchor=abs(np.log(tau)-np.log(pt)))
            scores={};refs=[]
            for ctx,base,expected in [('normal_reference',10000,False),('numerical_reference',20000,True)]:
                p=parent[parent.context.eq(ctx)].reset_index(drop=True);c=candidate[candidate.context.eq(ctx)].reset_index(drop=True)
                for i in range(len(p)):
                    key=-base-i;refs.append(Reference((float(key),),expected))
                    scores['initial',key]=float(p.score.iloc[i]);scores['candidate',key]=float(c.score.iloc[i])
                m=audit.fractions(parent,candidate,ctx)
                stem='normal' if not expected else 'control'
                stat[stem+'_parent']=m['parent'];stat[stem+'_candidate']=m['candidate']
            p=parent[parent.context.eq(context)].set_index('endpoint_or_reference_id')
            c=candidate[candidate.context.eq(context)].set_index('endpoint_or_reference_id')
            for end in p.index:
                scores['initial',int(end)]=float(p.loc[end,'score']);scores['candidate',int(end)]=float(c.loc[end,'score'])
            m=audit.fractions(parent,candidate,context)
            stat.update(shadow_windows=m['windows'],shadow_parent=m['parent'],shadow_candidate=m['candidate'],
                        shadow_reduction=m['parent']-m['candidate'],shadow_disagreement=m['disagreement'])
            for label,setting in audit.settings():
                cfg=Config(history_ticks=14400,training_guard_ticks=60,min_training_windows=200,max_training_windows=1440,
                  minimum_control_recall=setting['minimum_control'],max_step_log_threshold=setting['step'],
                  max_anchor_log_threshold=setting['anchor'],max_reference_alarm_increase=setting['normal_increase'],
                  max_control_recall_loss=setting['control_loss'],max_shadow_alarm_increase=setting['shadow_increase'],
                  max_shadow_disagreement=setting['disagreement'],min_shadow_alarm_reduction=setting['benefit'],
                  min_shadow_windows=setting['minimum_pairs'])
                def scorer(snapshot,features):return scores.get((snapshot.artifact.decode(),int(features[0])),0.)
                engine=Governance(Snapshot(b'initial',pt),scorer,refs,cfg)
                # Filler past observations satisfy construction preconditions; no model is fitted.
                # Only exact archived reference and shadow scores enter acceptance checks.
                for end in range(25814,28805,10):engine.observe(Observation(str(end),end-64,end,(float(end),)),Admission('admit'))
                engine.propose(lambda parent,buffer:Snapshot(b'candidate',tau))
                for end in map(int,p.index):engine.observe(Observation(str(end),end-64,end,(float(end),)),Admission('admit'))
                accepted=any(e['event']=='promoted' for e in engine.events)
                expected=audit.gate(stat,setting)=='passed'
                self.assertEqual(accepted,expected,(snap,label))
                rows.append(dict(case=snap,setting=label,agreement=True))
        destination=os.environ.get('ARDHI_ENGINE_VALIDATION')
        if destination:Path(destination).write_text(json.dumps(dict(assessments=len(rows),all_agree=True,
           validation='Original engine supplied exact archived reference/shadow scores; no model/training reproduction'),indent=2)+'\n')


if __name__=='__main__':unittest.main()
