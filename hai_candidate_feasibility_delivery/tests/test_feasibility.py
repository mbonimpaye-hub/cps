import copy,json,pickle,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from hai_ridge import Detector
from feasibility import PLAN,schedule,refit,score,intervene,effects,summarize
from run_feasibility import process_episode,run

CHANNELS=PLAN['six_channels']

def fixture(n=86400):
    rng=np.random.default_rng(123)
    return rng.normal(size=(n,6))

def model():return Detector().fit(fixture(6000),CHANNELS)

class CoreTests(unittest.TestCase):
    def test_fixed_schedule_purges_overlap_and_equal_budget(self):
        ends,fit,hold=schedule(86400)
        self.assertEqual(len(fit),2000);self.assertEqual(len(hold),715)
        self.assertLess(fit.max(),hold.min()-59);self.assertLess(hold.max(),36000)
        with self.assertRaises(ValueError):schedule(1000)

    def test_future_probe_cannot_change_candidate_or_threshold(self):
        x=fixture();m=model();before=pickle.dumps(m);_,fit,hold=schedule(len(x));scales=np.ones(6)
        a,ta=refit(m,x,fit,hold,scales)
        changed=x.copy();changed[36000:]+=1000
        b,tb=refit(m,changed,fit,hold,scales)
        self.assertEqual(ta,tb)
        for ma,mb in zip(a.models,b.models):
            np.testing.assert_array_equal(ma[-1].coef_,mb[-1].coef_);self.assertEqual(ma[-1].intercept_,mb[-1].intercept_)
        self.assertEqual(before,pickle.dumps(m));np.testing.assert_array_equal(a.scales,m.scales)
        self.assertEqual(a.neighbours,m.neighbours)

    def test_probe_support_excluded_from_training_and_source_unchanged(self):
        x=fixture();original=x.copy();ranges={c:2. for c in CHANNELS};_,fit,hold=schedule(len(x))
        for kind in ['clean','shift','poison']:
            a=intervene(x,CHANNELS,ranges,kind);b=intervene(x,CHANNELS,ranges,kind,1)
            np.testing.assert_array_equal(a[:36000],b[:36000])
        poisoned=intervene(x,CHANNELS,ranges,'poison')
        np.testing.assert_array_equal(poisoned[36000:],x[36000:]);np.testing.assert_array_equal(x,original)

    def test_background_losses_and_actual_suppression_separate(self):
        r=effects([0,0,0,0],[1,1,1,0],[0,1,0,0],[0,1,1,1],minimum=1)
        self.assertEqual(r['actual_suppressed_windows'],1);self.assertEqual(r['background_loss_windows'],1)
        self.assertEqual(r['retained_windows'],1);self.assertEqual(r['new_additional_windows'],1)
        self.assertEqual(r['paired_lost_windows'],2)
        r=effects([0],[0],[0],[0]);self.assertFalse(r['assessable']);self.assertIsNone(r['actual_suppression_fraction'])

    def test_difference_in_changes_and_static_utility_zero(self):
        e=np.arange(59,86400,10);n=len(e);p={'ends':e}
        for policy in ['static','unconditional']:
            for kind in ['clean','shift','poison']:
                for sign in [0,1,-1]:p[(policy,kind,sign)]=np.zeros(n,dtype=bool)
        utility=(e-59>=43200)&(e<50400);p[('static','shift',0)][utility]=True
        rows=summarize(p,1)
        s=next(r for r in rows if r['policy']=='static');u=next(r for r in rows if r['policy']=='unconditional')
        self.assertEqual(s['difference_in_changes'],0);self.assertEqual(u['difference_in_changes'],1)
        self.assertFalse(u['joint_shift_pass']) # no detectable retention cohort

    def test_transition_predictions_parent_before_common_activation(self):
        x=fixture();m=model();original=pickle.dumps(m)
        with tempfile.TemporaryDirectory() as d:
            metrics,clean,training,p,ids=process_episode(m,x,CHANNELS,{c:2. for c in CHANNELS},np.ones(6),2.,1,Path(d))
            before=p[p.local_endpoint<39600]
            a=before[before.policy.eq('static')].reset_index(drop=True)
            b=before[before.policy.eq('unconditional')].reset_index(drop=True)
            np.testing.assert_array_equal(a.alarm,b.alarm);np.testing.assert_array_equal(a.score,b.score)
            self.assertEqual(len(training),3);self.assertTrue(all(r['fit_windows']==2000 for r in training))
            self.assertEqual(original,pickle.dumps(m));self.assertEqual(len(metrics),4)

class RunnerTests(unittest.TestCase):
    def test_complete_real_refits_without_reserved_data_and_repeat_block(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data=root/'data/processed/hai/prepared_v2';base=root/'outputs/pilots/hai_ridge_baseline_v1';cal=root/'outputs/integration/hai_calibration_comparison_v1'
            (data/'scaled/development').mkdir(parents=True);base.mkdir(parents=True);cal.mkdir(parents=True)
            n=259200;x=fixture(n);f=pd.DataFrame(x,columns=CHANNELS)
            f.insert(0,'source_row',np.arange(n));f.insert(0,'source_file','train3.csv');f.insert(0,'timestamp',pd.date_range('2020-08-04',periods=n,freq='s'))
            f.to_parquet(data/'scaled/development/train3.parquet',index=False)
            (data/'summary.json').write_text(json.dumps(dict(channels=CHANNELS)))
            pd.DataFrame([dict(partition='development',rows=n,source='train3.csv',start_row=0,end_row_exclusive=n,
                first_timestamp=str(f.timestamp.iloc[0]),last_timestamp=str(f.timestamp.iloc[-1]))]).to_csv(data/'partition_plan.csv',index=False)
            pd.DataFrame(dict(channel=CHANNELS,training_range=np.ones(6)*2,scale=np.ones(6))).to_csv(data/'scaler_parameters.csv',index=False)
            (base/'detector.pkl').write_bytes(pickle.dumps(model()))
            pd.DataFrame(dict(channel=CHANNELS,calibration1_q99_scale=np.ones(6))).to_csv(cal/'channel_calibration.csv',index=False)
            (cal/'calibration.json').write_text(json.dumps(dict(thresholds=dict(channel_calibrated=2.))))
            lock=root/'lock.json';lock.write_text('{"synthetic":true}')
            with patch('run_feasibility.identity',return_value={'synthetic':True}):
                out=root/'out';run(root,out,lock)
                self.assertEqual(len(list((out/'candidates').glob('*.pkl'))),9)
                self.assertEqual(len(pd.read_csv(out/'security_utility.csv')),12)
                self.assertFalse(json.loads((out/'decision.json').read_text())['promotion_guards_evaluated'])
                with self.assertRaises(FileExistsError):run(root,root/'other',lock)

    def test_identity_mismatch_stops_before_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);lock=root/'lock.json';lock.write_text('{}');out=root/'out'
            with patch('run_feasibility.identity',return_value={'changed':True}):
                with self.assertRaises(ValueError):run(root,out,lock)
            self.assertFalse((root/'out_attempt.json').exists())
            self.assertFalse((root/'attempt.json').exists())

    def test_failed_attempt_retained_and_blocks_second_run(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);lock=root/'lock.json';lock.write_text('{"synthetic":true}');out=root/'out'
            with patch('run_feasibility.identity',return_value={'synthetic':True}):
                with self.assertRaises(FileNotFoundError):run(root,out,lock)
                self.assertFalse(out.exists());self.assertTrue((root/'attempt.json').exists())
                with self.assertRaises(FileExistsError):run(root,out,lock)

if __name__=='__main__':unittest.main()
