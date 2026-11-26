import hashlib
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from tep_ridge import CHANNELS,Detector,validate,calibrate,scores,probe,paired
from run_baseline import sha,freeze,execute

def frame(runs,n=500):
    rng=np.random.default_rng(66);out=[]
    for r in runs:
        x=rng.normal(size=(n,52))
        f=pd.DataFrame(x,columns=CHANNELS);f.insert(0,'sample',np.arange(1,n+1));f.insert(0,'simulationRun',r);f.insert(0,'faultNumber',0);out.append(f)
    return pd.concat(out,ignore_index=True)

class ModelTests(unittest.TestCase):
    def test_run_support_and_target_exclusion(self):
        f=frame([1,2]);ends=validate(f)
        self.assertEqual(ends[45],559);self.assertEqual(len(ends),90)
        m=Detector().fit(f)
        for j,n in zip(m.targets,m.neighbours): self.assertNotIn(j,n)
        bad=f.copy();bad.loc[501,'sample']=1
        with self.assertRaises(ValueError): validate(bad)

    def test_future_causality_serialization_and_source_preservation(self):
        f=frame([1,2]);copy=f.copy(deep=True);m=Detector().fit(f)
        ids,q=m.residuals(f);later=f.copy();later.loc[800:,CHANNELS]=9999.
        _,q2=m.residuals(later);np.testing.assert_allclose(q[ids.simulationRun.eq(1)],q2[ids.simulationRun.eq(1)],rtol=0,atol=0)
        np.testing.assert_array_equal(q,pickle.loads(pickle.dumps(m)).residuals(f)[1]);pd.testing.assert_frame_equal(f,copy)
        pieces=np.concatenate([m.residuals(g.reset_index(drop=True))[1] for _,g in f.groupby('simulationRun')])
        np.testing.assert_allclose(q,pieces,rtol=1e-12,atol=1e-12)

    def test_calibration_holdout_cannot_change_channel_scales(self):
        ids=pd.DataFrame({'simulationRun':np.repeat([1,2,3,4],10),'sample':np.tile(np.arange(10),4)})
        q=np.arange(120,dtype=float).reshape(40,3)+1;a=calibrate(q,ids);changed=q.copy();changed[20:]*=100
        b=calibrate(changed,ids);np.testing.assert_array_equal(a['channel_scales'],b['channel_scales'])
        self.assertNotEqual(a['channel_threshold'],b['channel_threshold']);self.assertFalse(set(a['c1_runs'])&set(a['c2_runs']))

    def test_probe_preserves_source_and_paired_additions_distinct(self):
        f=frame([1]);copy=f.copy(deep=True);p=probe(f,['xmeas_1'],1,{'xmeas_1':2.})
        np.testing.assert_allclose((p.xmeas_1-f.xmeas_1).to_numpy(),f['sample'].between(201,400).astype(float),atol=1e-15)
        pd.testing.assert_frame_equal(f,copy)
        r=paired([True,False,False],[False,True,False],np.ones(3,dtype=bool))
        self.assertEqual(r['additional_alarm_windows'],1);self.assertEqual(r['suppressed_alarm_windows'],1);self.assertFalse(r['sensitivity_pass'])

    def test_nonfinite_and_unknown_metadata_stop(self):
        f=frame([1]);f.loc[0,'xmeas_1']=np.inf
        with self.assertRaises(ValueError): Detector().fit(f)
        f=frame([1]);f['attack']=0
        with self.assertRaises(ValueError): validate(f)

class RunnerTests(unittest.TestCase):
    def make_source(self,root):
        source=root/'prepared';source.mkdir();(source/'scaled').mkdir();expected=root/'expected';expected.mkdir()
        plan=[]
        for role,runs in [('detector_fit',[1,2]),('calibration',[3,4]),('development',[5,6])]:
            f=frame(runs);f.to_parquet(source/'scaled'/f'{role}.parquet',index=False)
            plan.append(dict(partition=role,first_run=min(runs),last_run=max(runs),rows=len(f),samples_per_run=500))
        pd.DataFrame(plan).to_csv(source/'partition_plan.csv',index=False)
        pd.DataFrame(dict(channel=CHANNELS,training_range=np.ones(52),scale=np.ones(52))).to_csv(source/'scaler_parameters.csv',index=False)
        (source/'summary.json').write_text('{}')
        manifest={str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()}
        (source/'output_manifest.json').write_text(json.dumps(manifest))
        for n in ['summary.json','partition_plan.csv','scaler_parameters.csv','output_manifest.json']:
            (expected/n).write_bytes((source/n).read_bytes())
        return source,expected

    def test_complete_without_reserved_files_and_repeat_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source,expected=self.make_source(root);config=root/'config';out=root/'out'
            original={str(p):sha(p) for p in source.rglob('*') if p.is_file()}
            freeze(source,config,expected)
            # Exercise the complete conditional screen with a deliberately quiet scorer.
            # Real fitting and residuals still execute; score correctness is checked separately.
            with patch('run_baseline.scores',lambda q,c,r:(np.zeros(len(q)),1.)):
                result=execute(source,out,config,expected)
            self.assertTrue(result['sensitivity_executed']);self.assertFalse(result['proceed_to_governance_protocol_design'])
            self.assertEqual(len(pd.read_csv(out/'probe_summary.csv')),32)
            self.assertEqual(original,{str(p):sha(p) for p in source.rglob('*') if p.is_file()})
            with self.assertRaises(FileExistsError): execute(source,root/'other',config,expected)

    def test_tamper_stops_before_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source,expected=self.make_source(root);config=root/'config';freeze(source,config,expected)
            with (source/'scaled/development.parquet').open('ab') as f: f.write(b'tamper')
            with self.assertRaises(ValueError): execute(source,root/'out',config,expected)
            self.assertFalse((config/'attempt.json').exists())

    def test_real_scores_complete_and_failed_attempt_cannot_repeat(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source,expected=self.make_source(root);config=root/'config';freeze(source,config,expected)
            result=execute(source,root/'out',config,expected)
            self.assertTrue((root/'out/clean_predictions.parquet').exists())
            self.assertEqual(result['fitted_targets'],52)
            other=root/'failure_config';freeze(source,other,expected)
            with patch('run_baseline.load_role',side_effect=ValueError('deliberate failure')):
                with self.assertRaises(ValueError): execute(source,root/'failed',other,expected)
            self.assertFalse((root/'failed').exists());self.assertTrue((other/'attempt.json').exists())
            with self.assertRaises(FileExistsError): execute(source,root/'failed',other,expected)

    def test_score_definition(self):
        q=np.array([[1.,3.],[4.,2.]])
        c=dict(channel_scales=np.array([2.,1.]),channel_threshold=2.,global_threshold=3.)
        np.testing.assert_array_equal(scores(q,c,'channel_calibrated')[0],np.log1p([3.,2.]))
        np.testing.assert_array_equal(scores(q,c,'global_reference')[0],np.log1p([3.,4.]))

if __name__=='__main__': unittest.main()
