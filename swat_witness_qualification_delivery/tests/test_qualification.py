from pathlib import Path
import contextlib
import hashlib
import io
import json
import pickle
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import run_qualification as q


def matrix(n=1000,c=25):
    rng=np.random.default_rng(18)
    signal=np.sin(np.arange(n)/19)+np.cos(np.arange(n)/37)
    return signal[:,None]*np.linspace(.5,2,c)+rng.normal(scale=.03,size=(n,c))


class WitnessTests(unittest.TestCase):
    def test_groups_are_disjoint_and_exclude_target_and_constants(self):
        x=matrix();x[:,4]=3.14
        for j in range(25):
            groups=q.choose_groups(x,j);flat=sum(groups,[])
            self.assertEqual(len(flat),15);self.assertEqual(len(set(flat)),15)
            self.assertNotIn(j,flat);self.assertNotIn(4,flat)

    def test_stable_ties_preserve_schema_order(self):
        x=np.tile(np.arange(100,dtype=float)[:,None],(1,25))
        self.assertEqual(q.choose_groups(x,0),[list(range(1,6)),list(range(6,11)),list(range(11,16))])

    def test_insufficient_inputs_not_silently_reduced(self):
        self.assertEqual(q.choose_groups(matrix(c=15),0),[])

    def test_holdout_does_not_select_neighbours(self):
        x=matrix();y=x.copy();y[700:]*=-100
        self.assertEqual(q.choose_groups(x[:700],2),q.choose_groups(y[:700],2))

    def test_current_previous_order_and_target_exclusion(self):
        x=np.arange(40,dtype=float).reshape(10,4)
        inp,target=q.xy(x,0,[1,3])
        np.testing.assert_array_equal(inp[0],[5,7,1,3])
        np.testing.assert_array_equal(target,x[1:,0])

    def test_constant_target_is_unqualified(self):
        x=matrix();x[:,0]=3.14
        with threadpool_limits(2):models,records,targets=q.fit_witnesses(x,[str(i) for i in range(25)])
        self.assertNotIn(0,models)
        self.assertEqual(int(records.loc[records.target.eq('0'),'qualified'].sum()),0)

    def test_validation_failure_is_not_replaced_by_next_group(self):
        x=matrix();x[700:,0]*=-1
        with threadpool_limits(2):models,records,targets=q.fit_witnesses(x,[str(i) for i in range(25)])
        self.assertNotIn(0,models)
        expected=q.choose_groups(x[:700],0)
        actual=records.loc[records.target.eq('0'),'neighbours'].tolist()
        self.assertEqual(actual,[','.join(str(j) for j in g) for g in expected])

    def test_calibration_holdout_does_not_change_envelopes(self):
        x=matrix();names=[str(i) for i in range(25)]
        with threadpool_limits(2):
            models,_,_=q.fit_witnesses(x,names)
            cal=matrix(1000);altered=cal.copy();altered[500:]+=100
            a=pickle.loads(pickle.dumps(models));b=pickle.loads(pickle.dumps(models))
            ca,_,_=q.calibrate(a,cal,names);cb,_,_=q.calibrate(b,altered,names)
        np.testing.assert_array_equal(ca.epsilon,cb.epsilon)

    def test_future_changes_leave_earlier_votes_unchanged(self):
        x=matrix();w={'group':[1,2,3,4,5],'model':make_pipeline(StandardScaler(),Ridge()).fit(*q.xy(x,0,[1,2,3,4,5]))}
        y=x.copy();y[800:]+=90
        e,a,va=q.window_residuals(x,0,w);_,b,vb=q.window_residuals(y,0,w)
        np.testing.assert_array_equal(a[e<800],b[e<800])

    def test_missing_input_is_unavailable(self):
        x=matrix();w={'group':[1,2,3,4,5],'model':make_pipeline(StandardScaler(),Ridge()).fit(*q.xy(x,0,[1,2,3,4,5]))}
        x[:,1]=np.nan
        _,_,valid=q.window_residuals(x,0,w)
        self.assertFalse(valid.any())

    def test_state_novelty_blocks_support(self):
        h=np.ones((1000,2));x=h.copy();x[100:200,1]=2
        mask=q.state_support(h,x);ends=np.arange(64,1000,10)
        self.assertFalse(mask[(ends>=100)&(ends<200)].any())


def project(root,constant):
    source=root/'data/processed/swat/partitioned_scaled_v1';source.mkdir(parents=True)
    numeric=q.SIX+[f'N{i}' for i in range(19)];states=[f'S{i}' for i in range(26)]
    q.save_json(source/'metadata.json',{'process_channels':numeric+states})
    pd.DataFrame({'channel':numeric+states,'scale':1}).to_csv(source/'scaler_parameters.csv',index=False)
    p=root/'outputs/integration/swat_detector_comparison_v1';p.mkdir(parents=True)
    q.save_json(p/'provenance.json',{'numeric_channels':numeric})
    for i,name in enumerate(['context_fit','calibration']+([] if constant else ['development'])):
        x=matrix(86400)
        if constant:x[:,0]=3.14
        f=pd.DataFrame(x,columns=numeric)
        for s in states:f[s]=1.
        f.insert(0,'timestamp',pd.date_range(pd.Timestamp('2015-12-24')+pd.Timedelta(days=i),periods=86400,freq='s'))
        f.to_parquet(source/f'{name}.parquet',index=False)
    return source


class RunnerTests(unittest.TestCase):
    def test_failed_qualification_stops_before_development_read(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);source=project(root,True)
            before={p.name:q.sha(p) for p in source.iterdir()}
            original=pd.read_parquet
            def guard(path,*a,**kw):
                self.assertIn(Path(path).name,['context_fit.parquet','calibration.parquet'])
                return original(path,*a,**kw)
            with patch.object(pd,'read_parquet',side_effect=guard),contextlib.redirect_stdout(io.StringIO()):out=q.run(root)
            result=json.loads((out/'summary.json').read_text())
            self.assertTrue(result['branch_closed']);self.assertFalse(result['development_telemetry_read'])
            self.assertEqual(result['decision_reason'],'insufficient_qualified_targets')
            self.assertEqual(before,{p.name:q.sha(p) for p in source.iterdir()})

    def test_success_path_runs_only_clean_availability_without_detector(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);project(root,False)
            with contextlib.redirect_stdout(io.StringIO()):out=q.run(root)
            result=json.loads((out/'summary.json').read_text())
            self.assertEqual(result['all_three_qualified_targets'],25)
            self.assertTrue(result['development_telemetry_read'])
            self.assertFalse(result['adaptation_executed'])
            self.assertFalse(result['reserved_test_telemetry_read'])
            self.assertTrue((out/'clean_development_availability.csv').is_file())
            self.assertEqual(len(pd.read_csv(out/'witness_qualification.csv')),75)


if __name__=='__main__':unittest.main()
