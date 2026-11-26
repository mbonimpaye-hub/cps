import json,pickle,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from hai_ridge import Detector
import run_sensitivity as r


class CoreTests(unittest.TestCase):
 def test_offset_and_source_preservation(self):
  x=np.zeros((1000,6));channels=list('abcdef')
  y=r.perturb(x,channels,['b'],{'b':2},100,300)
  self.assertTrue((x==0).all());self.assertTrue((y[100:300,1]==2).all())
  self.assertEqual(np.count_nonzero(y),200)
 def test_full_support_and_no_boundary_crossing(self):
  ends=r.pure_endpoints(1000,100,300)
  self.assertTrue((ends-59>=100).all());self.assertTrue((ends<300).all())
  self.assertEqual(len(ends),15)
 def test_added_suppressed_and_existing_alarms_distinct(self):
  m=r.paired_metrics(np.array([2.,0.,2.,0.]),np.array([0.,2.,2.,0.]),1.)
  self.assertEqual(m['additional_alarm_windows'],1);self.assertEqual(m['suppressed_alarm_windows'],1)
  self.assertEqual(m['additional_alarm_fraction'],.25)
 def test_broad_only_cannot_pass_gate(self):
  rows=[]
  for start in r.PLAN['starts_seconds']:
   for group,scope in [('single_'+c,'single') for c in r.PLAN['single_targets']]+[('six_channels','six'),('broad_channels','broad')]:
    for sign in [-1,1]:rows.append(dict(start_seconds=start,group=group,scope=scope,sign=sign,sensitivity_pass=scope=='broad'))
  self.assertFalse(r.decision(pd.DataFrame(rows))['sensitivity_gate_pass'])
 def test_future_observations_cannot_change_earlier_probe(self):
  rng=np.random.default_rng(3);x=rng.normal(size=(1800,6));m=Detector().fit(x,list('abcdef'))
  e=r.pure_endpoints(len(x),100,300);a=m.components(x,e)[1]
  y=x.copy();y[300:]+=99
  np.testing.assert_array_equal(a,m.components(y,e)[1])


class IntegrationTests(unittest.TestCase):
 def fixture(self,root):
  package=root/'package';package.mkdir();(package/'hai_ridge.py').write_bytes((r.HERE/'hai_ridge.py').read_bytes())
  rng=np.random.default_rng(1);channels=list('abcdef');x=rng.normal(size=(1800,6))
  m=Detector().fit(x,channels);dev=rng.normal(size=(1000,6));ends,scores,_=m.components(dev);tau=float(np.quantile(scores,.99))
  base=root/r.BASE;base.mkdir(parents=True);data=root/r.DATA;data.mkdir(parents=True)
  (base/'detector.pkl').write_bytes(pickle.dumps(m))
  (base/'configuration.json').write_text(json.dumps({'modeled_channels':channels,'threshold':tau}))
  (base/'decision.json').write_text(json.dumps({'clean_alarm_gate_pass':True}))
  (base/'frozen_identity.json').write_text(json.dumps({'environment':r.environment(),'sources':{'hai_ridge.py':r.sha(package/'hai_ridge.py')}}))
  times=pd.date_range('2020-01-01',periods=len(dev),freq='s')
  frame=pd.DataFrame(dev,columns=channels);frame.insert(0,'source_row',np.arange(len(dev)))
  frame.insert(0,'source_file','train3.csv');frame.insert(0,'timestamp',times)
  dest=data/'scaled/development/train3.parquet';dest.parent.mkdir(parents=True);frame.to_parquet(dest,index=False)
  archived=frame.iloc[ends][['timestamp','source_file','source_row']].reset_index(drop=True)
  archived['score']=scores;archived['alarm']=scores>tau;archived.to_parquet(base/'development_scores.parquet',index=False)
  pd.DataFrame({'channel':channels,'training_range':np.ones(6)*4,'scale':np.ones(6)}).to_csv(data/'scaler_parameters.csv',index=False)
  pd.DataFrame([dict(partition='development',source='train3.csv',rows=1000,start_row=0,end_row_exclusive=1000,first_timestamp=str(times[0]),last_timestamp=str(times[-1]))]).to_csv(data/'partition_plan.csv',index=False)
  (data/'summary.json').write_text(json.dumps({'channels':channels}))
  dependencies={str(p.relative_to(root)):r.sha(p) for p in root.rglob('*') if p.is_file() and package not in p.parents}
  (package/'expected_dependencies.json').write_text(json.dumps(dependencies))
  plan=dict(r.PLAN,starts_seconds=[100,400,700],duration_seconds=180,single_targets=['a','c'],six_channels=channels)
  return package,plan
 def test_complete_grid_without_reserved_files_or_refitting(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);package,plan=self.fixture(root)
   before={str(p):r.sha(p) for p in root.rglob('*') if p.is_file()}
   with patch.object(r,'HERE',package),patch.object(r,'PLAN',plan):
    lock=root/'lock.json';r.write_json(lock,r.identity(root))
    with patch.object(Detector,'fit',side_effect=AssertionError('No fitting permitted')):
     r.run(root,root/'out',lock)
    report=pd.read_csv(root/'out/probe_summary.csv');self.assertEqual(len(report),24)
    gate=json.loads((root/'out/decision.json').read_text());self.assertFalse(gate['model_refitted'])
    self.assertTrue(json.loads((root/'out/reproduction.json').read_text())['model_preserved'])
    with self.assertRaises(FileExistsError):r.run(root,root/'out',lock)
   self.assertTrue(all(r.sha(Path(p))==h for p,h in before.items()))
 def test_tamper_stops_before_attempt(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);package,plan=self.fixture(root)
   with patch.object(r,'HERE',package),patch.object(r,'PLAN',plan):
    lock=root/'lock.json';r.write_json(lock,r.identity(root))
    p=root/r.BASE/'detector.pkl';p.write_bytes(p.read_bytes()+b'x')
    with self.assertRaises(ValueError):r.run(root,root/'out',lock)
    self.assertFalse((root/'out_attempt.json').exists())
 def test_failed_reproduction_retains_attempt(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);package,plan=self.fixture(root)
   p=root/r.BASE/'development_scores.parquet';f=pd.read_parquet(p);f.loc[0,'score']+=1;f.to_parquet(p,index=False)
   deps=json.loads((package/'expected_dependencies.json').read_text());deps[str(p.relative_to(root))]=r.sha(p)
   (package/'expected_dependencies.json').write_text(json.dumps(deps))
   with patch.object(r,'HERE',package),patch.object(r,'PLAN',plan):
    lock=root/'lock.json';r.write_json(lock,r.identity(root))
    with self.assertRaises(AssertionError):r.run(root,root/'out',lock)
    self.assertTrue((root/'out_attempt.json').exists());self.assertFalse((root/'out').exists())
    with self.assertRaises(FileExistsError):r.run(root,root/'out',lock)

if __name__=='__main__':unittest.main()
