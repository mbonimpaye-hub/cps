import json,pickle,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from hai_ridge import Detector,endpoints
from calibration_rules import calibration_masks,calibrate,score_rules,paired
import run_comparison as r

class CalibrationTests(unittest.TestCase):
 def test_exact_real_support_purging(self):
  rows=90720+endpoints(90720);a,b,boundary=calibration_masks(rows,90720,90720)
  self.assertEqual(boundary,136080);self.assertEqual(int(a.sum()),4531);self.assertEqual(int(b.sum()),4531)
  self.assertEqual(int((~(a|b)).sum()),5);self.assertLess(rows[a].max(),(rows[b]-59).min())
 def test_second_half_cannot_change_channel_scales(self):
  g=np.random.default_rng(0);q=np.abs(g.normal(size=(500,6)));a=np.arange(500)<240;b=np.arange(500)>=250
  c=calibrate(q,a,b,2.);q2=q.copy();q2[b]*=10;d=calibrate(q2,a,b,2.)
  np.testing.assert_array_equal(c['channel_scales'],d['channel_scales'])
  self.assertNotEqual(c['thresholds']['matched_global'],d['thresholds']['matched_global'])
 def test_both_global_rules_have_identical_scores(self):
  q=np.ones((500,6));a=np.arange(500)<240;b=np.arange(500)>=250;c=calibrate(q,a,b,2.)
  scores=score_rules(q,c);np.testing.assert_array_equal(scores['archived_global'],scores['matched_global'])
 def test_zero_scale_floor_finite_and_masks_overlap_fail(self):
  q=np.zeros((500,6));a=np.arange(500)<240;b=np.arange(500)>=250;c=calibrate(q,a,b,2.)
  self.assertTrue(np.isfinite(score_rules(q,c)['channel_calibrated']).all())
  with self.assertRaises(ValueError):calibrate(q,a,a,2.)
 def test_background_alarms_do_not_count_as_additional(self):
  p=paired(np.array([2.,0.,2.,0.]),np.array([2.,2.,0.,0.]),1.)
  self.assertEqual(p['additional_alarm_windows'],1);self.assertEqual(p['suppressed_alarm_windows'],1)
 def test_probe_preserves_source_and_fixed_budget(self):
  x=np.zeros((1000,6));c=list('abcdef');par=pd.DataFrame({'training_range':np.ones(6)*4,'scale':np.ones(6)},index=c)
  y=r.perturb(x,c,['a'],par,100,200,1)
  self.assertTrue((x==0).all());self.assertEqual(np.count_nonzero(y),100);self.assertTrue((y[100:200,0]==2).all())

class IntegrationTests(unittest.TestCase):
 def fixture(self,root):
  package=root/'package';package.mkdir();(package/'hai_ridge.py').write_bytes((r.HERE/'hai_ridge.py').read_bytes())
  base=root/r.BASE;base.mkdir(parents=True);data=root/r.DATA;data.mkdir(parents=True)
  channels=list('abcdef');g=np.random.default_rng(2);model=Detector().fit(g.normal(size=(1800,6)),channels)
  _,_,q=model.components(g.normal(size=(2400,6)));ce=500+endpoints(2400);tau=float(np.quantile(np.log1p(q.max(axis=1)),.99,method='higher'))
  (base/'detector.pkl').write_bytes(pickle.dumps(model))
  (base/'configuration.json').write_text(json.dumps({'modeled_channels':channels,'threshold':tau}))
  (base/'decision.json').write_text(json.dumps({'clean_alarm_gate_pass':True}))
  (base/'frozen_identity.json').write_text(json.dumps({'environment':r.environment(),'sources':{'hai_ridge.py':r.sha(package/'hai_ridge.py')}}))
  np.savez_compressed(base/'calibration_residuals.npz',channels=np.array(channels),source_row=ce,normalized_absolute_residuals=q)
  pd.DataFrame({'source_row':ce,'score':np.log1p(q.max(axis=1)),'alarm':np.log1p(q.max(axis=1))>tau}).to_parquet(base/'calibration_scores.parquet',index=False)
  x=g.normal(size=(1000,6));times=pd.date_range('2021-01-01',periods=1000,freq='s')
  frame=pd.DataFrame(x,columns=channels);frame.insert(0,'source_row',np.arange(500,1500));frame.insert(0,'source_file','train3.csv');frame.insert(0,'timestamp',times)
  for n in r.RESERVED:
   p=data/n;p.parent.mkdir(parents=True);frame.to_parquet(p,index=False)
  (data/'summary.json').write_text(json.dumps({'channels':channels}))
  pd.DataFrame({'channel':channels,'centre':np.zeros(6),'scale':np.ones(6),'training_range':np.ones(6)*4}).to_csv(data/'scaler_parameters.csv',index=False)
  pd.DataFrame([dict(partition='calibration',rows=2400,start_row=500),dict(partition='benign_test',source='train3.csv',rows=1000,start_row=500,end_row_exclusive=1500,first_timestamp=str(times[0]),last_timestamp=str(times[-1]))]).to_csv(data/'partition_plan.csv',index=False)
  deps={str(p.relative_to(root)):r.sha(p) for p in root.rglob('*') if p.is_file() and package not in p.parents and not any(str(p).endswith(n) for n in r.RESERVED)}
  (package/'expected_dependencies.json').write_text(json.dumps(deps))
  plan=dict(r.PLAN,starts_seconds=[100,400,700],duration_seconds=180,single_targets=['a','c'],six_channels=channels)
  return package,plan
 def test_complete_three_rule_runner_no_refit_or_attack_files(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);package,plan=self.fixture(root);before={str(p):r.sha(p) for p in root.rglob('*') if p.is_file()}
   with patch.object(r,'HERE',package),patch.object(r,'PLAN',plan):
    lock=root/'lock.json';r.write_json(lock,r.identity(root))
    with patch.object(Detector,'fit',side_effect=AssertionError('No refitting')):r.run(root,root/'out',lock)
    report=pd.read_csv(root/'out/probe_summary.csv');self.assertEqual(len(report),72)
    self.assertEqual(len(pd.read_csv(root/'out/clean_summary.csv')),3)
    state=json.loads((root/'out/decision.json').read_text());self.assertFalse(state['model_refitted']);self.assertTrue(state['reserved_normal_scored'])
    with self.assertRaises(FileExistsError):r.run(root,root/'out',lock)
   self.assertTrue(all(r.sha(Path(p))==h for p,h in before.items()))
 def test_changed_reserved_bytes_stop_before_attempt(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);package,plan=self.fixture(root)
   with patch.object(r,'HERE',package),patch.object(r,'PLAN',plan):
    lock=root/'lock.json';r.write_json(lock,r.identity(root));p=root/r.DATA/r.RESERVED[1];p.write_bytes(p.read_bytes()+b'x')
    with self.assertRaises(ValueError):r.run(root,root/'out',lock)
    self.assertFalse((root/'out_attempt.json').exists())
 def test_scaled_mismatch_fails_and_blocks_repeat(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);package,plan=self.fixture(root);p=root/r.DATA/r.RESERVED[1];f=pd.read_parquet(p);f.loc[0,'a']+=1;f.to_parquet(p,index=False)
   with patch.object(r,'HERE',package),patch.object(r,'PLAN',plan):
    lock=root/'lock.json';r.write_json(lock,r.identity(root))
    with self.assertRaises(AssertionError):r.run(root,root/'out',lock)
    self.assertFalse((root/'out').exists());self.assertTrue((root/'out_attempt.json').exists())
    with self.assertRaises(FileExistsError):r.run(root,root/'out',lock)

if __name__=='__main__':unittest.main()
