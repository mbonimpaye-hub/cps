import hashlib,importlib.util,json,pickle,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import pandas as pd
import run_audit as a

# Use the previously delivered synthetic screen fixture and runner. No HAI data.
PREVIOUS=Path(__file__).resolve().parents[2]/'hai_sensitivity_delivery'
spec=importlib.util.spec_from_file_location('previous_screen_tests',PREVIOUS/'tests/test_sensitivity.py')
previous=importlib.util.module_from_spec(spec)
# The prior test fixture imports run_sensitivity by its ordinary module name.
import sys
sys.path.insert(0,str(PREVIOUS))
spec.loader.exec_module(previous)
r=previous.r

class MetricTests(unittest.TestCase):
 def test_affected_includes_input_users_and_direct_targets(self):
  model=SimpleNamespace(channels=list('abcd'),neighbours=[[1],[0],[3],[0]])
  self.assertEqual(a.affected_indices(model,[0]),[0,1,3])
 def test_changed_residual_hidden_but_below_threshold(self):
  clean=np.array([[10.,1.],[10.,1.]])
  probe=np.array([[10.,3.],[10.,4.]])
  m=a.response_metrics(clean,probe,[1],0,np.log1p(11))
  self.assertEqual(m['changed_affected_response_without_aggregate_change'],2)
  self.assertEqual(m['probe_affected_above_threshold'],0)
  self.assertEqual(m['probe_other_residuals_above_same_threshold'],0)
 def test_activation_and_dominance_distinct(self):
  clean=np.array([[10.,1.],[10.,1.]])
  probe=np.array([[10.,12.],[10.,4.]])
  m=a.response_metrics(clean,probe,[1],0,np.log1p(11))
  self.assertEqual(m['probe_affected_above_threshold'],1)
  self.assertEqual(m['probe_dominant_tied_max_windows'],1)
 def test_ties_count_all_maxima(self):
  c=np.array([[10.,10.],[10.,10.]])
  m=a.response_metrics(c,c,[1],0,np.log1p(11))
  self.assertEqual(m['probe_dominant_tied_max_windows'],2)
  self.assertEqual(m['affected_response_changed_windows'],0)
 def test_threshold_conversion_preserves_alarm(self):
  q=np.array([0.,1.,10.,20.]);tau=2.
  np.testing.assert_array_equal(np.log1p(q)>tau,q>np.expm1(tau))

class IntegrationTests(unittest.TestCase):
 def fixture(self,root):
  package,plan=previous.IntegrationTests().fixture(root)
  base=root/r.BASE;data=root/r.DATA
  model=pickle.loads((base/'detector.pkl').read_bytes());f=pd.read_parquet(data/'scaled/development/train3.parquet')
  e,_,rs=model.components(f[model.channels].to_numpy())
  np.savez_compressed(base/'calibration_residuals.npz',channels=np.array(model.channels),normalized_absolute_residuals=rs)
  np.savez_compressed(base/'development_residuals.npz',channels=np.array(model.channels),normalized_absolute_residuals=rs,source_row=f.source_row.iloc[e].to_numpy())
  manifest={p.name:r.sha(p) for p in base.iterdir() if p.is_file()}
  (base/'output_manifest.json').write_text(json.dumps(manifest))
  deps=json.loads((package/'expected_dependencies.json').read_text())
  for p in base.iterdir():deps[str(p.relative_to(root))]=r.sha(p)
  (package/'expected_dependencies.json').write_text(json.dumps(deps))
  audit=root/'auditpackage';audit.mkdir();(audit/'README.md').write_text('Synthetic audit fixture')
  return package,plan,audit
 def test_complete_audit_no_refitting_no_reserved_and_24_reproductions(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);package,plan,audit=self.fixture(root)
   with patch.object(r,'HERE',package),patch.object(r,'PLAN',plan),patch.object(a,'HERE',audit):
    lock=root/'configs/hai/sensitivity_screen_v1/lock.json';lock.parent.mkdir(parents=True)
    r.write_json(lock,r.identity(root));r.run(root,root/a.SCREEN,lock)
    before={str(p):a.sha(p) for p in root.rglob('*') if p.is_file()}
    alock=root/'audit_lock.json';a.write_json(alock,a.identity(root,r))
    with patch.object(a.Detector,'fit',side_effect=AssertionError('No fitting')):
     a.run(root,root/'auditout',alock,r)
    result=json.loads((root/'auditout/audit_summary.json').read_text())
    self.assertEqual(result['reproduced_conditions'],24)
    self.assertEqual(len(pd.read_csv(root/'auditout/channel_responses.csv')),24*6)
    self.assertFalse(result['model_or_threshold_changed'])
    self.assertTrue(all(a.sha(Path(p))==h for p,h in before.items()))
    with self.assertRaises(FileExistsError):a.run(root,root/'auditout',alock,r)
 def test_prior_output_tampering_stops_before_audit_attempt(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);package,plan,audit=self.fixture(root)
   with patch.object(r,'HERE',package),patch.object(r,'PLAN',plan),patch.object(a,'HERE',audit):
    lock=root/'configs/hai/sensitivity_screen_v1/lock.json';lock.parent.mkdir(parents=True)
    r.write_json(lock,r.identity(root));r.run(root,root/a.SCREEN,lock)
    alock=root/'audit_lock.json';a.write_json(alock,a.identity(root,r))
    p=root/a.SCREEN/'probe_summary.csv';p.write_bytes(p.read_bytes()+b'\n')
    with self.assertRaises(ValueError):a.run(root,root/'auditout',alock,r)
    self.assertFalse((root/'auditout_attempt.json').exists())

if __name__=='__main__':unittest.main()
