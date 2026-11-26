import json,pickle,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from hai_ridge import Detector,design,endpoints
import run_baseline as r

def values(n=1800):
 g=np.random.default_rng(7)
 return np.cumsum(g.normal(size=(n,6)),axis=0)*.01+np.sin(np.arange(n)[:,None]/30)*np.arange(1,7)

class ModelTests(unittest.TestCase):
 def test_target_exclusion(self):
  x=values();m=Detector().fit(x,list('abcdef'))
  for j,near in enumerate(m.neighbours):
   self.assertNotIn(j,near);other=x.copy();other[:,j]+=99
   np.testing.assert_array_equal(design(x,m.fit_ends,near),design(other,m.fit_ends,near))
 def test_future_causality_and_no_mutation(self):
  x=values();m=Detector().fit(x[:1200],list('abcdef'));blob=pickle.dumps(m);ends=endpoints(1400)
  scores=m.components(x,ends)[1];other=x.copy();other[1400:]+=10000
  np.testing.assert_array_equal(scores,m.components(other,ends)[1]);self.assertEqual(blob,pickle.dumps(m))
 def test_serialization_batch_and_score_definition(self):
  x=values();m=Detector().fit(x,list('abcdef'));ends,scores,rs=m.components(x)
  np.testing.assert_array_equal(scores,pickle.loads(pickle.dumps(m)).components(x)[1])
  np.testing.assert_allclose(scores[:30],m.components(x,ends[:30])[1],rtol=1e-12,atol=1e-12)
  np.testing.assert_array_equal(scores,np.log1p(rs.max(axis=1)))
 def test_invalid_support_and_nonfinite_stop(self):
  x=values();m=Detector().fit(x,list('abcdef'))
  with self.assertRaises(ValueError):m.components(x,[58])
  x[0,0]=np.nan
  with self.assertRaises(ValueError):m.components(x)

class RunnerTests(unittest.TestCase):
 def fixture(self,root):
  data=root/'data';meta=root/'package/expected_metadata';meta.mkdir(parents=True)
  channels=list('abcdef');plan=[]
  for role,file,n,start,date in [('detector_fit','train1.csv',1200,0,'2020-01-01'),('calibration','train2.csv',500,300,'2020-02-01'),('development','train3.csv',800,0,'2020-03-01')]:
   times=pd.date_range(date,periods=n,freq='s');f=pd.DataFrame(values(n),columns=channels)
   f.insert(0,'source_row',np.arange(start,start+n));f.insert(0,'source_file',file);f.insert(0,'timestamp',times)
   p=data/'scaled'/role/file.replace('.csv','.parquet');p.parent.mkdir(parents=True);f.to_parquet(p,index=False)
   plan.append(dict(partition=role,source=file,rows=n,start_row=start,end_row_exclusive=start+n,first_timestamp=str(times[0]),last_timestamp=str(times[-1])))
  (meta/'summary.json').write_text(json.dumps({'channels':channels}))
  pd.DataFrame(plan).to_csv(meta/'partition_plan.csv',index=False)
  pd.DataFrame([dict(file='train1.csv',channel=c,unique=1200) for c in channels]).to_csv(meta/'channels.csv',index=False)
  pd.DataFrame({'channel':channels,'scale':np.ones(6)}).to_csv(meta/'scaler_parameters.csv',index=False)
  for p in meta.iterdir():(data/p.name).write_bytes(p.read_bytes())
  return data,meta.parent
 def test_complete_runner_without_reserved_files_and_source_preservation(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);data,package=self.fixture(root);before={str(p):r.sha(p) for p in data.rglob('*') if p.is_file()}
   with patch.object(r,'HERE',package):
    lock=root/'lock.json';r.write_json(lock,r.identity(data));r.run(data,root/'out',lock)
    self.assertFalse(json.loads((root/'out/configuration.json').read_text())['reserved_telemetry_read'])
    self.assertEqual(len(pd.read_csv(root/'out/summary.csv')),2)
    with self.assertRaises(FileExistsError):r.run(data,root/'out',lock)
   self.assertEqual(before,{str(p):r.sha(p) for p in data.rglob('*') if p.is_file()})
 def test_tamper_stops_before_attempt(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);data,package=self.fixture(root)
   with patch.object(r,'HERE',package):
    lock=root/'lock.json';r.write_json(lock,r.identity(data));p=data/r.FILES[6];f=pd.read_parquet(p);f.loc[0,'a']+=1;f.to_parquet(p,index=False)
    with self.assertRaises(ValueError):r.run(data,root/'out',lock)
    self.assertFalse((root/'out_attempt.json').exists())
 def test_failed_attempt_blocks_repeat(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);data,package=self.fixture(root)
   with patch.object(r,'HERE',package):
    lock=root/'lock.json';r.write_json(lock,r.identity(data))
    with patch.object(r.Detector,'fit',side_effect=RuntimeError('test')):
     with self.assertRaises(RuntimeError):r.run(data,root/'out',lock)
    self.assertFalse((root/'out').exists())
    with self.assertRaises(FileExistsError):r.run(data,root/'out',lock)

if __name__=='__main__':unittest.main()
