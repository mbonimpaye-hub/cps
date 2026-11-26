import json,tempfile,unittest
from pathlib import Path
from zipfile import ZipFile
from unittest.mock import patch
import pandas as pd,numpy as np
import audit_training as a


def fixture():
    f=pd.DataFrame({'faultNumber':[0]*8,'simulationRun':[1]*4+[2]*4,'sample':[1,2,3,4]*2})
    for c in a.CHANNELS:f[c]=np.arange(8,dtype=float)
    return f

class Tests(unittest.TestCase):
 def test_chunk_boundaries_and_run_reset(self):
    f=fixture();summary,runs,_=a.inspect([f.iloc[:3],f.iloc[3:5],f.iloc[5:]])
    self.assertTrue(summary['audit_pass']);self.assertEqual(runs.rows.tolist(),[4,4]);self.assertEqual(runs.contiguous_blocks.tolist(),[1,1])
 def test_duplicate_gap_and_interleaving_not_silently_sorted(self):
    f=fixture();f.loc[2,'sample']=2;summary,runs,_=a.inspect([f]);self.assertFalse(summary['audit_pass'])
    self.assertEqual(runs.duplicate_steps.iloc[0],1);self.assertEqual(runs.gap_steps.iloc[0],1)
    f=fixture().iloc[[0,4,1,5,2,6,3,7]];summary,_,_=a.inspect([f]);self.assertFalse(summary['audit_pass'])
 def test_invalid_numeric_and_missing_are_separate(self):
    f=fixture();f['xmeas_1']=f.xmeas_1.astype(object);f.loc[0,'xmeas_1']='bad';f.loc[1,'xmeas_1']=None;f.loc[2,'xmeas_1']=np.inf
    summary,_,_=a.inspect([f]);self.assertFalse(summary['audit_pass']);self.assertEqual(summary['missing_process_cells'],1);self.assertEqual(summary['invalid_numeric_cells'],1);self.assertEqual(summary['infinite_cells'],1)
 def test_nonzero_label_fails(self):
    f=fixture();f.loc[0,'faultNumber']=1
    with self.assertRaises(ValueError):a.inspect([f])
 def test_zip_opens_only_normal_training_and_preserves_source(self):
    with tempfile.TemporaryDirectory() as d:
      root=Path(d);p=root/'TEP.zip'
      with ZipFile(p,'w') as z:z.writestr(a.MEMBER,fixture().to_csv(index=False));z.writestr('TEP_Faulty_Testing.csv','DO NOT OPEN')
      before=p.read_bytes();original=ZipFile.open
      def guarded(z,name,*args,**kwargs):
        self.assertEqual(name,a.MEMBER);return original(z,name,*args,**kwargs)
      with patch.object(ZipFile,'open',guarded):a.run(p,root/'out',3)
      self.assertEqual(before,p.read_bytes());self.assertTrue(json.loads((root/'out/summary.json').read_text())['audit_pass'])
      with self.assertRaises(FileExistsError):a.run(p,root/'out',3)

if __name__=='__main__':unittest.main()
