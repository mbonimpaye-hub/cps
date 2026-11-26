import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
import numpy as np
import pandas as pd
from audit_core import CHANNELS,HEADER,MEMBER
from run_prepare import prepare

PLAN=[('detector_fit',1,2),('context_fit',3,3),('calibration',4,4),
      ('protected_reference',5,5),('development',6,6),('benign_test',7,7)]

def fixture():
    records=[]
    for run in range(1,8):
        for sample in range(1,9):
            records.append([0,run,sample]+[float(run+sample+j) for j in range(52)])
    frame=pd.DataFrame(records,columns=HEADER)
    frame[CHANNELS[-1]]=3.
    return frame

def archive(root,frame,name='source.zip'):
    data=frame.to_csv(index=False).encode();path=root/name
    with ZipFile(path,'w') as z:
        z.writestr(MEMBER,data);z.writestr('TEP_Faulty_Testing.csv','MUST NOT OPEN')
    return path,hashlib.sha256(data).hexdigest()

class Tests(unittest.TestCase):
    def test_complete_roundtrip_whole_runs_and_source_preservation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);frame=fixture();src,sha=archive(root,frame);original=src.read_bytes()
            opened=[];real=ZipFile.open
            def guarded(z,name,*a,**k):
                opened.append(name);self.assertEqual(name,MEMBER);return real(z,name,*a,**k)
            with patch.object(ZipFile,'open',guarded): prepare(src,root/'out',sha,PLAN,8)
            self.assertEqual(opened,[MEMBER]);self.assertEqual(src.read_bytes(),original)
            for name,lo,hi in PLAN:
                saved=pd.read_parquet(root/'out/original'/f'{name}.parquet')
                pd.testing.assert_frame_equal(saved,frame.loc[frame.simulationRun.between(lo,hi)].reset_index(drop=True),check_exact=True)
            p=pd.read_csv(root/'out/scaler_parameters.csv');self.assertEqual(p.iloc[-1]['scale'],1)
            self.assertEqual(len(pd.read_parquet(root/'out/scaled/benign_test.parquet')),8)
            with self.assertRaises(FileExistsError): prepare(src,root/'out',sha,PLAN,8)

    def test_later_runs_cannot_change_scaler(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);frame=fixture();a,ha=archive(root,frame,'a.zip')
            frame.loc[frame.simulationRun.gt(2),CHANNELS]=99999.
            b,hb=archive(root,frame,'b.zip')
            prepare(a,root/'a',ha,PLAN,8);prepare(b,root/'b',hb,PLAN,8)
            self.assertEqual((root/'a/scaler_parameters.csv').read_bytes(),(root/'b/scaler_parameters.csv').read_bytes())

    def test_hash_change_stops_without_output(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src,_=archive(root,fixture())
            with self.assertRaisesRegex(ValueError,'SHA256'): prepare(src,root/'out','0'*64,PLAN,8)
            self.assertFalse((root/'out').exists());self.assertFalse(list(root.glob('.tep-prepare-*')))

    def test_bad_sequences_and_nonfinite_stop(self):
        for mode in ['sample','numeric','fault']:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as d:
                root=Path(d);f=fixture()
                if mode=='sample': f.loc[1,'sample']=1
                if mode=='numeric': f.loc[1,CHANNELS[0]]=np.inf
                if mode=='fault': f.loc[1,'faultNumber']=1
                src,sha=archive(root,f)
                with self.assertRaises(ValueError): prepare(src,root/'out',sha,PLAN,8)
                self.assertFalse((root/'out').exists())

    def test_overlapping_or_incomplete_allocation_stops(self):
        for plan in [PLAN[:-1],PLAN+[('extra',7,7)]]:
            with tempfile.TemporaryDirectory() as d:
                root=Path(d);src,sha=archive(root,fixture())
                with self.assertRaisesRegex(ValueError,'Allocation'): prepare(src,root/'out',sha,plan,8)

if __name__=='__main__': unittest.main()
