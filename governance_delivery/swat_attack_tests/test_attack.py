from pathlib import Path
import json
import pickle
import tempfile
import unittest
from unittest.mock import patch
from datetime import datetime
import numpy as np
import pandas as pd
from openpyxl import Workbook
import run_swat_attack_evaluation as m
from swat_bounded_detectors import FixedDetector, detector_features

class AttackTests(unittest.TestCase):
    def test_label_normalization_and_unknown_failure(self):
        self.assertTrue(m.normalize_label('A ttack'))
        self.assertFalse(m.normalize_label('Normal'))
        with self.assertRaises(ValueError): m.normalize_label('Unknown')

    def test_wall_clock_gap_excludes_support_without_grid_shift(self):
        t=pd.date_range('2015-12-28',periods=400,freq='s').delete(np.arange(150,231))
        ends,excluded=m.grid(t)
        offsets=((t[ends]-t[0]).total_seconds()).to_numpy(int)
        self.assertTrue(((offsets-64)%10==0).all())
        self.assertTrue(((offsets<150)|(offsets>=295)).all())
        self.assertTrue({'endpoint_missing','input_support_crosses_gap'}<=set(excluded.reason))
        self.assertTrue((offsets==294).any()==False)
        self.assertIn(304,offsets)

    def test_event_no_extension_and_missed_delay_missing(self):
        t=pd.date_range('2015-01-01',periods=100,freq='s')
        episodes=m.episodes(t,np.r_[np.zeros(10,bool),np.ones(20,bool),np.zeros(70,bool)])
        p=pd.DataFrame({'timestamp':[t[14],t[34]],'alarm':[False,True]})
        report=m.event_results(episodes,p)
        self.assertFalse(report.detected.iloc[0]);self.assertIsNone(report.delay_seconds.iloc[0])
        p.loc[0,'alarm']=True
        self.assertEqual(m.event_results(episodes,p).delay_seconds.iloc[0],4)

    def test_metrics_are_unadjusted(self):
        p=pd.DataFrame({'truth':[True,True,False,False],'alarm':[True,False,True,False],'score':[4.,1.,3.,0.]})
        v=m.metrics(p,'truth');self.assertEqual(v['tp'],1);self.assertEqual(v['fn'],1)
        self.assertEqual(v['recall'],.5);self.assertEqual(v['precision'],.5)

    def test_annotation_year_corrections_and_missing_ends(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'annotations.xlsx';b=Workbook();s=b.active
            s.append(['Attack #','Start','End','Point'])
            s.append([5,'2015-12-28 11:58:20',None,'No Physical Impact Attack'])
            s.append([37,'2015-01-02 11:17:02','11:24:50','P501'])
            b.save(p);b.close();a=m.annotations(p)
            self.assertFalse(a.timed.iloc[0]);self.assertEqual(a.start.iloc[1].year,2016)
            self.assertEqual(a.original_start.iloc[1],'2015-01-02 11:17:02')

    def test_workbook_read_preserves_order_and_rejects_nonfinite(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'attack.xlsx';b=Workbook();s=b.active;s.title='Combined Data'
            s.append(['Timestamp','B','A','Normal/Attack'])
            s.append(['28/12/2015 10:00:00 AM',2.,1.,'A ttack']);b.save(p);b.close()
            before=p.read_bytes();f,_=m.read_attack(p,['A','B'])
            self.assertEqual(f[['A','B']].values.tolist(),[[1.,2.]])
            self.assertEqual(p.read_bytes(),before)

    def test_failed_attempt_blocks_repetition(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);lock=root/m.LOCK;lock.parent.mkdir(parents=True)
            protocol=json.loads((Path(m.__file__).parent/'swat_attack_protocol_v1.json').read_text())
            lock.write_text(json.dumps({'inputs_sha256':{'input':'a'},'protocol':protocol}))
            with patch.object(m,'hashes',return_value={'input':'a'}), patch.object(m,'evaluate',side_effect=ValueError('fixture failure')):
                with self.assertRaises(ValueError):m.run(root)
                self.assertEqual(json.loads((root/(m.OUTPUT+'.attempt.json')).read_text())['status'],'failed')
                with self.assertRaises(FileExistsError):m.run(root)

    def test_changed_input_stops_before_attempt(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);lock=root/m.LOCK;lock.parent.mkdir(parents=True)
            lock.write_text(json.dumps({'inputs_sha256':{'input':'a'},'protocol':{}}))
            with patch.object(m,'hashes',return_value={'input':'b'}):
                with self.assertRaises(ValueError):m.run(root)
            self.assertFalse((root/(m.OUTPUT+'.attempt.json')).exists())

    def test_complete_evaluation_with_real_frozen_ridge(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);raw=root/'data/raw/swat';raw.mkdir(parents=True)
            source=root/'data/processed/swat/partitioned_scaled_v1';source.mkdir(parents=True)
            config=root/'configs/swat/scaling_v1';config.mkdir(parents=True)
            base=root/m.BASE;modeldir=base/'lagged_cross_ridge';modeldir.mkdir(parents=True)
            channels=[f'C{i}' for i in range(51)];numeric=channels[:25]
            (source/'metadata.json').write_text(json.dumps({'process_channels':channels}))
            (base/'provenance.json').write_text(json.dumps({'numeric_channels':numeric}))
            pd.DataFrame({'channel':channels,'centre':np.zeros(51),'scale':np.ones(51)}).to_csv(config/'scaler_parameters.csv',index=False)
            rng=np.random.default_rng(42);v=rng.normal(size=(400,51));ends=np.arange(64,300,10)
            model=FixedDetector('lagged_cross_ridge',25).fit_initial(detector_features(v[:,:25],ends))
            blob=pickle.dumps(model);(modeldir/'initial_model.bin').write_bytes(blob)
            (modeldir/'initial_configuration.json').write_text(json.dumps({'threshold':2.5}))
            t=pd.date_range('2015-12-28 10:00:00',periods=400,freq='s')
            b=Workbook();s=b.active;s.title='Combined Data';s.append(['Timestamp',*channels,'Normal/Attack'])
            for i in range(400):s.append([t[i].to_pydatetime(),*v[i].tolist(),'Attack' if 100<=i<150 else 'Normal'])
            b.save(raw/'SWaT_Dataset_Attack_v0.xlsx');b.close()
            b=Workbook();s=b.active;s.append(['Attack #','Start','End','Point'])
            for i in range(1,42):
                start='2015-01-02 11:17:02' if i>=37 else '2015-12-28 10:01:40'
                end=None if i in [5,9,12,15,18] else ('11:24:50' if i>=37 else '10:02:29')
                s.append([i,start,end,'test'])
            b.save(raw/'List_of_attacks_Final.xlsx');b.close()
            protocol={'expected_audit':{'rows':400,'label_counts':{'Normal':350,'Attack':50},'first':str(t[0]),'last':str(t[-1]),'step_counts':{'1.0':399},'normalized_episodes':1}}
            out=root/'result';out.mkdir();result=m.evaluate(root,out,protocol)
            self.assertEqual((modeldir/'initial_model.bin').read_bytes(),blob)
            p=pd.read_parquet(out/'predictions.parquet')
            self.assertEqual(len(p),34);self.assertEqual(result['labelled_episodes'],1)
            # Every positive support intersects [100,149], including after the episode ends.
            offsets=((p.timestamp-t[0]).dt.total_seconds()).to_numpy()
            np.testing.assert_array_equal(p.workbook_attack,(offsets>=100)&(offsets-64<=149))
            self.assertTrue((out/'annotation_reconciliation.csv').exists())

if __name__=='__main__':unittest.main()
