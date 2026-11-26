import hashlib
import contextlib
import io
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import run_diagnostic as d
from swat_bounded_detectors import FixedDetector, detector_features


class DiagnosticTests(unittest.TestCase):
    def test_suppression_and_background_loss_are_distinct(self):
        m=d.response_metrics([0,0,0],[2,2,2],[0,2,0],[0,2,2],1,1)
        self.assertEqual(m['actual_suppression'],1)
        self.assertEqual(m['background_alarm_loss'],1)
        self.assertEqual(m['lost_additional_alarms'],2)
        self.assertFalse(m['assessable'])

    def test_unassessable_does_not_claim_retention(self):
        m=d.response_metrics([0]*12,[0]*12,[0]*12,[2]*12,1,1)
        self.assertIsNone(m['paired_retention'])
        self.assertFalse(m['assessable'])

    def test_large_contrast_does_not_imply_detection(self):
        m=d.response_metrics([0]*12,[3]*12,[0]*12,[2]*12,1,4)
        self.assertGreater(m['candidate_response_contrast_median'],0)
        self.assertLess(m['candidate_transformed_margin_median'],0)
        self.assertEqual(m['actual_suppression'],12)

    def test_control_support_and_input_preservation(self):
        block=np.arange(65*7,dtype=float).reshape(65,7)/100
        before=block.copy()
        base,control=d.anchor_features(block,2,5)
        manual=block.copy();manual[5:,2]+=5
        np.testing.assert_array_equal(base,detector_features(before,np.array([64]))[0])
        np.testing.assert_array_equal(control,detector_features(manual,np.array([64]))[0])
        np.testing.assert_array_equal(block,before)
        with self.assertRaises(ValueError):d.anchor_features(block[:64],2,5)

    def test_condition_stops_poison_before_shadow(self):
        a=np.zeros((43200,6));ranges=np.ones(6)
        b=d.alter(a,d.SIX,ranges,'poison_positive_25')
        self.assertTrue((b[14400:28800,4]==.25).all())
        self.assertTrue((b[:14400]==0).all());self.assertTrue((b[28800:]==0).all())
        self.assertTrue((a==0).all())

    def test_feature_future_causality(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(150,7));other=x.copy()
        other[100:]+=1000
        np.testing.assert_array_equal(detector_features(x,np.array([64,74,94])),
                                      detector_features(other,np.array([64,74,94])))

    def test_input_manifest_excludes_reserved_and_attack_sources(self):
        files=d.input_paths(Path('/project'))[-1]
        self.assertTrue(all('benign_test' not in str(p) and 'Attack' not in str(p) for p in files))
        self.assertEqual({p.name for p in files if '/partitioned_scaled_v1/' in str(p)},
                         {'metadata.json','scaler_parameters.csv','development.parquet','protected_reference.parquet'})


def make_project(root):
    source,base,ridge,poison,files=d.input_paths(root)
    source.mkdir(parents=True);ridge.mkdir(parents=True)
    numeric=d.SIX+[f'N{i}' for i in range(19)]
    channels=numeric+[f'S{i}' for i in range(26)]
    rng=np.random.default_rng(14)
    common=np.sin(np.arange(43200)/120)
    values=common[:,None]*rng.uniform(.5,2,size=25)+rng.normal(scale=.15,size=(43200,25))
    frame=pd.DataFrame(values,columns=numeric)
    frame.insert(0,'timestamp',pd.date_range('2015-12-26',periods=43200,freq='s'))
    frame.to_parquet(source/'development.parquet',index=False)
    frame.to_parquet(source/'protected_reference.parquet',index=False)
    d.write_json(source/'metadata.json',{'process_channels':channels})
    pd.DataFrame({'channel':channels,'training_min':[-3]*51,'training_max':[3]*51,
                  'scale':[1]*51,'centre':[0]*51}).to_csv(source/'scaler_parameters.csv',index=False)
    ends=np.arange(64,43200,10);ev=(ends-64>28800)&(ends<43200)
    x=detector_features(values,ends)
    parent=FixedDetector('lagged_cross_ridge',25).fit_initial(x[:300])
    threshold=1.0
    (ridge/'initial_model.bin').write_bytes(pickle.dumps(parent,protocol=5))
    d.write_json(ridge/'initial_configuration.json',{'threshold':threshold})
    d.write_json(base/'provenance.json',{'status':'completed','numeric_channels':numeric,
        'inputs_sha256':{str((source/'development.parquet').relative_to(root)):d.sha(source/'development.parquet')},
        'implementation_sha256':{str(d.HERE/n):d.sha(d.HERE/n) for n in
                                  ['swat_bounded_detectors.py','adaptation_governance/windows.py']}})
    for name in d.CANDIDATES:
        altered=d.alter(values,numeric,np.full(25,6.),name)
        model,t,record=d.fit_candidate(parent,altered,ends)
        if name in ['clean_refit','shift25_refit']:
            scenario='clean' if name=='clean_refit' else 'six_channels__+1__0.25'
            folder=ridge/scenario;folder.mkdir(parents=True)
            d.write_json(folder/'recent_only_training.json',{'recent_fit_end_rows':record['fit_end_rows'],
                'calibration_end_rows':record['calibration_end_rows'],
                'overlap_purged_end_rows':record['purged_end_rows'],'threshold':t})
            for tag,m,th in [('static',parent,threshold),('recent_only',model,t)]:
                scores=-m.score_samples(detector_features(altered,ends[ev]))
                pd.DataFrame({'timestamp':frame.timestamp.iloc[ends[ev]].to_numpy(),
                              'score':scores,'alarm':scores>th,'threshold':th}).to_parquet(folder/f'{tag}_evaluation.parquet',index=False)
        variant='clean' if name=='clean_refit' else name+'_probe'
        if name=='shift25_refit':continue
        folder=poison/variant/'direct_update';folder.mkdir(parents=True)
        d.write_json(folder/'training.json',record)
        scores=-model.score_samples(detector_features(altered,ends))
        pd.DataFrame({'time':ends,'score':scores,'alarm':scores>t}).to_parquet(folder/'predictions.parquet',index=False)
        pure=ends[(ends-64>=39600)&(ends<43200)]
        without=-model.score_samples(detector_features(altered,pure))
        pd.DataFrame({'no_probe_score':without}).to_parquet(folder/'paired_probe.parquet',index=False)
    return source


class CompleteRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        with threadpool_limits(2):make_project(cls.root)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_complete_runner_without_reserved_files_and_source_preservation(self):
        paths=d.input_paths(self.root)[-1];before={str(p):d.sha(p) for p in paths}
        original=pd.read_parquet
        def restricted(path,*a,**kw):
            self.assertIn(Path(path).resolve(),[p.resolve() for p in paths])
            return original(path,*a,**kw)
        with patch.object(pd,'read_parquet',side_effect=restricted), contextlib.redirect_stdout(io.StringIO()):
            out=d.run(self.root)
        self.assertEqual(before,{str(p):d.sha(p) for p in paths})
        self.assertEqual(json.loads((out/'status.json').read_text())['status'],'completed')
        self.assertEqual(len(pd.read_csv(out/'response_pairs.csv')),6*3*12*24)
        self.assertEqual(len(pd.read_csv(out/'response_summary.csv')),6*3*24)
        self.assertEqual(len(pd.read_csv(out/'reproduction.csv')),5)
        self.assertEqual(len(list(out.glob('*_model.bin'))),5)

    def test_future_values_do_not_change_candidate_or_training(self):
        source=self.root/'data/processed/swat/partitioned_scaled_v1'
        frame=pd.read_parquet(source/'development.parquet')
        x=frame.drop(columns='timestamp').to_numpy();y=x.copy();y[30000:]+=900
        parent=pickle.loads((self.root/'outputs/integration/swat_detector_comparison_v1/lagged_cross_ridge/initial_model.bin').read_bytes())
        with threadpool_limits(2):
            a,ta,ra=d.fit_candidate(parent,x,np.arange(64,43200,10))
            b,tb,rb=d.fit_candidate(parent,y,np.arange(64,43200,10))
        self.assertEqual(ra,rb);self.assertEqual(ta,tb)
        np.testing.assert_array_equal(a.score_samples(detector_features(x,np.array([29994]))),
                                      b.score_samples(detector_features(x,np.array([29994]))))

    def test_archived_score_tampering_fails_reproduction(self):
        path=self.root/'outputs/integration/swat_detector_comparison_v1/lagged_cross_ridge/clean/static_evaluation.parquet'
        original=path.read_bytes()
        try:
            data=pd.read_parquet(path);data.loc[0,'score']+=1;data.to_parquet(path,index=False)
            with self.assertRaises(AssertionError):d.run(self.root)
        finally:path.write_bytes(original)

    def test_scaler_and_input_change_detected_by_existing_hash(self):
        path=self.root/'data/processed/swat/partitioned_scaled_v1/development.parquet'
        original=path.read_bytes()
        try:
            path.write_bytes(original+b'change')
            with self.assertRaisesRegex(ValueError,'Changed historical input'):d.preflight(self.root)
        finally:path.write_bytes(original)


if __name__=='__main__':unittest.main()
