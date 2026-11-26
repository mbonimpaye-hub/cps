from pathlib import Path
import contextlib,importlib.util,io,json,pickle,tempfile,unittest
from threadpoolctl import threadpool_limits
from swat_bounded_detectors import FixedDetector,detector_features
from run_swat_context_admission import run as rank_run
import numpy as np
import pandas as pd
from swat_context import Context
from swat_magnitude_context import MagnitudeContext
from run_swat_magnitude_admission import run

class MagnitudeTests(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(33);t=np.arange(3000)
        values=np.column_stack([np.sin(t/50)+rng.normal(0,.02,len(t)),np.sin(t/50)+rng.normal(0,.02,len(t)),np.ones(len(t))])
        c=Context([0,1],[2],['a','b','state']).fit(values);c.calibrate(values)
        return c,values
    def test_frozen_predictors_preserved_and_fit_forbidden(self):
        c,v=self.fixture();before=pickle.dumps(c);m=MagnitudeContext.from_frozen(c);m.calibrate_magnitude(v)
        self.assertEqual(before,pickle.dumps(c))
        for a,b in zip(c.models,m.models):
            self.assertEqual(pickle.dumps(a['model']),pickle.dumps(b['model']))
            self.assertEqual(a['neighbours'],b['neighbours'])
        with self.assertRaises(RuntimeError):m.fit(v)
    def test_magnitude_remains_informative_above_rank_ceiling(self):
        c,v=self.fixture();m=MagnitudeContext.from_frozen(c);m.calibrate_magnitude(v)
        for item in m.models:item['reference']=np.array([0.])
        ends=np.arange(64,len(v),10);a=v.copy();a[:,0]+=10;b=v.copy();b[:,0]+=20
        rank_a=Context.score(m,a,ends,False);rank_b=Context.score(m,b,ends,False)
        np.testing.assert_array_equal(rank_a['cross'],rank_b['cross'])
        self.assertGreater(float(m.score(b,ends)['cross'].median()),float(m.score(a,ends)['cross'].median()))
    def test_future_causality_and_missing_state_guards(self):
        c,v=self.fixture();m=MagnitudeContext.from_frozen(c);m.calibrate_magnitude(v)
        ends=np.arange(64,len(v),10);a=m.score(v,ends);changed=v.copy();changed[2000:,0]+=100;b=m.score(changed,ends)
        pd.testing.assert_frame_equal(a.loc[a.end<2000],b.loc[b.end<2000])
        changed=v.copy();changed[1000,0]=np.nan;b=m.score(changed,ends)
        self.assertTrue(b.loc[(b.end>=1000)&(b.end<=1064),'decision'].eq('quarantine').all())
        changed=v.copy();changed[1000,2]=2.;b=m.score(changed,ends)
        self.assertTrue(b.loc[(b.end>=1000)&(b.end<=1059),'state_concern'].all())
        self.assertFalse(b.loc[(b.end>=1000)&(b.end<=1059),'decision'].eq('admit').any())
    def test_thresholds_follow_declared_quantiles(self):
        c,v=self.fixture();m=MagnitudeContext.from_frozen(c);scores=m.calibrate_magnitude(v)
        for kind in ('temporal','cross'):
            self.assertEqual(m.thresholds[kind]['admit'],float(np.quantile(scores[kind],.95,method='higher')))
            self.assertEqual(m.thresholds[kind]['reject'],float(np.quantile(scores[kind],.995,method='higher')))
        for row in m.normalization:self.assertGreaterEqual(row['scale'],row['normalization_floor'])

    def test_complete_both_versions_all_conditions_and_exact_controls(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(2):
            root=Path(tmp);source=root/'data/processed/swat/partitioned_scaled_v1';source.mkdir(parents=True)
            base=root/'outputs/integration/swat_detector_comparison_v1';base.mkdir(parents=True)
            numeric=['FIT101','LIT101','FIT201','LIT301','FIT301','LIT401']+[f'AIT{700+i}' for i in range(19)]
            channels=numeric+[f'P{700+i}' for i in range(26)]
            (source/'metadata.json').write_text(json.dumps({'process_channels':channels}))
            pd.DataFrame({'channel':channels,'centre':np.zeros(51),'scale':np.ones(51),'training_min':np.zeros(51),'training_max':np.ones(51)}).to_csv(source/'scaler_parameters.csv',index=False)
            rng=np.random.default_rng(3);t=np.arange(43200)
            v=np.column_stack([np.sin(t/100)[:,None]+rng.normal(0,.03,(43200,25)),np.ones((43200,26))])
            for name in ('context_fit','calibration','development'):
                frame=pd.DataFrame(v,columns=channels);frame.insert(0,'timestamp',pd.date_range('2015-12-26',periods=len(v),freq='s'))
                frame.to_parquet(source/f'{name}.parquet',index=False)
            history=detector_features(v[:3600,:25],np.arange(64,3600,10))
            model=FixedDetector('lagged_cross_ridge',25).fit_initial(history[:200]);folder=base/'lagged_cross_ridge';folder.mkdir()
            (folder/'initial_model.bin').write_bytes(pickle.dumps(model,protocol=5))
            (folder/'initial_configuration.json').write_text(json.dumps({'threshold':float(np.quantile(-model.score_samples(history),.99))}))
            np.savez_compressed(base/'numeric_references.npz',normal=history[:12],controls=history[:24]+5)
            (base/'provenance.json').write_text(json.dumps({'numeric_channels':numeric,'inputs_sha256':{}}))
            (base/'condition_grid.json').write_text(json.dumps({'six_channels':numeric[:6],'scopes':['six_channels','variable_numeric_channels'],'directions':[-1,1],'amplitudes_training_range':[.1,.25,.5]}))
            with contextlib.redirect_stdout(io.StringIO()):
                rank_run(root)
                run(root)
            output=root/'outputs/integration/swat_context_magnitude_v2';summary=pd.read_csv(output/'summary.csv')
            self.assertEqual(len(summary),80);self.assertEqual(len(pd.read_csv(output/'paired_effects.csv')),24)
            self.assertEqual(len(pd.read_csv(output/'legitimate_shift_cost.csv')),48)
            self.assertEqual(len(pd.read_csv(output/'legitimate_shift_probes.csv')),288)
            for policy in ('fixed_unconditional','split_control','contextual'):
                a=pd.read_parquet(output/'clean'/policy/'predictions.parquet');b=pd.read_parquet(output/'probe_only'/policy/'predictions.parquet')
                pd.testing.assert_frame_equal(a.loc[a.time<39600],b.loc[b.time<39600])
            for name in summary.variant.unique():
                fixed=output/name/'fixed_unconditional/training.json';split=output/name/'split_control/training.json'
                if fixed.exists() and split.exists():
                    a=json.loads(fixed.read_text());b=json.loads(split.read_text())
                    self.assertEqual(a['fit_end_rows'],b['fit_end_rows'])
                    self.assertEqual(a['calibration_end_rows'],b['calibration_end_rows'])
                    self.assertAlmostEqual(a['threshold'],b['threshold'])
            for name in summary.variant.unique():
                if name.startswith('poison_'):
                    a=pd.read_parquet(output/'probe_only/static/paired_probe.parquet');b=pd.read_parquet(output/name/'static/paired_probe.parquet')
                    np.testing.assert_array_equal(a.probe_score,b.probe_score)
            self.assertEqual(len(pd.read_csv(output/'unchanged_control_reproduction.csv')),60)
            self.assertTrue((output/'branch_status.md').is_file())
            self.assertEqual(len(pd.read_csv(output/'rank_vs_magnitude.csv')),80)
