from pathlib import Path
import contextlib, io, json, pickle, tempfile, unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from adaptation_governance.engine import Observation, Snapshot
from swat_context import Context, midpoint
from run_swat_context_admission import AdmittedTrainer, run
from swat_bounded_detectors import FixedDetector, detector_features
from swat_comparison_helpers import sha

class ContextTests(unittest.TestCase):
    def fixture(self,n=3000):
        rng=np.random.default_rng(71);t=np.arange(n)
        v=np.column_stack([np.sin(t/40)+rng.normal(0,.01,n),np.sin(t/40)+rng.normal(0,.01,n),np.ones(n)])
        return v
    def test_ties_use_midpoints(self):
        np.testing.assert_array_equal(midpoint(np.array([0.,0.,0.,1.]),np.array([0.,1.,2.])),[.375,.875,1.])
    def test_future_changes_leave_past_evidence_unchanged_and_missingness_fails_closed(self):
        v=self.fixture();checker=Context([0,1],[2],['a','b','s']).fit(v);checker.calibrate(v)
        ends=np.arange(64,len(v),10);a=checker.score(v,ends)
        changed=v.copy();changed[2000:,:2]+=9;b=checker.score(changed,ends)
        pd.testing.assert_frame_equal(a.loc[a.end<2000],b.loc[b.end<2000])
        changed=v.copy();changed[1000,0]=np.nan;b=checker.score(changed,ends)
        affected=(ends>=1000)&(ends<=1064)
        self.assertTrue((~b.loc[affected,'evidence_available']).all());self.assertTrue((b.loc[affected,'decision']=='quarantine').all())
    def test_unseen_state_and_transition_quarantine(self):
        v=self.fixture();checker=Context([0,1],[2],['a','b','s']).fit(v);checker.calibrate(v)
        v[500,2]=2.;scores=checker.score(v,np.array([504]))
        self.assertTrue(scores.state_concern.iloc[0]);self.assertEqual(scores.decision.iloc[0],'quarantine')
    def test_admitted_split_purges_and_uses_only_supplied_past(self):
        rng=np.random.default_rng(8);ends=np.arange(14464,28741,10);x=rng.normal(size=(len(ends),54))
        with threadpool_limits(2):
            initial=Snapshot(pickle.dumps(FixedDetector('lagged_cross_ridge',6).fit_initial(x[:200])),2.)
            obs=tuple(Observation(str(e),int(e-64),int(e),tuple(row)) for e,row in zip(ends,x) if e%30!=4)
            trainer=AdmittedTrainer(initial);trainer(initial,obs);record=trainer.record
            self.assertLess(max(record['fit_end_rows']),min(record['calibration_end_rows'])-64)
            self.assertTrue(set(record['fit_end_rows']+record['calibration_end_rows'])<=set(o.end for o in obs))
            with self.assertRaises(ValueError):AdmittedTrainer(initial)(initial,obs[:20])
    def test_complete_twenty_streams_without_reserved_test_files(self):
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
            with contextlib.redirect_stdout(io.StringIO()):run(root)
            output=root/'outputs/integration/swat_context_admission_v1';summary=pd.read_csv(output/'summary.csv')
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
