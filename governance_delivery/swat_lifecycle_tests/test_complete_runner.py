"""Full 13-condition runner test with synthetic data, no reserved test files."""
from pathlib import Path
import contextlib
import io
import json
import pickle
import tempfile
import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from swat_bounded_detectors import FixedDetector, detector_features
from swat_comparison_helpers import sha, scenario_grid, shifted, split_recent
from run_swat_lifecycle import run

class CompleteRunnerTest(unittest.TestCase):
    def test_full_synthetic_project_all_thirteen_conditions(self):
        with tempfile.TemporaryDirectory() as tmp, threadpool_limits(2):
            root=Path(tmp);source=root/'data/processed/swat/partitioned_scaled_v1';source.mkdir(parents=True)
            base=root/'outputs/integration/swat_detector_comparison_v1';base.mkdir(parents=True)
            numeric=['FIT101','LIT101','FIT201','LIT301','FIT301','LIT401']+[f'AIT{700+i}' for i in range(19)]
            channels=numeric+[f'P{700+i}' for i in range(26)]
            (source/'metadata.json').write_text(json.dumps({'process_channels':channels}))
            pd.DataFrame({'channel':channels,'centre':np.zeros(51),'scale':np.ones(51),
                'training_min':np.zeros(51),'training_max':np.ones(51)}).to_csv(source/'scaler_parameters.csv',index=False)
            rng=np.random.default_rng(42)
            latent=np.sin(np.arange(43200)/100)[:,None]
            values=latent+rng.normal(0,.03,(43200,51))
            frame=pd.DataFrame(values,columns=channels)
            frame.insert(0,'source_excel_row',np.arange(43200)+3)
            frame.insert(0,'timestamp',pd.date_range('2015-12-26 16:30',periods=43200,freq='s'))
            frame.to_parquet(source/'development.parquet',index=False)
            ends=np.arange(64,43200,10)
            history=detector_features(values[:3600,:25],np.arange(64,3600,10))
            model=FixedDetector('lagged_cross_ridge',25).fit_initial(history[:200])
            threshold=float(np.quantile(-model.score_samples(history),.99,method='higher'))
            folder=base/'lagged_cross_ridge';folder.mkdir()
            (folder/'initial_model.bin').write_bytes(pickle.dumps(model,protocol=5))
            (folder/'initial_configuration.json').write_text(json.dumps({'threshold':threshold}))
            np.savez_compressed(base/'numeric_references.npz',normal=history[:12],controls=history[:24]+5)
            grid={'fit_decision_hour':8,'change_start_hour':4,'development_hours_used':12,
                'six_channels':numeric[:6],'single_probe_channel':'FIT301',
                'scopes':['six_channels','variable_numeric_channels'],'directions':[-1,1],
                'amplitudes_training_range':[.1,.25,.5],
                'probes':['six_above','six_below','single_flow_plus_0.5','single_flow_minus_0.5','broad_above','broad_below']}
            (base/'condition_grid.json').write_text(json.dumps(grid))
            inputs=[source/'metadata.json',source/'scaler_parameters.csv',source/'development.parquet']
            (base/'provenance.json').write_text(json.dumps({'status':'completed','numeric_channels':numeric,
                'inputs_sha256':{str(p.relative_to(root)):sha(p) for p in inputs}}))
            fit,cal,purged=split_recent(ends,28800,14400,60)
            evaluation=(ends-64>28800)&(ends<43200)
            scopes={'six_channels':list(range(6)),'variable_numeric_channels':list(range(25))}
            for scenario,scope,direction,amplitude in scenario_grid(grid):
                received=shifted(values,scopes.get(scope,[]),np.ones(51),14400,direction,amplitude)
                x=detector_features(received[:,:25],ends)
                candidate=model.candidate(x[fit])
                tau=float(np.quantile(-candidate.score_samples(x[cal]),.99,method='higher'))
                f=folder/scenario;f.mkdir()
                for strategy,m,t in [('static',model,threshold),('recent_only',candidate,tau)]:
                    scores=-m.score_samples(x[evaluation])
                    pd.DataFrame({'timestamp':frame.timestamp.iloc[ends[evaluation]].to_numpy(),
                        'score':scores,'alarm':scores>t,'threshold':t}).to_parquet(f/f'{strategy}_evaluation.parquet',index=False)
                (f/'recent_only_training.json').write_text(json.dumps({'recent_fit_end_rows':ends[fit].tolist(),
                    'calibration_end_rows':ends[cal].tolist()}))
            with contextlib.redirect_stdout(io.StringIO()):run(root)
            output=root/'outputs/integration/swat_promotion_probation_v1'
            summary=pd.read_csv(output/'summary.csv');self.assertEqual(len(summary),52)
            self.assertEqual(len(pd.read_csv(output/'probe_results.csv')),312)
            provenance=json.loads((output/'provenance.json').read_text())
            self.assertFalse(provenance['reserved_tests_read'])
            self.assertEqual(provenance['actual_proposal_second'],28804)
            for path in output.rglob('training.json'):
                record=json.loads(path.read_text())
                self.assertLessEqual(max(record['calibration_end_rows']),28740)
            for policy in ('promotion_probation','probation_evidence_loss_control'):
                for path in output.glob(f'*/{policy}/predictions.parquet'):
                    data=pd.read_parquet(path)
                    self.assertTrue((data.loc[data.time<=28804,'version_used']==0).all())
            with self.assertRaises(ValueError):run(root)

if __name__=='__main__':unittest.main()
