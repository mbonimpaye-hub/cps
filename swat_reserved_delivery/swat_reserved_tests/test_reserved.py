from pathlib import Path
import contextlib,io,json,pickle,shutil,tempfile,unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from swat_context import Context
from swat_magnitude_context import MagnitudeContext
from swat_bounded_detectors import FixedDetector,detector_features
from run_swat_reserved_replay import freeze,validate_lock,run

HERE=Path(__file__).resolve().parents[1]
class ReservedTests(unittest.TestCase):
    def fixture(self,root):
        delivery=root/'governance_delivery';delivery.mkdir()
        names=list(json.loads((HERE/'swat_reserved_dependencies.json').read_text()))+['run_swat_reserved_replay.py','swat_reserved_protocol_v1.json','swat_reserved_dependencies.json']
        for name in names:
            dest=delivery/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(HERE/name,dest)
        source=root/'data/processed/swat/partitioned_scaled_v1';source.mkdir(parents=True)
        base=root/'outputs/integration/swat_detector_comparison_v1';base.mkdir(parents=True)
        numeric=['FIT101','LIT101','FIT201','LIT301','FIT301','LIT401']+[f'AIT{700+i}' for i in range(19)]
        channels=numeric+[f'P{700+i}' for i in range(26)]
        (source/'metadata.json').write_text(json.dumps({'process_channels':channels}))
        parameters=pd.DataFrame({'channel':channels,'centre':np.zeros(51),'scale':np.ones(51),'training_min':np.zeros(51),'training_max':np.ones(51)})
        parameters.to_csv(source/'scaler_parameters.csv',index=False)
        scaling=root/'configs/swat/scaling_v1';scaling.mkdir(parents=True)
        shutil.copy2(source/'scaler_parameters.csv',scaling/'scaler_parameters.csv')
        start=pd.Timestamp('2015-12-27 16:30:00')
        (root/'configs/swat/partition_plan_v1.json').write_text(json.dumps({'partitions':[{'name':'benign_test','start_inclusive':str(start),'end_exclusive':str(start+pd.Timedelta(seconds=63000)),'expected_rows':63000}]}))
        rng=np.random.default_rng(10);t=np.arange(63000)
        values=np.column_stack([np.sin(t/100)[:,None]+rng.normal(0,.03,(63000,25)),np.ones((63000,26))])
        frame=pd.DataFrame(values,columns=channels);frame.insert(0,'timestamp',pd.date_range(start,periods=len(values),freq='s'))
        frame.to_parquet(source/'benign_test.parquet',index=False)
        historical=values[:6000]
        x=detector_features(historical[:,:25],np.arange(64,len(historical),10))
        model=FixedDetector('lagged_cross_ridge',25).fit_initial(x[:200]);folder=base/'lagged_cross_ridge';folder.mkdir()
        (folder/'initial_model.bin').write_bytes(pickle.dumps(model,protocol=5))
        (folder/'initial_configuration.json').write_text(json.dumps({'threshold':float(np.quantile(-model.score_samples(x),.99))}))
        np.savez_compressed(base/'numeric_references.npz',normal=x[:12],controls=x[:24]+5)
        (base/'provenance.json').write_text(json.dumps({'numeric_channels':numeric}))
        (base/'condition_grid.json').write_text(json.dumps({'six_channels':numeric[:6],'scopes':['six_channels','variable_numeric_channels'],'directions':[-1,1],'amplitudes_training_range':[.1,.25,.5]}))
        original=Context(list(range(25)),list(range(25,51)),channels).fit(historical)
        original.calibrate(historical)
        checker=MagnitudeContext.from_frozen(original);checker.calibrate_magnitude(historical)
        context=root/'outputs/integration/swat_context_magnitude_v2';context.mkdir(parents=True)
        (context/'checker.bin').write_bytes(pickle.dumps(checker,protocol=5))
        (context/'checker_thresholds.json').write_text(json.dumps(checker.thresholds))
        pd.DataFrame(checker.normalization).to_csv(context/'normalization.csv',index=False)
        return source

    def test_freeze_uses_no_model_loading_scoring_or_dataframe_reads(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(2):
            root=Path(tmp);self.fixture(root)
            with patch('pickle.loads',side_effect=AssertionError('deserialization during freeze')),patch('pandas.read_parquet',side_effect=AssertionError('dataframe read during freeze')),contextlib.redirect_stdout(io.StringIO()):
                lock=freeze(root)
            self.assertEqual(lock['protocol']['source_partition'],'benign_test')
            self.assertFalse((root/'outputs/integration/swat_reserved_replay_v1.attempt.json').exists())
            with self.assertRaises(ValueError):freeze(root)

    def test_changed_frozen_artifact_blocks_before_evaluation_attempt(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(2):
            root=Path(tmp);self.fixture(root)
            with contextlib.redirect_stdout(io.StringIO()):freeze(root)
            p=root/'outputs/integration/swat_context_magnitude_v2/normalization.csv';p.write_text(p.read_text()+'\n')
            with self.assertRaises(ValueError):run(root)
            self.assertFalse((root/'outputs/integration/swat_reserved_replay_v1.attempt.json').exists())

    def test_failed_attempt_is_recorded_and_not_silently_repeated(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(2):
            root=Path(tmp);self.fixture(root)
            with contextlib.redirect_stdout(io.StringIO()):freeze(root)
            with patch('run_swat_reserved_replay._run_locked',side_effect=RuntimeError('injected infrastructure failure')):
                with self.assertRaises(RuntimeError):run(root)
            p=root/'outputs/integration/swat_reserved_replay_v1.attempt.json'
            self.assertEqual(json.loads(p.read_text())['status'],'failed')
            with self.assertRaises(FileExistsError):run(root)

    def test_complete_eighty_runs_only_reserved_normal_source_no_recalibration(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(2):
            root=Path(tmp);self.fixture(root)
            with contextlib.redirect_stdout(io.StringIO()):freeze(root)
            with patch.object(MagnitudeContext,'calibrate_magnitude',side_effect=AssertionError('recalibration')),patch.object(Context,'fit',side_effect=AssertionError('checker refitting')),contextlib.redirect_stdout(io.StringIO()):run(root)
            folder=root/'outputs/integration/swat_reserved_replay_v1'
            s=pd.read_csv(folder/'summary.csv')
            self.assertEqual(len(s),80);self.assertEqual(len(pd.read_csv(folder/'paired_effects.csv')),24)
            self.assertEqual(len(pd.read_csv(folder/'legitimate_shift_cost.csv')),48)
            self.assertEqual(len(pd.read_csv(folder/'legitimate_shift_probes.csv')),288)
            self.assertTrue(json.loads((folder/'provenance.json').read_text())['future_probe_causality_verified'])
            self.assertEqual(json.loads((folder.with_name(folder.name+'.attempt.json')).read_text())['status'],'completed')
            for name in s.variant.unique():
                fixed=folder/name/'fixed_unconditional/training.json';split=folder/name/'split_control/training.json'
                if fixed.exists() and split.exists():
                    a=json.loads(fixed.read_text());b=json.loads(split.read_text())
                    self.assertEqual(a['fit_end_rows'],b['fit_end_rows']);self.assertEqual(a['calibration_end_rows'],b['calibration_end_rows'])
                p=folder/name/'contextual/training.json'
                if p.exists():
                    d=json.loads(p.read_text());e=pd.read_parquet(folder/name/'context.parquet');admitted=set(e.loc[e.decision.eq('admit'),'end'])
                    self.assertTrue(set(d['fit_end_rows']+d['calibration_end_rows'])<=admitted)
                    self.assertLess(max(d['fit_end_rows']),min(d['calibration_end_rows'])-64)
            with self.assertRaises(ValueError):run(root)
