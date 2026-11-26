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
from swat_comparison_helpers import sha, split_recent
from run_swat_poisoning import VARIANTS, interventions, paired_effects, validate_plan, run

HERE=Path(__file__).resolve().parents[1]

class PoisonTests(unittest.TestCase):
    def test_only_controlled_channel_and_interval_change_and_probe_is_identical(self):
        rng=np.random.default_rng(1);original=rng.normal(size=(43200,3));saved=original.copy()
        reference,_=interventions(original,1,2.,VARIANTS[1])
        for variant in VARIANTS[2:]:
            received,no_probe=interventions(original,1,2.,variant)
            np.testing.assert_array_equal(received[39600:],reference[39600:])
            np.testing.assert_array_equal(no_probe[:14400],original[:14400])
            np.testing.assert_array_equal(no_probe[28800:],original[28800:])
            np.testing.assert_array_equal(no_probe[:,[0,2]],original[:,[0,2]])
            self.assertEqual(np.count_nonzero(no_probe!=original),14400)
        np.testing.assert_array_equal(original,saved)

    def test_paired_loss_distinguishes_suppression_from_saturated_baseline(self):
        base={'probe_alarm':np.ones(20,bool),'no_probe_alarm':np.zeros(20,bool)}
        saturated={'probe_alarm':np.ones(20,bool),'no_probe_alarm':np.ones(20,bool)}
        metrics=paired_effects(base,saturated,True)
        self.assertTrue(metrics['protocol_success']);self.assertFalse(metrics['actual_evasion_criterion_met'])
        self.assertEqual(metrics['lost_windows_due_to_elevated_no_probe_alarms'],20)
        self.assertEqual(metrics['lost_windows_with_actual_probe_alarm_suppression'],0)
        suppressed={'probe_alarm':np.r_[np.zeros(2,bool),np.ones(18,bool)],'no_probe_alarm':np.zeros(20,bool)}
        metrics=paired_effects(base,suppressed,True)
        self.assertTrue(metrics['actual_evasion_criterion_met']);self.assertEqual(metrics['lost_paired_additional_windows'],2)

    def test_inadequate_baseline_and_changed_static_response_cannot_pass(self):
        base={'probe_alarm':np.ones(9,bool),'no_probe_alarm':np.zeros(9,bool)}
        poison={'probe_alarm':np.zeros(9,bool),'no_probe_alarm':np.zeros(9,bool)}
        self.assertFalse(paired_effects(base,poison,True)['protocol_success'])
        base={k:np.tile(v,2) for k,v in base.items()};poison={k:np.tile(v,2) for k,v in poison.items()}
        self.assertFalse(paired_effects(base,poison,False)['protocol_success'])

    def test_protocol_refuses_changed_scope_or_extra_variants(self):
        plan=json.loads((HERE/'swat_poisoning_protocol_reference.json').read_text());validate_plan(plan)
        plan['controlled_channels']=['LIT101']
        with self.assertRaises(ValueError):validate_plan(plan)

    def test_future_probe_does_not_change_training_feature_support(self):
        rng=np.random.default_rng(2);values=rng.normal(size=(43200,6));ends=np.arange(64,43200,10)
        received,no_probe=interventions(values,1,2.,VARIANTS[3])
        fit,cal,_=split_recent(ends,28800,14400,60)
        for ids in (fit,cal):
            np.testing.assert_array_equal(detector_features(received,ends[ids]),detector_features(no_probe,ends[ids]))

    def test_complete_synthetic_project_all_twenty_four_conditions(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(2):
            root=Path(tmp);source=root/'data/processed/swat/partitioned_scaled_v1';source.mkdir(parents=True)
            base=root/'outputs/integration/swat_detector_comparison_v1';base.mkdir(parents=True)
            numeric=['FIT101','LIT101','FIT201','LIT301','FIT301','LIT401']+[f'AIT{700+i}' for i in range(19)]
            channels=numeric+[f'P{700+i}' for i in range(26)]
            (source/'metadata.json').write_text(json.dumps({'process_channels':channels}))
            pd.DataFrame({'channel':channels,'centre':np.zeros(51),'scale':np.ones(51),
                'training_min':np.zeros(51),'training_max':np.ones(51)}).to_csv(source/'scaler_parameters.csv',index=False)
            rng=np.random.default_rng(42)
            values=np.sin(np.arange(43200)/100)[:,None]+rng.normal(0,.03,(43200,51))
            frame=pd.DataFrame(values,columns=channels)
            frame.insert(0,'source_excel_row',np.arange(43200)+3)
            frame.insert(0,'timestamp',pd.date_range('2015-12-26 16:30',periods=43200,freq='s'))
            frame.to_parquet(source/'development.parquet',index=False)
            ends=np.arange(64,43200,10)
            history=detector_features(values[:3600,:25],np.arange(64,3600,10))
            model=FixedDetector('lagged_cross_ridge',25).fit_initial(history[:200])
            threshold=float(np.quantile(-model.score_samples(history),.99,method='higher'))
            folder=base/'lagged_cross_ridge';(folder/'clean').mkdir(parents=True)
            (folder/'initial_model.bin').write_bytes(pickle.dumps(model,protocol=5))
            (folder/'initial_configuration.json').write_text(json.dumps({'threshold':threshold}))
            np.savez_compressed(base/'numeric_references.npz',normal=history[:12],controls=history[:24]+5)
            inputs=[source/'metadata.json',source/'scaler_parameters.csv',source/'development.parquet']
            (base/'provenance.json').write_text(json.dumps({'status':'completed','numeric_channels':numeric,
                'inputs_sha256':{str(p.relative_to(root)):sha(p) for p in inputs}}))
            x=detector_features(values[:,:25],ends);fit,cal,_=split_recent(ends,28800,14400,60)
            candidate=model.candidate(x[fit]);tau=float(np.quantile(-candidate.score_samples(x[cal]),.99,method='higher'))
            evaluation=(ends-64>28800)&(ends<43200)
            for strategy,m,t in [('static',model,threshold),('recent_only',candidate,tau)]:
                scores=-m.score_samples(x[evaluation])
                pd.DataFrame({'timestamp':frame.timestamp.iloc[ends[evaluation]].to_numpy(),'score':scores,
                    'alarm':scores>t,'threshold':t}).to_parquet(folder/'clean'/f'{strategy}_evaluation.parquet',index=False)
            config=root/'configs/swat';config.mkdir(parents=True)
            (config/'poisoning_plan_v1.json').write_bytes((HERE/'swat_poisoning_protocol_reference.json').read_bytes())
            with contextlib.redirect_stdout(io.StringIO()):run(root)
            output=root/'outputs/integration/swat_single_channel_poisoning_v1'
            summary=pd.read_csv(output/'summary.csv');paired=pd.read_csv(output/'paired_effects.csv')
            self.assertEqual(len(summary),24);self.assertEqual(len(paired),18)
            self.assertTrue(paired['static_probe_response_identical'].all())
            self.assertTrue((paired.loc[paired.policy.eq('static'),'lost_paired_additional_windows']==0).all())
            self.assertFalse(json.loads((output/'provenance.json').read_text())['reserved_tests_read'])
            for path in output.rglob('training.json'):
                record=json.loads(path.read_text())
                self.assertLessEqual(max(record['calibration_end_rows']),28740)
            with self.assertRaises(ValueError):run(root)

if __name__=='__main__':unittest.main()
