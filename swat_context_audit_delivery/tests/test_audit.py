import unittest
import numpy as np
from swat_context import Context
from audit_swat_context import audit

class AuditTests(unittest.TestCase):
    def checker(self):
        rng=np.random.default_rng(12);t=np.arange(3000)
        v=np.column_stack([np.sin(t/40)+rng.normal(0,.01,len(t)),np.sin(t/40)+rng.normal(0,.01,len(t)),np.ones(len(t))])
        checker=Context([0,1],[2],['a','b','state']).fit(v);checker.calibrate(v)
        return checker,v
    def test_exact_aggregate_reproduction_and_no_model_mutation(self):
        import pickle
        checker,v=self.checker();before=pickle.dumps(checker);ends=np.arange(64,len(v),10)
        report,scores,individual=audit(checker,v,ends);saved=checker.score(v,ends)
        for k in scores:np.testing.assert_array_equal(scores[k],saved[k])
        self.assertEqual(len(report),len(checker.models));self.assertEqual(before,pickle.dumps(checker))
    def test_magnitude_change_remains_visible_when_rank_saturates(self):
        checker,v=self.checker()
        for m in checker.models:m['reference']=np.array([0.])
        ends=np.arange(64,len(v),10);a,s,_=audit(checker,v,ends)
        changed=v.copy();changed[:,0]+=10;b,t,_=audit(checker,changed,ends)
        np.testing.assert_array_equal(s['cross'],t['cross'])
        self.assertTrue((b.current_residual_max>a.current_residual_max).any())
    def test_invalid_support_and_nonfinite_telemetry_fail(self):
        checker,v=self.checker()
        with self.assertRaises(ValueError):audit(checker,v,[63])
        v[500,0]=np.nan
        with self.assertRaises(ValueError):audit(checker,v,[504])
    def test_complete_audit_all_conditions_without_reserved_files(self):
        from pathlib import Path
        import contextlib,io,json,pickle,shutil,tempfile
        import pandas as pd
        import swat_context,run_swat_poisoning,swat_comparison_helpers
        from audit_swat_context import run
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);delivery=root/'governance_delivery';delivery.mkdir()
            for module in (swat_context,run_swat_poisoning,swat_comparison_helpers):shutil.copy2(module.__file__,delivery/Path(module.__file__).name)
            source=root/'data/processed/swat/partitioned_scaled_v1';source.mkdir(parents=True)
            prior=root/'outputs/integration/swat_context_admission_v1';prior.mkdir(parents=True)
            base=root/'outputs/integration/swat_detector_comparison_v1';base.mkdir(parents=True)
            channels=['FIT301','LIT101','P101'];t=np.arange(86400);rng=np.random.default_rng(6)
            cal=np.column_stack([np.sin(t/40)+rng.normal(0,.01,len(t)),np.sin(t/40)+rng.normal(0,.01,len(t)),np.ones(len(t))]);v=cal[:43200].copy()
            checker=Context([0,1],[2],channels).fit(cal[:3000]);saved=checker.calibrate(cal)
            saved.to_parquet(prior/'calibration_scores.parquet',index=False)
            (prior/'checker.bin').write_bytes(pickle.dumps(checker));(prior/'checker_thresholds.json').write_text(json.dumps(checker.thresholds))
            (source/'metadata.json').write_text(json.dumps({'process_channels':channels}))
            pd.DataFrame({'channel':channels,'training_min':[0.,0.,1.],'training_max':[1.,1.,1.],'scale':[1.,1.,1.]}).to_csv(source/'scaler_parameters.csv',index=False)
            for name,values in [('calibration',cal),('development',v)]:
                f=pd.DataFrame(values,columns=channels);f.insert(0,'timestamp',pd.date_range('2015-01-01',periods=len(values),freq='s'));f.to_parquet(source/f'{name}.parquet',index=False)
            grid={'six_channels':channels[:2],'scopes':['six_channels','variable_numeric_channels'],'directions':[-1,1],'amplitudes_training_range':[.1,.25,.5]}
            (base/'condition_grid.json').write_text(json.dumps(grid));ends=np.arange(64,43200,10)
            streams=[(a[0],run_swat_poisoning.interventions(v,0,1.,a)[0]) for a in run_swat_poisoning.VARIANTS]
            streams += [(name,swat_comparison_helpers.shifted(v,[0,1],np.array([1.,1.,0.]),14400,d,a)) for name,scope,d,a in swat_comparison_helpers.scenario_grid(grid) if scope is not None]
            for name,values in streams:
                (prior/name).mkdir();checker.score(values,ends).to_parquet(prior/name/'context.parquet',index=False)
            before=(prior/'checker.bin').read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):run(root)
            output=next((root/'outputs/audit').glob('swat_context_residuals_*'))
            self.assertEqual(len(pd.read_csv(output/'component_saturation.csv')),42)
            self.assertTrue(json.loads((output/'audit_record.json').read_text())['saved_scores_reproduced_exactly'])
            self.assertEqual(before,(prior/'checker.bin').read_bytes())
