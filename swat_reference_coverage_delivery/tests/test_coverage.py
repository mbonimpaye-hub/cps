from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import contextlib,io,json,pickle,shutil,sys,tempfile,unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'current_sources/governance_delivery'))
import run_coverage as r
sys.path.insert(0,str(HERE.parent/'swat_ablation_delivery/tests'))
from test_ablation import make_project

class CoverageTests(unittest.TestCase):
    def test_fixed_target_rule_and_disjoint_comparison(self):
        model=SimpleNamespace(channels=6,neighbours=[np.array([1]),np.array([0]),np.array([3]),np.array([2]),np.array([5]),np.array([4])])
        names=['FIT301','FIT101','A','B','C','D'];ranges={n:1 for n in names}
        chosen=r.selection(model,names,['FIT301','FIT101'],ranges)
        self.assertEqual(list(chosen),['FIT301','FIT101']);self.assertEqual(chosen['FIT301']['comparison_channel'],'A')
        self.assertFalse(set(chosen['FIT301']['affected'])&set(chosen['FIT301']['comparison_affected']))
    def test_no_comparison_preserved_without_overlap_fallback(self):
        model=SimpleNamespace(channels=3,neighbours=[np.array([1,2]),np.array([0,2]),np.array([0,1])]);names=['FIT301','FIT101','A']
        chosen=r.selection(model,names,names[:2],dict.fromkeys(names,1));self.assertIsNone(chosen['FIT301']['comparison_channel'])
    def test_no_eligible_second_target_stops(self):
        model=SimpleNamespace(channels=2,neighbours=[np.array([1]),np.array([0])]);names=['FIT301','FIT101']
        with self.assertRaises(ValueError):r.selection(model,names,names,{'FIT301':1,'FIT101':0})
    def test_reference_budget_support_sign_and_source_preservation(self):
        v=np.zeros((43200,3));before=v.copy();normal,controls=r.historical_controls(v,[0,1,2],1,4.)
        np.testing.assert_array_equal(v,before);self.assertEqual(normal.shape,(12,27));self.assertEqual(controls.shape,(24,27))
        # Last-value features and lag-one/lag-five numeric features all see the shifted last60 rows.
        np.testing.assert_array_equal(controls[:,2*3+1],np.tile([2.,-2.],12))
        np.testing.assert_array_equal(controls[:,4*3+1],np.tile([2.,-2.],12))
        np.testing.assert_array_equal(controls[:,8*3+1],np.tile([2.,-2.],12))
        np.testing.assert_array_equal(controls[:,2*3+0],np.zeros(24))
    def test_non_anchor_observations_do_not_change_historical_controls(self):
        v=np.zeros((43200,3));a=r.historical_controls(v,[0,1,2],0,2)[1]
        v[100:200]+=100 # Outside every fixed hourly reference support.
        np.testing.assert_array_equal(a,r.historical_controls(v,[0,1,2],0,2)[1])
    def test_coverage_activation_dominance_and_necessity_distinct(self):
        norm=np.array([[2.,0,0],[2,3,0],[2,2,0],[0,0,0]])
        with patch.object(r.m,'components',return_value=(None,None,norm,None)):
            rows=r.coverage(SimpleNamespace(channels=3),np.log(2),np.zeros((4,3)),[0,1],['A','B','C'])
        by={x['response']:x for x in rows};self.assertEqual(by['A']['threshold_exceedance_windows'],3)
        self.assertEqual(by['A']['alarm_dependent_windows'],1);self.assertEqual(by['A']['maximum_windows_ties_included'],3)
        self.assertEqual(by['AFFECTED_SET']['alarm_dependent_windows'],3)
    def test_unassessable_probe_is_missing_not_success(self):
        x=pd.DataFrame({'probe_alarm':[True]*2,'no_probe_alarm':[False]*2});m=r.a.pair_loss(x,x)
        self.assertFalse(m['assessable']);self.assertIsNone(m['harm_criterion_met'])

class IntegrationTests(unittest.TestCase):
    def test_complete_three_arm_runner_with_saved_candidates_and_one_new_fit(self):
        with tempfile.TemporaryDirectory() as tmp,threadpool_limits(2),contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)
            for folder in ['swat_ablation_delivery','swat_mechanism_delivery']:
                shutil.copytree(HERE.parent/folder,root/folder,ignore=shutil.ignore_patterns('__pycache__'))
            v=make_project(root)
            src=root/'data/processed/swat/partitioned_scaled_v1';schema=json.loads((src/'metadata.json').read_text())['process_channels']
            ref=pd.DataFrame(v[:43200],columns=schema);ref.insert(0,'timestamp',pd.date_range('2015-12-25',periods=43200,freq='s'));ref.to_parquet(src/'protected_reference.parquet',index=False)
            normal,_=r.historical_controls(v[:43200],list(range(25)),0,1.)
            base=root/'outputs/integration/swat_detector_comparison_v1';np.savez_compressed(base/'numeric_references.npz',normal=normal,controls=np.vstack([normal,normal])+5)
            cfg=root/'configs/swat/admission_promotion_ablation_v1';cfg.mkdir(parents=True);r.a.dump(cfg/'lock.json',r.a.lock_payload(root));r.a.execute(root)
            lock=r.payload(root);new=root/'configs/swat'/r.RUN;new.mkdir(parents=True);r.a.dump(new/'lock.json',lock)
            source=src/'protected_reference.parquet';raw=source.read_bytes();source.write_bytes(raw+b'tampered')
            with self.assertRaises(ValueError):r.execute(root)
            self.assertFalse((new/'attempt.json').exists());source.write_bytes(raw)
            before={str(p.relative_to(root)):r.a.sha(p) for p in r.source_paths(root)}
            with patch.object(r.a,'train_candidate',wraps=r.a.train_candidate) as trainer:r.execute(root)
            self.assertEqual(trainer.call_count,1)
            out=root/'outputs/diagnostics'/r.RUN;decision=json.loads((out/'decision.json').read_text());self.assertEqual(decision['planned_promotion_cells'],18)
            self.assertEqual(decision['new_candidates_fitted'],1);self.assertEqual(decision['original_gate_decisions_reproduced'],3)
            summary=pd.read_csv(out/'summary.csv');self.assertEqual(len(summary),18)
            for _,part in summary.groupby(['target','case']):self.assertEqual(part.candidate_digest.nunique(),1)
            self.assertEqual(len(pd.read_csv(out/'poisoning_effects.csv')),10);self.assertEqual(len(pd.read_csv(out/'utility.csv')),6)
            self.assertEqual(json.loads((out/'status.json').read_text())['status'],'completed')
            for name,digest in before.items():self.assertEqual(r.a.sha(root/name),digest)
            with self.assertRaises(ValueError):r.execute(root)
            self.assertFalse((root/'data/raw').exists());self.assertFalse((src/'benign_test.parquet').exists())

if __name__=='__main__':unittest.main()
