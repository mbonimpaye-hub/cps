from pathlib import Path
import contextlib,io,json,pickle,shutil,sys,tempfile,unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'swat_ablation_delivery'))
sys.path.insert(0,str(HERE.parent/'swat_ablation_delivery/tests'))
import run_calibration as r
from test_ablation import simple_stream,AffineFixture,make_project
a=r.a

class CalibrationTests(unittest.TestCase):
    def fixture(self):
        ends,x,obs,e=simple_stream()
        # Admission removes high-score holdout rows, so a nontrivial threshold
        # selection contrast exists with weights held exactly fixed.
        x[:,0]=np.linspace(0,1,len(x))
        obs=tuple(a.Observation(str(int(t)),int(t-64),int(t),tuple(row)) for t,row in zip(ends,x))
        initial=a.Snapshot(pickle.dumps(AffineFixture()),.8)
        _,hold,_,_=r.common_split(obs,e)
        last=hold[len(hold)//2][0].end
        e.loc[e.end>=last,'decision']='quarantine'
        return initial,ends,x,obs,e
    def test_boundaries_chosen_before_admission(self):
        initial,ends,x,obs,e=self.fixture();f,h,p,_=r.common_split(obs,e)
        other=e.copy();other['decision']='reject'
        ff,hh,pp,_=r.common_split(obs,other)
        self.assertEqual([o.end for o,_ in f],[o.end for o,_ in ff]);self.assertEqual(p,pp)
        self.assertEqual([o.end for o,_ in h],[o.end for o,_ in hh])
    def test_same_model_and_fit_ids_across_calibration_conditions(self):
        initial,_,_,obs,e=self.fixture();results=r.fit_and_calibrate(initial,obs,e)
        for offset in (0,2):
            x,rx=results[offset];y,ry=results[offset+1]
            self.assertEqual(x.artifact,y.artifact);self.assertEqual(rx['fit_end_rows'],ry['fit_end_rows'])
            self.assertNotEqual(x.threshold,y.threshold)
    def test_holdout_selection_only_changes_threshold(self):
        initial,_,_,obs,e=self.fixture();rs=r.fit_and_calibrate(initial,obs,e)
        x,rx=rs[0];y,ry=rs[1]
        self.assertGreater(x.threshold,y.threshold)
        self.assertTrue(set(ry['calibration_end_rows'])<set(rx['calibration_end_rows']))
    def test_fit_holdout_support_is_disjoint_for_all_cells(self):
        initial,_,_,obs,e=self.fixture()
        for c,record in r.fit_and_calibrate(initial,obs,e):
            self.assertIsNotNone(c)
            self.assertLess(max(record['fit_end_rows']),min(record['common_holdout_end_rows'])-64)
    def test_future_values_and_decisions_do_not_change_candidates(self):
        initial,ends,x,obs,e=self.fixture();first=r.fit_and_calibrate(initial,obs,e)
        changed=tuple(o if o.end<=a.PROPOSAL else a.Observation(o.sample_id,o.start,o.end,(999.,)) for o in obs)
        ec=e.copy();ec.loc[ec.end>a.PROPOSAL,'decision']='reject'
        second=r.fit_and_calibrate(initial,changed,ec)
        self.assertEqual([(c.digest if c else None,d) for c,d in first],[(c.digest if c else None,d) for c,d in second])
    def test_holdout_values_cannot_change_fitted_weights(self):
        initial,ends,x,obs,e=self.fixture();first=r.fit_and_calibrate(initial,obs,e)
        start=first[0][1]['common_holdout_end_rows'][0]-64
        changed=tuple(o if o.end<start else a.Observation(o.sample_id,o.start,o.end,(999.,)) for o in obs)
        second=r.fit_and_calibrate(initial,changed,e)
        for (c,_),(d,_) in zip(first,second):self.assertEqual(c.artifact,d.artifact)
    def test_insufficient_admitted_holdout_is_not_silently_unfiltered(self):
        initial,_,_,obs,e=self.fixture();_,hold,_,_=r.common_split(obs,e)
        e.loc[e.end.isin([o.end for o,_ in hold]),'decision']='quarantine'
        results=r.fit_and_calibrate(initial,obs,e)
        self.assertIsNotNone(results[0][0]);self.assertIsNone(results[1][0]);self.assertIsNone(results[3][0])
        self.assertEqual(results[1][1]['calibration_windows'],0)
    def test_insufficient_fit_preserves_unavailable_cells(self):
        initial,_,_,obs,e=self.fixture();e['decision']='reject'
        results=r.fit_and_calibrate(initial,obs,e)
        self.assertEqual(len(results),4);self.assertIsNone(results[2][0]);self.assertIsNone(results[3][0])
    def test_parent_is_unchanged(self):
        initial,_,_,obs,e=self.fixture();b=initial.artifact;r.fit_and_calibrate(initial,obs,e);self.assertEqual(initial.artifact,b)

class IntegrationTests(unittest.TestCase):
    def test_complete_prior_ablation_and_diagnostic_with_no_reserved_files(self):
        with tempfile.TemporaryDirectory() as t,threadpool_limits(2):
            root=Path(t);make_project(root)
            shutil.copytree(a.HERE,root/'swat_ablation_delivery',ignore=shutil.ignore_patterns('__pycache__'))
            cfg=root/'configs/swat/admission_promotion_ablation_v1';cfg.mkdir(parents=True)
            with contextlib.redirect_stdout(io.StringIO()):oldlock=a.lock_payload(root)
            a.dump(cfg/'lock.json',oldlock)
            with contextlib.redirect_stdout(io.StringIO()):a.execute(root)
            original={str(p.relative_to(root)):a.sha(p) for p in root.rglob('*') if p.is_file()}
            with contextlib.redirect_stdout(io.StringIO()):lock=r.payload(root)
            dc=root/'configs/swat/calibration_selection_diagnostic_v1';dc.mkdir(parents=True);a.dump(dc/'lock.json',lock)
            with contextlib.redirect_stdout(io.StringIO()):r.execute(root)
            out=root/'outputs/diagnostics/swat_calibration_selection_v1'
            s=pd.read_csv(out/'calibration_summary.csv');self.assertEqual(len(s),80)
            self.assertEqual(len(pd.read_csv(out/'within_model_calibration_changes.csv')),40)
            self.assertEqual(len(pd.read_csv(out/'forced_utility.csv')),48)
            self.assertEqual(len(pd.read_csv(out/'forced_poisoning_effects.csv')),24)
            for _,g in s.groupby(['variant','fit_filter']):
                if g.status.eq('fitted').all():self.assertEqual(g.model_sha256.nunique(),1)
            self.assertEqual(json.loads((out/'decision.json').read_text())['policy_deployments_executed'],0)
            for name,h in original.items():self.assertEqual(a.sha(root/name),h,name)
            with self.assertRaises(ValueError):
                # Existing output is blocked; never replace a completed diagnostic.
                with contextlib.redirect_stdout(io.StringIO()):r.execute(root)
            changed=root/'outputs/integration/swat_admission_promotion_ablation_v1/summary.csv'
            changed.write_text(changed.read_text()+'\n')
            with self.assertRaises(ValueError):
                with contextlib.redirect_stdout(io.StringIO()):r.verify(root)
            self.assertFalse((root/'data/raw').exists())

if __name__=='__main__':unittest.main()
