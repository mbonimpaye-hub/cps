import pickle
import unittest
from adaptation_governance import Observation, Snapshot
from adaptation_governance.adapters import iforest_trainer, sklearn_iforest_score

try:
    import numpy as np
    import sklearn
    AVAILABLE = True
except ImportError:
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, 'Optional numpy/scikit-learn not installed')
class AdapterTests(unittest.TestCase):
    def test_real_iforest_refit_and_holdout_threshold(self):
        from sklearn.ensemble import IsolationForest
        x=np.arange(300,dtype=float)
        base=IsolationForest(n_estimators=10,random_state=42).fit(x[:,None])
        parent=Snapshot(pickle.dumps(base,protocol=5),.7)
        rows=tuple(Observation(str(i),i,i,(float(i),)) for i in range(300))
        trainer=iforest_trainer(trees=10,min_fit=50,min_calibration=20)
        result=trainer(parent,rows)
        child=pickle.loads(result.artifact)
        expected=IsolationForest(n_estimators=10,max_samples=240,
                                 random_state=42,n_jobs=2).fit(x[:240,None])
        np.testing.assert_array_equal(child.score_samples(x[:,None]),
                                      expected.score_samples(x[:,None]))
        threshold=float(np.quantile(-expected.score_samples(x[240:,None]),
                                    .99,method='higher'))
        self.assertEqual(result.threshold,threshold)
        self.assertTrue(np.isfinite(sklearn_iforest_score(result,(10.,))))
        self.assertEqual(parent.threshold,.7)

    def test_overlapping_training_windows_are_purged(self):
        from sklearn.ensemble import IsolationForest
        rows=tuple(Observation(str(i),i-59,i,(float(i),)) for i in range(300))
        parent=Snapshot(b'unused',1.)
        child=iforest_trainer(trees=10,min_fit=50,min_calibration=20)(parent,rows)
        # Holdout starts at end=240, raw_start=181. Fit ends must be <181.
        model=pickle.loads(child.artifact)
        self.assertEqual(model.max_samples_,181)
        self.assertEqual(parent.artifact,b'unused')

    def test_insufficient_disjoint_data_errors(self):
        rows=tuple(Observation(str(i),i-100,i,(float(i),)) for i in range(120))
        with self.assertRaises(ValueError):
            iforest_trainer(min_fit=50,min_calibration=20)(Snapshot(b'',1.),rows)

if __name__=='__main__':unittest.main()
