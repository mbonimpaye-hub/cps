import unittest
try:
    import numpy as np
    AVAILABLE=True
except ImportError:AVAILABLE=False
from adaptation_governance.windows import window_features

@unittest.skipUnless(AVAILABLE,'Optional numpy not installed')
class WindowTests(unittest.TestCase):
    def test_order_and_exact_pilot_equivalence(self):
        x=np.arange(240,dtype=float).reshape(80,3)
        ends=np.array([59,69,79])
        expected=[]
        for end in ends:
            b=x[end-59:end+1]
            expected.append(np.concatenate([b.mean(axis=0),b.std(axis=0,ddof=0),
                                            b[-1],b[-1]-b[0]]))
        np.testing.assert_array_equal(window_features(x,ends),expected)
    def test_source_boundary(self):
        with self.assertRaises(ValueError):window_features(np.zeros((80,3)),np.array([58]))
