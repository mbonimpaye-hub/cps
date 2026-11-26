"""Optional adapters. Only load artifacts produced by this trusted project."""
from functools import lru_cache
import math
import pickle
from .engine import Snapshot


@lru_cache(maxsize=16)
def _load(artifact):
    return pickle.loads(artifact)


def sklearn_iforest_score(snapshot, features):
    import numpy as np
    return float(-_load(snapshot.artifact).score_samples(
        np.asarray([features], dtype=float))[0])


def threshold_trainer(scorer, quantile=0.99):
    """Threshold-only update on the admitted buffer, without model fitting."""
    if not 0 < quantile < 1:
        raise ValueError('Invalid quantile')
    def train(parent, observations):
        values = sorted(float(scorer(parent, o.features)) for o in observations)
        if not values or not all(math.isfinite(v) for v in values):
            raise ValueError('Invalid training scores')
        threshold = values[math.ceil(quantile * (len(values)-1))]
        return Snapshot(parent.artifact, threshold)
    return train


def iforest_trainer(quantile=0.99, holdout_fraction=0.20, seed=42,
                    trees=200, min_fit=100, min_calibration=30):
    """Refit on an admitted chronological prefix; calibrate on its suffix.

    Purge fitting windows overlapping the suffix raw support. This is candidate
    calibration data, not prospective shadow evidence or protected references.
    """
    if not 0 < quantile < 1 or not 0 < holdout_fraction < 1:
        raise ValueError('Invalid quantile or holdout fraction')
    def train(parent, observations):
        import numpy as np
        from sklearn.ensemble import IsolationForest
        split = int(len(observations) * (1-holdout_fraction))
        holdout = observations[split:]
        if len(holdout) < min_calibration:
            raise ValueError('Insufficient candidate calibration')
        first_raw = min(o.start for o in holdout)
        fit = [o for o in observations[:split] if o.end < first_raw]
        if len(fit) < min_fit:
            raise ValueError('Insufficient disjoint candidate fitting')
        model = IsolationForest(n_estimators=trees, max_samples=min(256, len(fit)),
                                random_state=seed, n_jobs=2)
        model.fit(np.asarray([o.features for o in fit], dtype=float))
        scores = -model.score_samples(np.asarray([o.features for o in holdout]))
        threshold = float(np.quantile(scores, quantile, method='higher'))
        return Snapshot(pickle.dumps(model, protocol=5), threshold)
    return train
