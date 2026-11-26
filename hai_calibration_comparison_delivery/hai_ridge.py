"""Fixed CPU cross-channel ridge baseline; no self-target inputs."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CONFIG = dict(window=60, stride=10, neighbours=5, lags=[1, 5],
              ridge_alpha=1.0, maximum_fit_windows=12000,
              residual_quantile=.95, residual_floor=.01,
              threshold_quantile=.99, maximum_development_alarm_fraction=.02,
              maximum_four_hour_alarm_fraction=.05)


def endpoints(n):
    return np.arange(CONFIG['window']-1, n, CONFIG['stride'], dtype=np.int64)


def design(values, ends, neighbours):
    # Only OTHER channels, at t-1 and t-5, in stable neighbour order.
    return np.column_stack([values[ends-lag, channel]
                            for channel in neighbours for lag in CONFIG['lags']])


class Detector:
    def fit(self, values, channels, fit_ends=None):
        x = np.asarray(values, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(channels) or not np.isfinite(x).all():
            raise ValueError('Invalid fitting values')
        if len(channels) < CONFIG['neighbours']+1:
            raise ValueError('Insufficient eligible targets; no neighbour fallback')
        self.channels = list(channels)
        available = endpoints(len(x))
        if fit_ends is None:
            indices = np.linspace(0, len(available)-1,
                                  min(len(available), CONFIG['maximum_fit_windows']), dtype=int)
            ends = available[indices]
        else:
            ends = np.asarray(fit_ends, dtype=np.int64)
        if len(ends) < 100 or not np.isin(ends, available).all():
            raise ValueError('Insufficient or invalid fitting endpoints')
        self.fit_ends = ends.copy()
        self.models, self.neighbours, self.scales = [], [], []
        # Pearson correlation on these fixed training endpoints only. Stable
        # schema-order ties; constant sampled vectors have association zero.
        y = x[ends]
        y0 = y-y.mean(axis=0)
        lagged = x[ends-1]
        lag0 = lagged-lagged.mean(axis=0)
        denom = np.sqrt((y0*y0).sum(axis=0)[:, None] * (lag0*lag0).sum(axis=0)[None, :])
        corr = np.divide(y0.T @ lag0, denom, out=np.zeros_like(denom), where=denom>0)
        for j in range(len(channels)):
            ranked = sorted((k for k in range(len(channels)) if k != j),
                            key=lambda k: (-abs(corr[j, k]), k))
            near = ranked[:CONFIG['neighbours']]
            model = make_pipeline(StandardScaler(), Ridge(alpha=CONFIG['ridge_alpha']))
            features = design(x, ends, near)
            model.fit(features, y[:, j])
            residual = np.abs(y[:, j]-model.predict(features))
            scale = max(float(np.quantile(residual, CONFIG['residual_quantile'])),
                        CONFIG['residual_floor'])
            self.models.append(model)
            self.neighbours.append(near)
            self.scales.append(scale)
        self.scales = np.asarray(self.scales)
        return self

    def components(self, values, ends=None):
        x = np.asarray(values, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.channels) or not np.isfinite(x).all():
            raise ValueError('Invalid scoring values')
        ends = endpoints(len(x)) if ends is None else np.asarray(ends, dtype=np.int64)
        if len(ends) == 0 or (ends < CONFIG['window']-1).any() or (ends >= len(x)).any():
            raise ValueError('Invalid scoring support')
        residuals = np.column_stack([
            np.abs(x[ends, j]-model.predict(design(x, ends, self.neighbours[j]))) / self.scales[j]
            for j, model in enumerate(self.models)])
        scores = np.log1p(residuals.max(axis=1))
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite scores')
        return ends, scores, residuals
