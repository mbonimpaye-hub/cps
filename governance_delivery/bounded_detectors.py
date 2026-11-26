"""Two fixed numeric-channel detectors. No adaptation policy or evaluation labels."""
from copy import deepcopy
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from adaptation_governance.windows import window_features


def detector_features(values, ends):
    """60-second summaries plus numeric readings at endpoint lags 1..5."""
    values = np.asarray(values, dtype=float)
    ends = np.asarray(ends, dtype=np.int64)
    if len(ends) and (ends.min() < 64 or ends.max() >= len(values)):
        raise ValueError('Insufficient causal source support')
    return np.column_stack([window_features(values, ends)] +
                            [values[ends - lag] for lag in range(1, 6)])


class FixedDetector:
    def __init__(self, kind, channels, seed=42, initial_epochs=20, candidate_epochs=10):
        if kind not in ('lagged_cross_ridge', 'small_autoencoder'):
            raise ValueError('Unknown detector')
        self.kind, self.channels, self.seed = kind, channels, seed
        self.initial_epochs, self.candidate_epochs = initial_epochs, candidate_epochs

    def _validate(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != 9 * self.channels or not np.isfinite(x).all():
            raise ValueError('Wrong or nonfinite detector inputs')
        return x

    def _ridge_input(self, x, j):
        c = self.channels
        neighbours = self.neighbours[j]
        # Other channels at t-1 and t-5. Target's own readings are excluded.
        return np.column_stack([x[:, 4*c + neighbours], x[:, 8*c + neighbours]])

    def _residual(self, x):
        c = self.channels
        if self.kind == 'lagged_cross_ridge':
            prediction = np.column_stack([m.predict(self._ridge_input(x, j))
                                           for j, m in enumerate(self.models)])
            return np.abs(x[:, 2*c:3*c] - prediction)
        transformed = (x[:, :4*c] - self.feature_center) / self.feature_scale
        errors = transformed - self.network.predict(transformed)
        return np.sqrt(np.mean(errors.reshape(len(x), 4, c) ** 2, axis=1))

    def fit_initial(self, x):
        x = self._validate(x)
        c = self.channels
        if self.kind == 'lagged_cross_ridge':
            target = x[:, 2*c:3*c]
            centered = target - target.mean(axis=0)
            norm = np.sqrt((centered ** 2).sum(axis=0))
            denominator = norm[:, None] * norm[None, :]
            correlation = np.divide(centered.T @ centered, denominator,
                                    out=np.zeros((c, c)), where=denominator > 0)
            self.neighbours = []
            for j in range(c):
                order = np.argsort(-np.abs(correlation[j]), kind='stable')
                self.neighbours.append(np.asarray([i for i in order if i != j][:min(5, c-1)]))
            self._fit_ridge(x)
        else:
            current = x[:, :4*c]
            self.feature_center = current.mean(axis=0)
            self.feature_scale = np.maximum(current.std(axis=0), .05)
            self.network = MLPRegressor(hidden_layer_sizes=(64, 16, 64), activation='tanh',
                solver='adam', alpha=1e-4, batch_size=min(256, len(x)),
                learning_rate_init=.001, shuffle=True, random_state=self.seed,
                early_stopping=False)
            transformed = (current - self.feature_center) / self.feature_scale
            for _ in range(self.initial_epochs):
                self.network.partial_fit(transformed, transformed)
        self.residual_scale = np.maximum(np.quantile(self._residual(x), .95, axis=0), .01)
        return self

    def _fit_ridge(self, x):
        c = self.channels
        self.models = []
        for j in range(c):
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            model.fit(self._ridge_input(x, j), x[:, 2*c + j])
            self.models.append(model)

    def candidate(self, x):
        x = self._validate(x)
        result = deepcopy(self)
        if self.kind == 'lagged_cross_ridge':
            result._fit_ridge(x)
        else:
            transformed = (x[:, :4*self.channels] - self.feature_center) / self.feature_scale
            result.network.batch_size = min(256, len(x))
            for _ in range(self.candidate_epochs):
                result.network.partial_fit(transformed, transformed)
        # Neighbours, input normalization and residual scaling remain frozen.
        return result

    def score_samples(self, x):
        x = self._validate(x)
        score = np.log1p(np.max(self._residual(x) / self.residual_scale, axis=1))
        if not np.isfinite(score).all():
            raise ValueError('Nonfinite residual scores')
        return -score  # Same score_samples convention as the archived IF.
