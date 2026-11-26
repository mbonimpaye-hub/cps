"""Recompute frozen rank/state admission on an unchanged received stream."""
import numpy as np
import pandas as pd


def numeric_scores(frame, artifact, config, cross=False):
    ends = np.arange(64, len(frame), 10)
    sample = np.arange(5, len(frame))
    positions = ends[:, None] - 59 + np.arange(60)[None, :] - 5
    ranks, coverage = [], []
    models = artifact['models']
    if list(models) != config['supported_channels']:
        raise ValueError('Checker supported-channel order differs')
    for channel, model in models.items():
        target = frame[channel].to_numpy(dtype=float)
        if cross:
            neighbours = artifact['neighbour_sets'][channel]
            if neighbours != config['neighbour_sets'][channel]:
                raise ValueError('Cross-channel neighbours differ')
            values = frame[neighbours].to_numpy(dtype=float)
            predictors = np.column_stack([values[sample], values[sample - 1]])
            missing = frame[['missing__' + c for c in [channel] + neighbours]].to_numpy(bool)
            valid = (~missing[sample, 0] & ~missing[sample, 1:].any(axis=1)
                     & ~missing[sample - 1, 1:].any(axis=1))
        else:
            predictors = np.column_stack([target[sample - lag] for lag in range(1, 6)])
            missing = frame['missing__' + channel].to_numpy(bool)
            valid = ~np.column_stack([missing[sample - lag] for lag in range(6)]).any(axis=1)
        residual = np.abs(target[sample] - model.predict(predictors))
        reference = artifact['residual_references'][channel]
        rank = (np.searchsorted(reference, residual, side='left') +
                np.searchsorted(reference, residual, side='right')) / (2.0 * len(reference))
        ranks.append(np.quantile(rank[positions], .90, axis=1))
        coverage.append(valid[positions].all(axis=1))
    mismatch = np.quantile(np.column_stack(ranks), .90, axis=1)
    available = np.column_stack(coverage).all(axis=1)
    decision = np.select([available & (mismatch <= config['admit_threshold']),
                          available & (mismatch >= config['reject_threshold'])],
                         ['admit', 'reject'], default='quarantine')
    return mismatch, available, decision


def state_scores(frame, models):
    n = len(frame)
    unavailable = np.zeros(n, bool)
    unseen = np.zeros(n, bool)
    transitions = np.zeros(n, bool)
    for channel, model in models.items():
        values = frame[channel].to_numpy(float)
        valid = (~frame['missing__' + channel].to_numpy(bool) &
                 np.isclose(values, np.rint(values), rtol=0, atol=1e-8))
        states = np.rint(values).astype(np.int64)
        unavailable |= ~valid
        unseen |= valid & ~np.isin(states, model['states'])
        pair_known = np.zeros(n - 1, bool)
        for previous, current in model['transitions']:
            pair_known |= (states[:-1] == previous) & (states[1:] == current)
        pair_valid = valid[:-1] & valid[1:]
        transitions[1:] |= pair_valid & ~pair_known
        unavailable[1:] |= ~pair_valid
    ends = np.arange(64, n, 10)
    def counts(mask):
        prefix = np.r_[0, np.cumsum(mask, dtype=np.int64)]
        return prefix[ends + 1] - prefix[ends - 59]
    a, b, c = counts(unseen), counts(transitions), counts(unavailable)
    return a, b, c


def reproduce_context(scaled, unscaled_states, temporal, tconfig, cross, cconfig,
                      states, saved_t, saved_c, saved_s, combined):
    """Fail on alignment or reproduction errors, then return available evidence."""
    timestamps = pd.DatetimeIndex(scaled['timestamp'].iloc[64::10])
    for saved in (saved_t, saved_c, saved_s, combined):
        times = pd.DatetimeIndex(pd.to_datetime(saved['timestamp']))
        if not times.is_unique or not times.equals(timestamps):
            raise ValueError('Context timestamp alignment differs')
    if not pd.DatetimeIndex(unscaled_states['timestamp']).equals(
            pd.DatetimeIndex(scaled['timestamp'])):
        raise ValueError('State source timestamps differ')
    t, ta, td = numeric_scores(scaled, temporal, tconfig)
    c, ca, cd = numeric_scores(scaled, cross, cconfig, cross=True)
    for actual, saved, score_column, available, decisions in [
            (t, saved_t, 'temporal_mismatch', ta, td),
            (c, saved_c, 'cross_channel_mismatch', ca, cd)]:
        np.testing.assert_allclose(actual, saved[score_column], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(available, saved['evidence_available'])
        np.testing.assert_array_equal(decisions, saved['pilot_decision'])
    a, b, missing = state_scores(unscaled_states, states)
    for actual, column in [(a, 'unseen_state_samples'),
                            (b, 'unseen_transition_samples'),
                            (missing, 'unavailable_evidence_samples')]:
        np.testing.assert_array_equal(actual, saved_s[column])
    concern = (a > 0) | (b > 0) | (missing > 0)
    np.testing.assert_array_equal(concern, saved_s['provisional_quarantine'])
    reject = (ta & (td == 'reject')) | (ca & (cd == 'reject'))
    admit = ta & ca & (td == 'admit') & (cd == 'admit') & ~concern
    decision = np.select([reject, admit], ['reject', 'admit'], default='quarantine')
    np.testing.assert_array_equal(decision, combined['combined_decision'])
    return pd.DataFrame({'timestamp': timestamps, 'decision': decision,
                         'evidence_available': ta & ca & (missing == 0),
                         'state_concern': concern})
