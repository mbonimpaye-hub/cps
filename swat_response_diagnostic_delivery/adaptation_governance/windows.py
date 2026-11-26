"""Shared feature construction matching the existing pilot feature order."""
def window_features(values, ends, window=60):
    import numpy as np
    values=np.asarray(values,dtype=float)
    ends=np.asarray(ends)
    if values.ndim!=2 or window<2 or ends.ndim!=1 or ends.dtype.kind not in 'iu':
        raise ValueError('Invalid values, endpoints or window')
    if len(ends) and ((ends<window-1).any() or (ends>=len(values)).any()):
        raise ValueError('Window crosses source boundary')
    features=np.empty((len(ends),4*values.shape[1]),dtype=float)
    for i,end in enumerate(ends):
        block=values[end-window+1:end+1]
        features[i]=np.concatenate([block.mean(axis=0),block.std(axis=0,ddof=0),
                                    block[-1],block[-1]-block[0]])
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite features')
    return features
