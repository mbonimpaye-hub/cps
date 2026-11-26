"""Fixed residual calibration rules. No predictor fitting or adaptation."""
import numpy as np

RULES=('archived_global','matched_global','channel_calibrated')


def calibration_masks(source_rows, first_source_row, n_rows):
    rows=np.asarray(source_rows,dtype=np.int64)
    boundary=int(first_source_row)+int(n_rows)//2
    first=rows<boundary
    second=(rows-59)>=boundary
    if (first&second).any() or first.sum()<100 or second.sum()<100:
        raise ValueError('Insufficient disjoint calibration support')
    return first,second,boundary


def calibrate(residuals,first,second,archived_threshold):
    q=np.asarray(residuals,dtype=float)
    if q.ndim!=2 or not np.isfinite(q).all() or (q<0).any():
        raise ValueError('Invalid residual matrix')
    first=np.asarray(first,dtype=bool);second=np.asarray(second,dtype=bool)
    if len(first)!=len(q) or len(second)!=len(q) or (first&second).any():
        raise ValueError('Overlapping or invalid calibration masks')
    if first.sum()<100 or second.sum()<100:raise ValueError('Insufficient calibration data')
    scales=np.maximum(np.quantile(q[first],.99,axis=0,method='higher'),.01)
    global_scores=np.log1p(q[second].max(axis=1))
    corrected_scores=np.log1p((q[second]/scales).max(axis=1))
    return {'channel_scales':scales,
            'thresholds':{'archived_global':float(archived_threshold),
                          'matched_global':float(np.quantile(global_scores,.99,method='higher')),
                          'channel_calibrated':float(np.quantile(corrected_scores,.99,method='higher'))}}


def score_rules(residuals,calibration):
    q=np.asarray(residuals,dtype=float)
    if q.ndim!=2 or not np.isfinite(q).all() or (q<0).any():raise ValueError('Invalid residual matrix')
    original=np.log1p(q.max(axis=1))
    corrected=np.log1p((q/calibration['channel_scales']).max(axis=1))
    return {'archived_global':original,'matched_global':original.copy(),'channel_calibrated':corrected}


def paired(clean,probe,threshold):
    a=np.asarray(clean)>threshold;b=np.asarray(probe)>threshold
    if len(a)!=len(b) or not len(a):raise ValueError('Invalid paired cohort')
    extra=(~a)&b;suppressed=a&(~b)
    return {'windows':len(a),'clean_alarm_windows':int(a.sum()),'probe_alarm_windows':int(b.sum()),
            'additional_alarm_windows':int(extra.sum()),'suppressed_alarm_windows':int(suppressed.sum()),
            'additional_alarm_fraction':float(extra.mean()),'probe_alarm_fraction':float(b.mean())}
