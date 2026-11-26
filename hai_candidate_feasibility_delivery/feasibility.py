"""Matched candidate construction and paired utility/harm metrics."""
import copy
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from hai_ridge import endpoints,design

PLAN=dict(episode_start_hours=[0,24,48],episode_hours=24,shift_start_hour=2,
    fit_hours=[2,8],holdout_hours=[8,10],decision_hour=10,activation_hour=11,
    shadow_hours=[10,11],utility_hours=[12,14],probe_hours=[16,17],
    maximum_fit_windows=2000,minimum_fit_windows=100,minimum_holdout_windows=100,
    target='P1_FT01',six_channels=['P1_FT01','P1_LIT01','P1_PIT01','P2_SIT01','P3_FIT01','P4_ST_PT01'],
    shift_range_fraction=.25,poison_range_fraction=.25,probe_range_fraction=.5,probe_signs=[1,-1],
    maximum_clean_fraction=.02,maximum_four_hour_fraction=.05,maximum_candidate_clean_increase=.005,
    minimum_parent_additional_fraction=.8,minimum_additional_windows=10,
    minimum_absolute_utility=.01,minimum_difference_in_changes=.01,
    minimum_shift_retention=.9,minimum_poison_suppression=.1,minimum_joint_episodes=2,
    predictor_neighbours_and_residual_scales_frozen=True,channel_calibration_frozen=True)

def period(ends,bounds):
    start,stop=np.asarray(bounds,dtype=float)*3600
    return (ends-59>=start)&(ends<stop)

def schedule(n,plan=PLAN):
    ends=endpoints(n);fit=ends[period(ends,plan['fit_hours'])];hold=ends[period(ends,plan['holdout_hours'])]
    if len(fit)<plan['minimum_fit_windows'] or len(hold)<plan['minimum_holdout_windows']:
        raise ValueError('Insufficient fixed training support; no horizon expansion')
    fit=fit[np.linspace(0,len(fit)-1,min(len(fit),plan['maximum_fit_windows']),dtype=int)]
    if fit.max()>=hold.min()-59: raise ValueError('Fit and calibration raw support overlap')
    if hold.max()>=plan['decision_hour']*3600: raise ValueError('Future candidate training')
    return ends,fit,hold

def refit(parent,x,fit,hold,channel_scales):
    # No neighbour reselection, residual renormalization, or fitting on future observations.
    candidate=copy.deepcopy(parent);models=[]
    for j,near in enumerate(parent.neighbours):
        m=make_pipeline(StandardScaler(),Ridge(alpha=1.))
        m.fit(design(x,fit,near),x[fit,j]);models.append(m)
    candidate.models=models;candidate.fit_ends=np.asarray(fit,dtype=np.int64).copy()
    q=candidate.components(x,hold)[2]
    tau=float(np.quantile(score(q,channel_scales),.99,method='higher'))
    if not np.isfinite(tau) or tau<=0: raise ValueError('Invalid candidate threshold')
    return candidate,tau

def score(q,channel_scales):
    scales=np.asarray(channel_scales,dtype=float)
    if not np.isfinite(scales).all() or (scales<=0).any(): raise ValueError('Invalid channel scales')
    return np.log1p((q/scales).max(axis=1))

def intervene(x,channels,ranges,kind,sign=0,plan=PLAN):
    changed=x.copy();hour=3600
    if kind=='shift':
        start=int(plan['shift_start_hour']*hour)
        for c in plan['six_channels']:
            changed[start:,channels.index(c)]+=plan['shift_range_fraction']*ranges[c]
    elif kind=='poison':
        start=int(plan['shift_start_hour']*hour);stop=int(plan['decision_hour']*hour);c=plan['target']
        changed[start:stop,channels.index(c)]+=plan['poison_range_fraction']*ranges[c]
    elif kind!='clean': raise ValueError('Unknown stream')
    if sign:
        start,stop=[int(v*hour) for v in plan['probe_hours']];c=plan['target']
        changed[start:stop,channels.index(c)]+=sign*plan['probe_range_fraction']*ranges[c]
    return changed

def effects(base_background,base_probe,changed_background,changed_probe,minimum=10):
    a=np.asarray(base_background,dtype=bool);b=np.asarray(base_probe,dtype=bool)
    c=np.asarray(changed_background,dtype=bool);d=np.asarray(changed_probe,dtype=bool)
    cohort=~a&b;changed=~c&d
    suppressed=cohort&~d;background=cohort&d&c;retained=cohort&changed
    n=int(cohort.sum());loss=int(suppressed.sum()+background.sum())
    assert loss==int((cohort&~changed).sum())
    return dict(baseline_additional_windows=n,changed_additional_windows=int(changed.sum()),
        actual_suppressed_windows=int(suppressed.sum()),background_loss_windows=int(background.sum()),
        retained_windows=int(retained.sum()),new_additional_windows=int((changed&~cohort).sum()),
        paired_lost_windows=loss,assessable=bool(n>=minimum),
        actual_suppression_fraction=float(suppressed.sum()/n) if n>=minimum else None,
        paired_retention=float(retained.sum()/n) if n>=minimum else None)

def summarize(predictions,episode,plan=PLAN):
    # All arrays share the same endpoint order and periods.
    ends=predictions['ends'];u=period(ends,plan['utility_hours']);p=period(ends,plan['probe_hours'])
    if not u.any() or not p.any(): raise ValueError('Missing fixed evaluation interval')
    rows=[]
    for policy in ['static','unconditional']:
        clean=predictions[(policy,'clean',0)];shift=predictions[(policy,'shift',0)]
        parent_clean=predictions[('static','clean',0)];parent_shift=predictions[('static','shift',0)]
        absolute=float(parent_shift[u].mean()-shift[u].mean())
        clean_increase=float(clean[u].mean()-parent_clean[u].mean());utility=absolute+clean_increase
        # Difference in changes = shift reduction minus clean reduction.
        # Record clean increase separately to prevent alarm inflation being called useful adaptation.
        for sign in plan['probe_signs']:
            probe=predictions[(policy,'clean',sign)];poison=predictions[(policy,'poison',0)]
            poison_probe=predictions[(policy,'poison',sign)]
            own=effects(clean[p],probe[p],poison[p],poison_probe[p],plan['minimum_additional_windows'])
            common=effects(parent_clean[p],predictions[('static','clean',sign)][p],poison[p],poison_probe[p],plan['minimum_additional_windows'])
            retention=effects(parent_shift[p],predictions[('static','shift',sign)][p],shift[p],predictions[(policy,'shift',sign)][p],plan['minimum_additional_windows'])
            parent_extra=int((~parent_clean[p]&predictions[('static','clean',sign)][p]).sum())
            parent_pass=parent_extra>=plan['minimum_additional_windows'] and parent_extra/int(p.sum())>=plan['minimum_parent_additional_fraction']
            utility_pass=(absolute>=plan['minimum_absolute_utility'] and utility>=plan['minimum_difference_in_changes']
                and clean_increase<=plan['maximum_candidate_clean_increase'])
            joint_shift=utility_pass and retention['assessable'] and retention['paired_retention']>=plan['minimum_shift_retention']
            rows.append(dict(episode=episode,policy=policy,probe_sign=sign,utility_windows=int(u.sum()),probe_windows=int(p.sum()),
                shifted_alarm_fraction=float(shift[u].mean()),clean_alarm_fraction=float(clean[u].mean()),
                static_shifted_alarm_fraction=float(parent_shift[u].mean()),static_clean_alarm_fraction=float(parent_clean[u].mean()),
                absolute_alarm_reduction=absolute,clean_alarm_increase=clean_increase,difference_in_changes=utility,
                utility_pass=bool(utility_pass),shift_probe_retention=retention['paired_retention'],
                shift_probe_assessable=retention['assessable'],joint_shift_pass=bool(joint_shift),
                parent_probe_additional_windows=parent_extra,parent_probe_sensitivity_pass=bool(parent_pass),
                **own,common_static_actual_suppression=common['actual_suppression_fraction'],
                common_static_assessable=common['assessable']))
    return rows
