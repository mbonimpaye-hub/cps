"""Run-bounded lagged cross-channel ridge; fixed CPU implementation."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CHANNELS=[f'xmeas_{i}' for i in range(1,42)]+[f'xmv_{i}' for i in range(1,12)]
CONFIG=dict(support_samples=60,stride=10,lags=[1,5],neighbours=5,ridge_alpha=1.,
    residual_quantile=.95,residual_floor=.01,channel_quantile=.99,channel_floor=.01,
    threshold_quantile=.99,alarm_comparison='strictly_greater',primary_rule='channel_calibrated',
    clean_overall_limit=.02,clean_run_limit=.05,required_clean_run_fraction=.90,
    probe_start_sample=201,probe_end_sample=400,offset_training_range_fraction=.5,
    probe_additional_fraction=.8,minimum_additional_alarms=10,
    required_limited_cases_per_run=2,required_run_fraction=.8,
    single_targets=['xmeas_1','xmeas_7'],six_channels=[f'xmeas_{i}' for i in range(1,7)])

def validate(frame):
    if frame.columns.tolist()!=['faultNumber','simulationRun','sample']+CHANNELS:
        raise ValueError('Unexpected schema/order')
    x=frame.to_numpy(dtype=float)
    if not np.isfinite(x).all(): raise ValueError('Nonfinite telemetry')
    if not frame.faultNumber.eq(0).all(): raise ValueError('Nonzero normal-training fault label')
    for c in ['simulationRun','sample']:
        a=frame[c].to_numpy(dtype=float)
        if (a<=0).any() or (a!=np.floor(a)).any(): raise ValueError('Invalid identifiers')
    seen=set();ends=[]
    ids=frame.simulationRun.to_numpy();samples=frame['sample'].to_numpy()
    boundaries=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1,len(frame)]
    for start,stop in zip(boundaries[:-1],boundaries[1:]):
        run=ids[start]
        if run in seen: raise ValueError('Interleaved run')
        seen.add(run)
        if not np.array_equal(samples[start:stop],np.arange(1,stop-start+1)):
            raise ValueError('Invalid run sample sequence')
        ends.extend(range(start+59,stop,10))
    if not ends: raise ValueError('No valid endpoints')
    return np.asarray(ends,dtype=np.int64)

def design(x,ends,near):
    return np.column_stack([x[ends-lag,j] for j in near for lag in CONFIG['lags']])

class Detector:
    def fit(self,frame):
        ends=validate(frame);x=frame[CHANNELS].to_numpy(dtype=float)
        if len(ends)<10: raise ValueError('Insufficient fitting endpoints')
        self.targets=[j for j in range(52) if np.unique(x[:,j]).size>20]
        if len(self.targets)<6: raise ValueError('Insufficient eligible numeric channels')
        self.models=[];self.neighbours=[];self.scales=[]
        y=x[ends];past=x[ends-1];a=y-y.mean(axis=0);b=past-past.mean(axis=0)
        denom=np.sqrt((a*a).sum(axis=0)[:,None]*(b*b).sum(axis=0)[None,:])
        corr=np.divide(a.T@b,denom,out=np.zeros_like(denom),where=denom>0)
        for j in self.targets:
            near=sorted([k for k in self.targets if k!=j],key=lambda k:(-abs(corr[j,k]),k))[:5]
            model=make_pipeline(StandardScaler(),Ridge(alpha=1.))
            features=design(x,ends,near);model.fit(features,y[:,j])
            residual=np.abs(y[:,j]-model.predict(features))
            self.models.append(model);self.neighbours.append(near)
            self.scales.append(max(float(np.quantile(residual,.95)),.01))
        self.scales=np.asarray(self.scales);self.fit_ids=frame.iloc[ends][['simulationRun','sample']].copy()
        return self

    def residuals(self,frame):
        ends=validate(frame);x=frame[CHANNELS].to_numpy(dtype=float)
        q=np.column_stack([np.abs(x[ends,j]-m.predict(design(x,ends,n)))/s
             for j,m,n,s in zip(self.targets,self.models,self.neighbours,self.scales)])
        if not np.isfinite(q).all(): raise ValueError('Nonfinite residuals')
        return frame.iloc[ends][['simulationRun','sample']].reset_index(drop=True),q

def calibrate(q,ids):
    runs=sorted(ids.simulationRun.unique());cut=len(runs)//2
    if cut<1 or cut==len(runs): raise ValueError('Need disjoint calibration run groups')
    c1=ids.simulationRun.isin(runs[:cut]).to_numpy();c2=~c1
    channel=np.maximum(np.quantile(q[c1],.99,axis=0,method='higher'),.01)
    tau=float(np.quantile(np.log1p((q[c2]/channel).max(axis=1)),.99,method='higher'))
    global_tau=float(np.quantile(np.log1p(q[c2].max(axis=1)),.99,method='higher'))
    return dict(channel_scales=channel,channel_threshold=tau,global_threshold=global_tau,
                c1_runs=[int(r) for r in runs[:cut]],c2_runs=[int(r) for r in runs[cut:]])

def scores(q,cal,rule):
    if rule=='channel_calibrated': return np.log1p((q/cal['channel_scales']).max(axis=1)),cal['channel_threshold']
    if rule=='global_reference': return np.log1p(q.max(axis=1)),cal['global_threshold']
    raise ValueError('Unknown rule')

def probe(frame,channels,sign,ranges):
    modified=frame.copy(deep=True)
    selected=modified['sample'].between(201,400)
    for c in channels: modified.loc[selected,c]+=sign*.5*float(ranges[c])
    return modified

def paired(clean,changed,mask):
    c=np.asarray(clean,dtype=bool)[mask];p=np.asarray(changed,dtype=bool)[mask]
    additional=int((~c&p).sum());suppressed=int((c&~p).sum());n=len(c)
    return dict(pure_windows=n,clean_alarm_windows=int(c.sum()),probe_alarm_windows=int(p.sum()),
        additional_alarm_windows=additional,suppressed_alarm_windows=suppressed,
        additional_alarm_fraction=additional/n if n else None,
        sensitivity_pass=bool(n and additional>=10 and additional/n>=.8))
