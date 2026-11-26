"""Frozen context evidence: qualified numeric regression plus observed state support."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from adaptation_governance.engine import Admission


def midpoint(reference, values):
    return (np.searchsorted(reference, values, side='left') +
            np.searchsorted(reference, values, side='right')) / (2. * len(reference))


def inputs(v, times, target, neighbours, kind):
    if kind == 'temporal':
        return np.column_stack([v[times-lag, target] for lag in range(1,6)])
    return np.column_stack([v[times-lag, j] for lag in (0,1) for j in neighbours])


def regressor():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.))


class Context:
    def __init__(self, numeric_indices, state_indices, names):
        self.numeric = list(numeric_indices); self.states = list(state_indices); self.names = names
        self.models = []; self.qualification = []

    def fit(self, values):
        # No calibration, development, protected reference, or detector features used here.
        v = np.asarray(values, float)
        if not np.isfinite(v).all(): raise ValueError('Nonfinite context fitting data')
        a, b = int(.70*len(v)), int(.85*len(v))
        blocks = [np.arange(5,a,10), np.arange(a+5,b,10), np.arange(b+5,len(v),10)]
        if min(map(len,blocks)) < 30: raise ValueError('Insufficient context qualification blocks')
        variable = [j for j in self.numeric if np.ptp(v[blocks[0],j]) > 0]
        for target in self.numeric:
            others = [j for j in variable if j != target]
            neighbours = []
            if target in variable and others:
                # Stable sorting fixes ties by stored channel order.
                y = v[blocks[0],target]; yc = y-y.mean()
                xx = v[blocks[0]][:,others]; xx = xx-xx.mean(axis=0)
                corr = np.abs(yc@xx / np.sqrt((yc@yc)*(xx*xx).sum(axis=0)))
                neighbours = [others[k] for k in np.argsort(-corr, kind='stable')[:5]]
            for kind in ('temporal','cross'):
                skills = []; qualified = target in variable and (kind=='temporal' or bool(neighbours))
                if qualified:
                    model = regressor().fit(inputs(v,blocks[0],target,neighbours,kind),v[blocks[0],target])
                    centre = np.median(v[blocks[0],target])
                    for times in blocks[1:]:
                        y = v[times,target]; baseline = np.mean((y-centre)**2)
                        skill = 1-np.mean((y-model.predict(inputs(v,times,target,neighbours,kind)))**2)/baseline if baseline>0 else None
                        skills.append(skill)
                        qualified &= bool(np.ptp(y)>0 and skill is not None and skill>0)
                self.qualification.append({'channel':self.names[target],'kind':kind,
                    'qualified':bool(qualified),'validation_skills':skills,
                    'neighbours':[self.names[j] for j in neighbours] if kind=='cross' else []})
                if qualified:
                    times=np.arange(5,len(v),10)
                    model=regressor().fit(inputs(v,times,target,neighbours,kind),v[times,target])
                    self.models.append({'target':target,'kind':kind,'neighbours':neighbours,'model':model})
        self.state_values={j:set(v[:,j]) for j in self.states}
        self.transitions={j:set(zip(v[:-1,j],v[1:,j])) for j in self.states}
        if any(not any(m['kind']==kind for m in self.models) for kind in ('temporal','cross')):
            raise ValueError('No qualified predictors for a required numeric component')
        return self

    def calibrate(self, values):
        v=np.asarray(values,float); middle=len(v)//2
        if not np.isfinite(v).all(): raise ValueError('Nonfinite calibration')
        times=np.arange(5,middle,10)
        for m in self.models:
            m['reference']=np.sort(np.abs(v[times,m['target']]-m['model'].predict(
                inputs(v,times,m['target'],m['neighbours'],m['kind']))))
        # Reset lag/window support at the half boundary; never mix calibration halves.
        half=v[middle:]; ends=np.arange(64,len(half),10)
        raw=self.score(half,ends,decisions=False)
        self.thresholds={kind:{'admit':float(np.quantile(raw[kind],.95,method='higher')),
                              'reject':float(np.quantile(raw[kind],.995,method='higher'))}
                         for kind in ('temporal','cross')}
        return self.score(half,ends)

    def score(self, values, ends, decisions=True):
        v=np.asarray(values,float); ends=np.asarray(ends,int)
        if (ends<64).any() or (ends>=len(v)).any(): raise ValueError('Invalid window support')
        finite=np.isfinite(v).all(axis=1)
        safe=np.where(np.isfinite(v),v,0.)
        times=np.arange(5,len(v)); ranks={k:np.zeros(len(v)) for k in ('temporal','cross')}
        for m in self.models:
            residual=np.abs(safe[times,m['target']]-m['model'].predict(inputs(safe,times,m['target'],m['neighbours'],m['kind'])))
            ranks[m['kind']][times]=np.maximum(ranks[m['kind']][times],midpoint(m['reference'],residual))
        # A row's rank includes five seconds of causal history; the 60-second window has 65-second support.
        out=pd.DataFrame({'end':ends})
        for kind in ranks:
            out[kind]=[ranks[kind][e-59:e+1].max() for e in ends]
        concerns=np.zeros(len(v),bool)
        for j in self.states:
            concerns |= ~np.isin(safe[:,j],list(self.state_values[j]))
            concerns[1:] |= np.array([(x,y) not in self.transitions[j] for x,y in zip(safe[:-1,j],safe[1:,j])])
        out['evidence_available']=[bool(finite[e-64:e+1].all()) for e in ends]
        out['state_concern']=[bool(concerns[e-59:e+1].any()) for e in ends]
        if decisions:
            reject=np.zeros(len(out),bool);admit=out.evidence_available.to_numpy() & ~out.state_concern.to_numpy()
            for kind,t in self.thresholds.items():
                reject |= out[kind].to_numpy()>t['reject']
                admit &= out[kind].to_numpy()<=t['admit']
            out['decision']=np.where(out.evidence_available & reject,'reject',np.where(admit,'admit','quarantine'))
        return out


def admission(row):
    return Admission(str(row.decision),bool(row.evidence_available),'frozen contextual checker')
