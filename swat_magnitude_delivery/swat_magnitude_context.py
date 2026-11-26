"""Single fixed magnitude revision; saved context predictors are never refitted."""
import copy
import numpy as np
import pandas as pd
from swat_context import Context, inputs

class MagnitudeContext(Context):
    @classmethod
    def from_frozen(cls, original):
        obj=cls.__new__(cls);obj.__dict__=copy.deepcopy(original.__dict__)
        obj.normalization=[]
        return obj

    def fit(self,*args,**kwargs):
        raise RuntimeError('Magnitude revision must reuse frozen predictors')

    def calibrate_magnitude(self, calibration):
        v=np.asarray(calibration,float)
        if not np.isfinite(v).all():raise ValueError('Nonfinite calibration')
        middle=len(v)//2;times=np.arange(5,middle,10)
        for m in self.models:
            residual=np.sort(np.abs(v[times,m['target']]-m['model'].predict(
                inputs(v,times,m['target'],m['neighbours'],m['kind']))))
            np.testing.assert_allclose(residual,m['reference'],rtol=1e-10,atol=1e-12)
            reference_q95=float(np.quantile(m['reference'],.95))
            target_range=float(np.ptp(v[:middle,m['target']]))
            floor=max(1e-12,.001*target_range)
            scale=max(reference_q95,floor)
            m['magnitude_scale']=scale
            self.normalization.append({'kind':m['kind'],'channel':self.names[m['target']],
                'reference_residual_q95':reference_q95,'calibration_half_target_range':target_range,
                'normalization_floor':floor,'floor_applied':reference_q95<floor,'scale':scale})
        half=v[middle:];ends=np.arange(64,len(half),10)
        raw=self.score(half,ends,decisions=False)
        self.thresholds={kind:{'admit':float(np.quantile(raw[kind],.95,method='higher')),
                              'reject':float(np.quantile(raw[kind],.995,method='higher'))}
                         for kind in ('temporal','cross')}
        return self.score(half,ends)

    def score(self, values, ends, decisions=True):
        v=np.asarray(values,float);ends=np.asarray(ends,int)
        # Reuse the exact v1 state support and missingness checks, discarding numeric ranks.
        out=Context.score(self,v,ends,decisions=False)
        safe=np.where(np.isfinite(v),v,0.);times=np.arange(5,len(v))
        magnitudes={k:np.zeros(len(v)) for k in ('temporal','cross')}
        for m in self.models:
            residual=np.abs(safe[times,m['target']]-m['model'].predict(
                inputs(safe,times,m['target'],m['neighbours'],m['kind'])))
            magnitudes[m['kind']][times]=np.maximum(magnitudes[m['kind']][times],residual/m['magnitude_scale'])
        for kind,m in magnitudes.items():
            out[kind]=np.log1p(pd.Series(m).rolling(60,min_periods=60).max().iloc[ends].to_numpy())
        if not np.isfinite(out[['temporal','cross']].to_numpy()).all():raise ValueError('Nonfinite magnitude score')
        if decisions:
            reject=np.zeros(len(out),bool);admit=out.evidence_available.to_numpy() & ~out.state_concern.to_numpy()
            for kind,t in self.thresholds.items():
                reject |= out[kind].to_numpy()>t['reject']
                admit &= out[kind].to_numpy()<=t['admit']
            out['decision']=np.where(out.evidence_available & reject,'reject',np.where(admit,'admit','quarantine'))
        return out
