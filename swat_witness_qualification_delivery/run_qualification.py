"""Historical disjoint-witness qualification only. No adaptive detector fitting."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import pickle
import platform
import time
import traceback
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
SIX=['FIT101','LIT101','FIT201','LIT301','FIT301','LIT401']
PLAN={'version':'witness_qualification_v1','numeric_channels':25,'groups':3,'channels_per_group':5,
      'split':[.70,.15,.15],'lags':[0,1],'alpha':1.0,'quantile':.995,
      'quantile_method':'higher','window_samples':60,'support_samples':65,'stride':10,
      'majority':2,'minimum_candidate_windows':200,'threads':2,
      'development_read_only_if_all_targets_qualify':True,'effectiveness_evaluation':False}


def require(condition,message):
    if not condition:raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def save_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def choose_groups(first,target):
    require(first.ndim==2 and np.isfinite(first).all(),'Invalid selection data')
    centered=first-first.mean(axis=0)
    norms=np.sqrt((centered**2).sum(axis=0))
    den=norms[target]*norms
    corr=np.divide(centered[:,target]@centered,den,out=np.zeros(first.shape[1]),where=den>0)
    order=np.argsort(-abs(corr),kind='stable')
    varying=np.ptp(first,axis=0)>0
    ranked=[int(j) for j in order if j!=target and varying[j]]
    if len(ranked)<15:return []
    groups=[ranked[k:k+5] for k in [0,5,10]]
    require(len(set(sum(groups,[])))==15 and target not in sum(groups,[]),'Invalid channel disjointness')
    return groups


def xy(block,target,group):
    require(len(block)>=2,'Insufficient lag support')
    return np.column_stack([block[1:,group],block[:-1,group]]),block[1:,target]


def fit_witnesses(values,names):
    require(values.ndim==2 and values.shape[1]==len(names) and len(values)>=100
            and np.isfinite(values).all(),'Invalid historical matrix')
    n=len(values);a=int(n*.70);b=int(n*.85)
    blocks=[values[:a],values[a:b],values[b:]]
    rows=[];models={};target_rows=[]
    for j,name in enumerate(names):
        groups=choose_groups(blocks[0],j)
        target_varies=bool(np.ptp(blocks[0][:,j])>0)
        trained=[];flags=[]
        for r in range(3):
            group=groups[r] if groups else []
            row={'target':name,'witness':r+1,'neighbours':','.join(names[k] for k in group),
                 'target_varies_in_first_block':target_varies,
                 'qualified':False,'reason':'insufficient_disjoint_inputs' if not groups else 'constant_target',
                 'validation1_mse':None,'validation1_baseline_mse':None,'validation1_skill':None,
                 'validation2_mse':None,'validation2_baseline_mse':None,'validation2_skill':None}
            if groups and target_varies:
                x,y=xy(blocks[0],j,group)
                model=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(x,y)
                baseline=float(np.median(blocks[0][:,j]));skills=[]
                for k,block in enumerate(blocks[1:],1):
                    vx,vy=xy(block,j,group)
                    mse=float(np.mean((vy-model.predict(vx))**2))
                    base=float(np.mean((vy-baseline)**2))
                    skill=float(1-mse/base) if base>0 else None
                    row.update({f'validation{k}_mse':mse,f'validation{k}_baseline_mse':base,
                                f'validation{k}_skill':skill})
                    skills.append(skill is not None and skill>0)
                row['qualified']=bool(all(skills));row['reason']='qualified' if row['qualified'] else 'nonpositive_skill'
                trained.append((r,group))
            flags.append(row['qualified']);rows.append(row)
        all_good=bool(all(flags))
        target_rows.append({'target':name,'qualified_witnesses':int(sum(flags)),
                            'all_three_qualified':all_good})
        if all_good:
            models[j]=[]
            for r,group in trained:
                x,y=xy(values,j,group)
                models[j].append({'group':group,'model':make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(x,y)})
    return models,pd.DataFrame(rows),pd.DataFrame(target_rows)


def window_residuals(values,target,witness):
    ends=np.arange(64,len(values),10)
    group=witness['group'];x,y=xy(values,target,group)
    available=np.isfinite(x).all(axis=1)&np.isfinite(y)
    residual=np.full(len(values),np.nan)
    if available.any():
        residual[np.flatnonzero(available)+1]=abs(y[available]-witness['model'].predict(x[available]))
    result=np.asarray([np.max(residual[e-59:e+1]) for e in ends])
    valid=np.asarray([np.isfinite(values[e-64:e+1,sorted(set(group+[target]))]).all() for e in ends])
    valid&=np.isfinite(result)
    return ends,result,valid


def calibrate(models,calibration,names):
    require(len(calibration)%2==0,'Calibration must split exactly in half')
    first,second=np.split(calibration,2)
    rows=[];target_rows=[];votes={}
    for j,witnesses in models.items():
        support=[];availability=[]
        for r,w in enumerate(witnesses,1):
            _,v,valid=window_residuals(first,j,w)
            require(valid.all() and len(v)>0,'Incomplete envelope calibration')
            floor=max(1e-12,.001*float(np.ptp(first[:,j])))
            epsilon=max(float(np.quantile(v,.995,method='higher')),floor)
            w['epsilon']=epsilon
            _,v2,valid2=window_residuals(second,j,w)
            good=valid2&(v2<=epsilon)
            support.append(good);availability.append(valid2)
            rows.append({'target':names[j],'witness':r,'epsilon':epsilon,'floor':floor,
                         'calibration1_windows':len(v),'calibration2_windows':len(v2),
                         'calibration2_available_fraction':float(valid2.mean()),
                         'calibration2_support_fraction':float(good.mean())})
        available=np.all(availability,axis=0)
        vote=available&(np.sum(support,axis=0)>=2)
        votes[j]=vote
        target_rows.append({'target':names[j],'calibration2_windows':len(vote),
                            'calibration2_two_of_three_support_fraction':float(vote.mean())})
    joint=np.zeros(len(np.arange(64,len(second),10)),dtype=bool)
    if len(models)==len(names):joint=np.all(list(votes.values()),axis=0)
    return pd.DataFrame(rows,columns=['target','witness','epsilon','floor','calibration1_windows',
        'calibration2_windows','calibration2_available_fraction','calibration2_support_fraction']), \
        pd.DataFrame(target_rows,columns=['target','calibration2_windows','calibration2_two_of_three_support_fraction']),joint


def state_support(history,values):
    # Uses fixed observed state values/transitions; these are not trusted actuators.
    bad=np.zeros(len(values),dtype=bool)
    for j in range(history.shape[1]):
        seen=set(history[:,j]);transitions=set(zip(history[:-1,j],history[1:,j]))
        bad|=np.asarray([v not in seen for v in values[:,j]])
        bad[1:]|=np.asarray([(a,b) not in transitions for a,b in zip(values[:-1,j],values[1:,j])])
    ends=np.arange(64,len(values),10)
    return np.asarray([not bad[e-59:e+1].any() for e in ends])


def development_availability(models,values,history_states,states):
    require(len(models)==values.shape[1],'Unqualified target cannot be silently omitted')
    target_votes=[]
    for j,witnesses in models.items():
        masks=[];valids=[]
        for w in witnesses:
            ends,res,valid=window_residuals(values,j,w)
            masks.append(valid&(res<=w['epsilon']));valids.append(valid)
        target_votes.append(np.all(valids,axis=0)&(np.sum(masks,axis=0)>=2))
    eligible=np.all(target_votes,axis=0)&state_support(history_states,states)
    interval=(ends-64>=14400)&(ends<=28740)
    # Apply the original buffer's capacity only after eligibility, not by expanding history.
    candidate_ends=ends[interval&eligible][-1440:]
    return pd.DataFrame({'endpoint':ends,'eligible':eligible,'in_candidate_interval':interval}),len(candidate_ends)


def run(root):
    source=root/'data/processed/swat/partitioned_scaled_v1'
    schema=root/'outputs/integration/swat_detector_comparison_v1/provenance.json'
    inputs=[source/'metadata.json',source/'scaler_parameters.csv',schema,
            source/'context_fit.parquet',source/'calibration.parquet']
    require(all(p.is_file() for p in inputs),'Missing historical input; no fallback search is performed')
    metadata=json.loads((source/'metadata.json').read_text())
    prior=json.loads(schema.read_text())
    numeric=prior['numeric_channels'];channels=metadata['process_channels']
    require(len(numeric)==25 and len(set(numeric))==25 and len(channels)==51 and set(numeric)<=set(channels),
            'Unexpected channel schema')
    states=[c for c in channels if c not in numeric]
    hashes={str(p):sha(p) for p in inputs+[Path(__file__)]}
    for p in inputs:
        expected=prior.get('inputs_sha256',{}).get(str(p.relative_to(root)))
        if expected:require(hashes[str(p)]==expected,f'Historical input changed: {p.name}')
    def read(name,rows):
        frame=pd.read_parquet(source/f'{name}.parquet',columns=['timestamp']+channels)
        require(len(frame)==rows and frame.timestamp.is_unique and
                frame.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all(),f'Invalid clock: {name}')
        require(np.isfinite(frame[channels].to_numpy(float)).all(),f'Nonfinite data: {name}')
        return frame
    history=read('context_fit',86400);calibration=read('calibration',86400)
    require(history.timestamp.iloc[-1]+pd.Timedelta(seconds=1)==calibration.timestamp.iloc[0],
            'Historical partitions not adjacent')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=root/'outputs/diagnostics'/f'swat_witness_qualification_v1_{stamp}'
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/'plan.json',PLAN);save_json(out/'input_lock.json',hashes)
    save_json(out/'status.json',{'status':'running'})
    started=time.perf_counter()
    try:
        with threadpool_limits(2):
            print('Qualifying three disjoint witnesses per target ...',flush=True)
            models,qualification,targets=fit_witnesses(history[numeric].to_numpy(float),numeric)
            print(f'All-three-qualified targets: {len(models)} /25',flush=True)
            individual,majority,joint=calibrate(models,calibration[numeric].to_numpy(float),numeric)
            qualification.to_csv(out/'witness_qualification.csv',index=False)
            targets.to_csv(out/'target_qualification.csv',index=False)
            individual.to_csv(out/'calibration_witness_coverage.csv',index=False)
            majority.to_csv(out/'calibration_target_coverage.csv',index=False)
            (out/'qualified_witnesses.bin').write_bytes(pickle.dumps({'numeric':numeric,'models':models,'plan':PLAN},protocol=5))
            dev_read=False;count=None
            if len(models)==25:
                path=source/'development.parquet';require(path.is_file(),'Missing development partition')
                hashes[str(path)]=sha(path)
                # Development is opened only after successful historical target qualification.
                development=read('development',86400).iloc[:43200];dev_read=True
                require(development.timestamp.iloc[0]>calibration.timestamp.iloc[-1],'Development precedes calibration')
                availability,count=development_availability(models,development[numeric].to_numpy(float),
                    history[states].to_numpy(float),development[states].to_numpy(float))
                availability.to_csv(out/'clean_development_availability.csv',index=False)
            proceed=bool(len(models)==25 and count>=200)
            reason='insufficient_qualified_targets' if len(models)<25 else ('insufficient_candidate_windows' if not proceed else 'qualified_for_next_protocol_design')
        save_json(out/'input_lock.json',hashes)
        require(all(sha(Path(p))==digest for p,digest in hashes.items()),'Input changed during qualification')
        result={'status':'completed','all_three_qualified_targets':len(models),'targets_total':25,
            'qualified_witnesses_total':int(qualification.qualified.sum()),'witnesses_total':75,
            'all_target_calibration2_support_fraction':float(joint.mean()),
            'all_target_calibration2_evidence_available':bool(len(models)==25),
            'development_telemetry_read':dev_read,'eligible_candidate_windows':count,
            'proceed_to_next_protocol_design':proceed,'decision_reason':reason,
            'branch_closed':not proceed,'adaptation_executed':False,'poisoning_evaluated':False,
            'reserved_test_telemetry_read':False,'original_attack_telemetry_read':False,
            'wall_seconds':time.perf_counter()-started,'python':platform.python_version(),
            'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__}
        save_json(out/'summary.json',result);save_json(out/'status.json',{'status':'completed'})
        print('\nTARGET QUALIFICATION\n'+targets.to_string(index=False))
        print('\nQUALIFICATION DECISION\n'+json.dumps(result,indent=2))
        print(f'\nSaved: {out}')
        print('STOP: this fixed branch is closed; no automatic replacement groups or wider envelopes.' if not proceed else
              'Historical feasibility only. No defense effectiveness established; no full replay launched.')
        return out
    except Exception:
        save_json(out/'status.json',{'status':'failed','error':traceback.format_exc()});raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE.parent)
    args=parser.parse_args();run(args.root.resolve())
