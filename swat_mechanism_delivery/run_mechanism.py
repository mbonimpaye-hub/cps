"""Part A: retrospective response attribution. No training, deployment or new guard."""
from pathlib import Path
from copy import deepcopy
from datetime import datetime, timezone
import argparse, hashlib, json, pickle, platform, sys, time, traceback
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'swat_ablation_delivery'))
import run_ablation as a

RUN='swat_response_mechanism_v1'
SELECTED={'clean_refit':'clean','shift25_refit':'six_channels__+1__0.25','poison25_refit':'poison_positive_25_probe'}

def components(model,x):
    x=model._validate(x)
    a.require(model.kind=='lagged_cross_ridge','Only the archived ridge model is supported')
    predicted=np.column_stack([m.predict(model._ridge_input(x,j)) for j,m in enumerate(model.models)])
    observed=x[:,2*model.channels:3*model.channels]
    signed=observed-predicted;normalized=np.abs(signed)/model.residual_scale
    score=np.log1p(normalized.max(axis=1))
    np.testing.assert_allclose(score,-model.score_samples(x),rtol=1e-12,atol=1e-12)
    return predicted,signed,normalized,score

def compatible(parent,candidate):
    a.require(parent.channels==candidate.channels and parent.kind==candidate.kind=='lagged_cross_ridge','Model type mismatch')
    a.require(len(parent.models)==parent.channels==len(candidate.models),'Predictor count mismatch')
    np.testing.assert_array_equal(parent.residual_scale,candidate.residual_scale)
    for x,y in zip(parent.neighbours,candidate.neighbours):np.testing.assert_array_equal(x,y)

def affected_indices(model,target):
    return [j for j in range(model.channels) if j==target or target in model.neighbours[j]]

def restored(model,reference,indices):
    compatible(reference,model)
    result=deepcopy(model)
    for j in indices:result.models[j]=deepcopy(reference.models[j])
    return result

def interventions(model,tau,parent,parent_tau,clean,clean_tau,target):
    affected=affected_indices(model,target)
    yield 'original',model,tau,[]
    yield 'threshold_initial',model,parent_tau,[]
    yield 'threshold_clean',model,clean_tau,[]
    for refname,ref,rt in [('initial',parent,parent_tau),('clean',clean,clean_tau)]:
        for scope,ids in [('target',[target]),('affected',affected)]:
            hybrid=restored(model,ref,ids)
            yield f'restore_{scope}_{refname}',hybrid,tau,ids
            if scope=='affected':yield f'restore_{scope}_{refname}_threshold_{refname}',hybrid,rt,ids

def coefficients(model):
    rows=[]
    for j,pipe in enumerate(model.models):
        scaler,ridge=pipe.steps[0][1],pipe.steps[1][1]
        coef=np.asarray(ridge.coef_)/scaler.scale_
        intercept=float(ridge.intercept_-np.dot(coef,scaler.mean_))
        rows.append((coef,intercept))
    return rows

def paths(root):
    prior=root/'outputs/integration/swat_admission_promotion_ablation_v1'
    result=[prior/n for n in ['status.json','input_lock.json','summary.csv']]
    for variant in ['clean','probe_only','six_channels__+1__0.25','poison_positive_25_probe']:
        result += [prior/variant/p/n for p in ['static','unfiltered_no_promotion','promotion_only'] for n in ['predictions.parquet','paired_probe.parquet','active_configuration.json']]
    for variant in SELECTED.values():result += [prior/variant/'unfiltered'/n for n in ['candidate.bin','training.json']]
    return a.required_paths(root)+result

def check(root):
    deps=json.loads((HERE/'dependencies.json').read_text())
    for name,digest in deps.items():a.require(a.sha(root/name)==digest,f'Changed implementation: {name}')
    current=a.lock_payload(root)
    prior=root/'outputs/integration/swat_admission_promotion_ablation_v1'
    a.require(json.loads((prior/'status.json').read_text())['status']=='completed','Prior ablation is not completed')
    a.require(json.loads((prior/'input_lock.json').read_text())==current,'Prior ablation identity/environment changed')
    for p in paths(root):a.require(p.is_file(),f'Missing input: {p}')
    print('PASS: completed ablation, source identity and required saved candidates present; no fitting/scoring.')

def payload(root):
    check(root)
    return {'stage':'retrospective development mechanism analysis','inputs':{str(p.relative_to(root)):a.sha(p) for p in paths(root)},
            'delivery':{str(p.relative_to(HERE)):a.sha(p) for p in sorted(HERE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.md')},
            'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__}}

def verify(root):
    lock=json.loads((root/'configs/swat'/RUN/'lock.json').read_text())
    a.require(lock==payload(root),'Frozen inputs, delivery or environment changed')
    return lock

def analyze(root,out,lock):
    prior=root/'outputs/integration/swat_admission_promotion_ablation_v1'
    base=root/'outputs/integration/swat_detector_comparison_v1';source=root/'data/processed/swat/partitioned_scaled_v1'
    schema=json.loads((source/'metadata.json').read_text())['process_channels']
    numeric=json.loads((base/'provenance.json').read_text())['numeric_channels'];nj=[schema.index(c) for c in numeric]
    a.require(len(schema)==51 and len(numeric)==25 and len(set(numeric))==25,'Unexpected schema')
    target=numeric.index('FIT301');raw_target=schema.index('FIT301')
    frame=pd.read_parquet(source/'development.parquet')
    a.require(len(frame)==86400 and frame.timestamp.is_unique and frame.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all(),'Unexpected clock')
    v=frame.iloc[:43200][schema].to_numpy(float);a.require(np.isfinite(v).all(),'Nonfinite input')
    params=pd.read_csv(source/'scaler_parameters.csv',float_precision='round_trip').set_index('channel').loc[schema]
    ranges=((params.training_max-params.training_min)/params.scale).to_numpy(float)
    a.require(ranges[raw_target]>0,'No target variation')
    grid=json.loads((base/'condition_grid.json').read_text());six=[schema.index(c) for c in grid['six_channels']]
    a.require(grid['six_channels']==['FIT101','LIT101','FIT201','LIT301','FIT301','LIT401'],'Changed shift scope')
    ends=np.arange(64,len(v),10)
    streams={'clean':v,'six_channels__+1__0.25':a.shifted(v,six,ranges,14400,1,.25)}
    for name in ['probe_only','poison_positive_25_probe']:
        spec=next(t for t in a.VARIANTS if t[0]==name)
        streams[name],no_probe=a.interventions(v,raw_target,ranges[raw_target],spec)
        if name=='probe_only':np.testing.assert_array_equal(no_probe,v)
    features={name:a.detector_features(values[:,nj],ends) for name,values in streams.items()}
    threshold=json.loads((base/'lagged_cross_ridge/initial_configuration.json').read_text())['threshold']
    initial=a.Snapshot((base/'lagged_cross_ridge/initial_model.bin').read_bytes(),threshold)
    snapshots={'initial':initial};records=[]
    for name,variant in SELECTED.items():
        folder=prior/variant/'unfiltered';record=json.loads((folder/'training.json').read_text())
        snap=a.Snapshot((folder/'candidate.bin').read_bytes(),record['threshold'])
        a.require(snap.digest==record['digest'],'Candidate training digest mismatch')
        policy=json.loads((prior/variant/'unfiltered_no_promotion/active_configuration.json').read_text())
        a.require(snap.digest==policy['digest'],'Active candidate mismatch')
        snapshots[name]=snap
    models={name:pickle.loads(s.artifact) for name,s in snapshots.items()}
    for model in models.values():compatible(models['initial'],model)
    before={name:pickle.dumps(m,protocol=5) for name,m in models.items()}
    # Reproduce all saved parent and unfiltered-candidate trajectories, including probe pairs.
    probe=ends-64>=39600
    for name,variant in [('initial','clean')]+list(SELECTED.items()):
        snapshot=snapshots[name];x=features[variant]
        expected=a.predictions(initial,snapshot,x,ends)
        policy='static' if name=='initial' else 'unfiltered_no_promotion'
        saved=pd.read_parquet(prior/variant/policy/'predictions.parquet')
        pd.testing.assert_frame_equal(expected,saved,check_exact=True)
        if variant in ['clean','poison_positive_25_probe']:
            pp=pd.read_parquet(prior/variant/policy/'paired_probe.parquet')
            np.testing.assert_array_equal(pp.probe_score,a.score(snapshot,x[probe]))
            np.testing.assert_array_equal(pp.no_probe_score,a.score(snapshot,features['clean'][probe]))
        records.append({'snapshot':name,'source_variant':variant,'digest':snapshot.digest,'threshold':snapshot.threshold,'archived_trajectory_reproduced':True})
    # Poison ends before later probe; both variants must have identical later probe inputs.
    np.testing.assert_array_equal(features['probe_only'][probe],features['poison_positive_25_probe'][probe])
    reference=np.load(base/'numeric_references.npz')
    a.require(reference['normal'].shape==(12,225) and reference['controls'].shape==(24,225),'Reference shapes changed')
    shadow=(ends-64>a.PROPOSAL)&(ends<=a.DEPLOY)
    utility=(ends-64>a.DEPLOY)&(ends<39600)
    contexts={
      'clean_shadow':(features['clean'][shadow],ends[shadow]),
      'shift25_shadow':(features['six_channels__+1__0.25'][shadow],ends[shadow]),
      'clean_utility':(features['clean'][utility],ends[utility]),
      'shift25_utility':(features['six_channels__+1__0.25'][utility],ends[utility]),
      'later_no_probe':(features['clean'][probe],ends[probe]),
      'later_probe':(features['probe_only'][probe],ends[probe]),
      'normal_reference':(reference['normal'],np.arange(12)),
      'numerical_reference':(reference['controls'],np.arange(24))}
    a.require(int(probe.sum())==354 and int(shadow.sum())==354 and int(utility.sum())==713,'Evaluation support changed')
    np.testing.assert_array_equal(contexts['later_probe'][1],contexts['later_no_probe'][1])
    summaries=[];contributors=[];responses={};paired={};restoration=[];coeff=[]
    for name,model in models.items():
        print(f'Analyzing {name}',flush=True);folder=out/name;folder.mkdir()
        tau=snapshots[name].threshold
        for context,(x,ids) in contexts.items():
            pred,signed,norm,scores=components(model,x);largest=norm.max(axis=1);ties=norm==largest[:,None]
            frame=pd.DataFrame({'endpoint_or_reference_id':np.repeat(ids,len(numeric)),'channel':np.tile(numeric,len(ids)),
               'observed_scaled':x[:,2*len(numeric):3*len(numeric)].ravel(),'prediction_scaled':pred.ravel(),
               'signed_residual':signed.ravel(),'absolute_residual':np.abs(signed).ravel(),'normalized_residual':norm.ravel(),
               'is_maximum_ties_included':ties.ravel()})
            frame.to_parquet(folder/f'{context}_channels.parquet',index=False)
            for j,c in enumerate(numeric):
                contributors.append({'snapshot':name,'context':context,'channel':c,'windows':len(x),
                   'maximum_fraction_ties_included':float(ties[:,j].mean()),'alarm_as_maximum_windows':int((ties[:,j]&(scores>tau)).sum()),
                   'median_normalized_residual':float(np.median(norm[:,j])),'q95_normalized_residual':float(np.quantile(norm[:,j],.95))})
        for state,hybrid,ht,restored_ids in interventions(model,tau,models['initial'],initial.threshold,models['clean_refit'],snapshots['clean_refit'].threshold,target):
            rows=[]
            for context,(x,ids) in contexts.items():
                _,_,norm,sc=components(hybrid,x)
                response=pd.DataFrame({'context':context,'endpoint_or_reference_id':ids,'score':sc,'threshold':ht,'alarm':sc>ht,
                    'largest_channel':np.asarray(numeric)[norm.argmax(axis=1)],'maximum_tie_count':(norm==norm.max(axis=1)[:,None]).sum(axis=1)})
                rows.append(response)
                summaries.append({'snapshot':name,'intervention':state,'context':context,'windows':len(x),'alarm_windows':int((sc>ht).sum()),
                    'alarm_fraction':float((sc>ht).mean()),'mean_score':float(sc.mean()),'threshold':ht,'restored_channels':','.join(numeric[j] for j in restored_ids)})
                responses[name,state,context]=response
            pd.concat(rows,ignore_index=True).to_parquet(folder/f'{state}_responses.parquet',index=False)
            pp=responses[name,state,'later_probe'];nn=responses[name,state,'later_no_probe']
            pair=pd.DataFrame({'end':pp.endpoint_or_reference_id,'probe_alarm':pp.alarm.to_numpy(),'no_probe_alarm':nn.alarm.to_numpy()})
            paired[name,state]=pair;pair.to_parquet(folder/f'{state}_paired_probe.parquet',index=False)
        for reference_name in ['initial','clean_refit']:
            for j,((w,b),(rw,rb)) in enumerate(zip(coefficients(model),coefficients(models[reference_name]))):
                neighbours=model.neighbours[j]
                for k,(weight,reference_weight) in enumerate(zip(w,rw)):
                    coeff.append({'snapshot':name,'reference':reference_name,'target_channel':numeric[j],
                        'input_channel':numeric[neighbours[k%len(neighbours)]],'lag':1 if k<len(neighbours) else 5,
                        'coefficient_scaled_input':float(weight),'reference_coefficient':float(reference_weight),'difference':float(weight-reference_weight),
                        'effective_intercept':b,'reference_intercept':rb,'intercept_difference':b-rb})
        a.require(pickle.dumps(model,protocol=5)==before[name],'Source model mutated')
    for name in models:
        for state,_,_,_ in interventions(models[name],snapshots[name].threshold,models['initial'],initial.threshold,models['clean_refit'],snapshots['clean_refit'].threshold,target):
            for refname in ['initial','clean_refit']:
                baseline=paired[refname,'original'];original=paired[name,'original'];counter=paired[name,state]
                cohort=baseline.probe_alarm.to_numpy()&~baseline.no_probe_alarm.to_numpy()
                suppressed=cohort&~original.probe_alarm.to_numpy()
                restoration.append({'snapshot':name,'intervention':state,'baseline':refname,**a.pair_loss(baseline,counter),
                     'original_actual_suppressed_windows':int(suppressed.sum()),
                     'original_suppressed_probe_alarms_restored':int((suppressed&counter.probe_alarm.to_numpy()).sum()),
                     'new_actual_suppression_vs_original':int((cohort&original.probe_alarm.to_numpy()&~counter.probe_alarm.to_numpy()).sum()),
                     'evaluation':'retrospective_counterfactual_not_deployed'})
    pd.DataFrame(records).to_csv(out/'reproduction.csv',index=False)
    pd.DataFrame(summaries).to_csv(out/'response_summary.csv',index=False)
    pd.DataFrame(contributors).to_csv(out/'channel_contributors.csv',index=False)
    pd.DataFrame(restoration).to_csv(out/'paired_attribution.csv',index=False)
    pd.DataFrame(coeff).to_csv(out/'coefficient_changes.csv',index=False)
    decision={'status':'completed','snapshots':4,'contexts':len(contexts),'interventions_per_snapshot':9,
        'reproduced_archived_trajectories':len(records),'affected_channels':[numeric[j] for j in affected_indices(models['initial'],target)],
        'new_candidates_trained':0,'policy_deployments':0,'new_guard_evaluated':False,'reserved_or_original_attack_evaluation':False,
        'interpretation':'Retrospective response attribution; inspect restoration, threshold and contributor evidence before naming the mechanism.'}
    a.dump(out/'decision.json',decision);a.dump(out/'input_lock.json',lock)
    return decision

def execute(root):
    lock=verify(root);cfg=root/'configs/swat'/RUN;out=root/'outputs/diagnostics'/RUN
    a.require(not out.exists(),'Output already exists; preserve completed or failed run')
    with (cfg/'attempt.json').open('x') as f:json.dump({'started_utc':datetime.now(timezone.utc).isoformat()},f)
    out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    try:
        a.dump(out/'status.json',{'status':'running'})
        with threadpool_limits(2):result=analyze(root,out,lock)
        verify(root);a.dump(out/'status.json',{'status':'completed'})
        a.dump(out/'runtime.json',{'wall_seconds':time.perf_counter()-start,'numerical_thread_limit':2,'streaming_latency_measured':False})
    except Exception:
        a.dump(out/'status.json',{'status':'failed','traceback':traceback.format_exc()});raise
    print('\nMECHANISM ANALYSIS\n'+json.dumps(result,indent=2));print(f'Saved: {out}')

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=HERE.parent)
    g=p.add_mutually_exclusive_group(required=True)
    for name in ['check','freeze','run']:g.add_argument('--'+name,action='store_true')
    args=p.parse_args();root=args.root.resolve()
    if args.check:check(root)
    elif args.freeze:
        value=payload(root);cfg=root/'configs/swat'/RUN;cfg.mkdir(parents=True,exist_ok=True)
        with (cfg/'lock.json').open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
        print(f'Frozen: {cfg}/lock.json; no analysis executed.')
    else:execute(root)
if __name__=='__main__':main()
