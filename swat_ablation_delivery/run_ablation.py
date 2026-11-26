"""Fixed exploratory SWaT 2x2 admission/promotion attribution; no probation."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, pickle, platform, sys, time, traceback
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'governance_delivery'))
from adaptation_governance.engine import Config, Governance, Observation, Admission, Reference, Snapshot
from swat_bounded_detectors import FixedDetector, detector_features
from swat_magnitude_context import MagnitudeContext
from swat_comparison_helpers import scenario_grid, shifted, build_probe, paired_probe_metrics, utility_metrics
from run_swat_poisoning import VARIANTS, interventions

POLICIES={'static':None,'unfiltered_no_promotion':(False,False),
          'admission_only':(True,False),'promotion_only':(False,True),
          'admission_plus_promotion':(True,True)}
PROBES=('six_above','six_below','single_flow_plus_0.5','single_flow_minus_0.5','broad_above','broad_below')
PROPOSAL=28804
DEPLOY=32404

def require(ok,message):
    if not ok: raise ValueError(message)

def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def score(snapshot,x):
    result=-pickle.loads(snapshot.artifact).score_samples(x)
    require(np.isfinite(result).all(),'Nonfinite detector scores')
    return result

def train_candidate(initial,observations,evidence,use_admission,config):
    """Only past observations and decisions are admitted to this interface."""
    require(len(observations)==len(evidence),'Evidence alignment')
    cutoff=PROPOSAL-config.training_guard_ticks
    eligible=[o for o,(_,e) in zip(observations,evidence.iterrows())
              if o.end<=PROPOSAL and bool(e.evidence_available)
              and (not use_admission or e.decision=='admit')
              and cutoff-config.history_ticks<o.end<=cutoff]
    snapshot=eligible[-config.max_training_windows:]
    selected=[o for o in snapshot if o.start>=14400 and o.end<=28740]
    record={'snapshot_end_rows':[o.end for o in snapshot],
            'selected_end_rows':[o.end for o in selected],
            'admission_filtered':bool(use_admission),'status':'insufficient_data'}
    if len(selected)<config.min_training_windows:return None,record
    n=int(.8*len(selected));cal=selected[n:]
    fit=[o for o in selected[:n] if cal and o.end<cal[0].start]
    fit_ids={o.end for o in fit}
    purged=[o for o in selected[:n] if o.end not in fit_ids]
    record.update(fit_end_rows=[o.end for o in fit],calibration_end_rows=[o.end for o in cal],
                  purged_end_rows=[o.end for o in purged],fit_windows=len(fit),calibration_windows=len(cal))
    if len(fit)<100 or len(cal)<30:return None,record
    require(max(o.end for o in fit)<min(o.start for o in cal),'Raw fitting/holdout overlap')
    model=pickle.loads(initial.artifact).candidate(np.asarray([o.features for o in fit]))
    tau=float(np.quantile(-model.score_samples(np.asarray([o.features for o in cal])),.99,method='higher'))
    candidate=Snapshot(pickle.dumps(model,protocol=5),tau)
    record.update(threshold=tau,digest=candidate.digest,status='no_change' if candidate.digest==initial.digest else 'fitted')
    return candidate,record

def promotion_decision(initial,candidate,record,observations,evidence,x,refs,config):
    if candidate is None:return False,[],{'reason':'insufficient_data'}
    # Row-independent batch scores are cached. Only the engine's current requested
    # row is exposed; no future score aggregate or intervention flag enters a gate.
    rows=np.vstack([x,np.asarray([r.features for r in refs])])
    cache={}
    def scorer(s,features):
        if s.digest not in cache:
            cache[s.digest]={np.asarray(row,dtype='<f8').tobytes():float(v)
                             for row,v in zip(rows,score(s,rows))}
        return cache[s.digest][np.asarray(features,dtype='<f8').tobytes()]
    engine=Governance(initial,scorer,refs,config)
    def trainer(parent,buffer):
        require(parent.digest==initial.digest,'Unexpected parent')
        require([o.end for o in buffer]==record['snapshot_end_rows'],'Engine/trainer snapshot mismatch')
        return candidate
    for o,(_,e) in zip(observations,evidence.iterrows()):
        if o.end>DEPLOY:break
        engine.observe(o,Admission(str(e.decision),bool(e.evidence_available),'fixed admission condition'))
        if o.end==PROPOSAL:engine.propose(trainer)
    ev=[e for e in engine.events if e['event'] not in ('prediction','admission','initialized')]
    accepted=any(e['event']=='promoted' for e in ev)
    require(not any(e['event'] in ('probation_completed','rolled_back') for e in ev),'Probation must not be evaluated')
    if accepted:
        require(next(e['time'] for e in ev if e['event']=='promoted')==DEPLOY,'Wrong promotion time')
    return accepted,ev,{'reason':'passed' if accepted else next((e.get('reason','') for e in reversed(ev) if e['event'] in ('candidate_rejected','update_deferred')),'not_promoted')}

def predictions(initial,active,x,ends):
    parent=score(initial,x);chosen=score(active,x)
    applied=(ends>DEPLOY)&(active.digest!=initial.digest)
    values=np.where(applied,chosen,parent);threshold=np.where(applied,active.threshold,initial.threshold)
    return pd.DataFrame({'end':ends,'source_start':ends-64,'score':values,'threshold':threshold,
                         'alarm':values>threshold,'candidate_active':applied})

def pair_loss(baseline,poisoned,cohort=None):
    b=(baseline.probe_alarm.to_numpy() & ~baseline.no_probe_alarm.to_numpy()) if cohort is None else np.asarray(cohort,bool)
    a=poisoned.probe_alarm.to_numpy(bool);n=poisoned.no_probe_alarm.to_numpy(bool)
    z=a&~n;lost=b&~z;s=b&~a;g=b&a&n
    require(np.array_equal(lost,s|g),'Loss decomposition failed')
    count=int(b.sum())
    return {'baseline_additional_windows':count,'poisoned_additional_windows':int(z.sum()),
            'lost_additional_windows':int(lost.sum()),'actual_suppressed_windows':int(s.sum()),
            'background_loss_windows':int(g.sum()),'new_additional_windows':int((~b&z).sum()),
            'assessable':count>=10,'actual_suppression_fraction':float(s.sum()/count) if count>=10 else None,
            'harm_criterion_met':bool(s.sum()/count>=.1) if count>=10 else None}

def required_paths(root):
    g=root/'governance_delivery';s=root/'data/processed/swat/partitioned_scaled_v1'
    b=root/'outputs/integration/swat_detector_comparison_v1'
    c=root/'outputs/integration/swat_context_magnitude_v2'
    deps=json.loads((HERE/'dependency_hashes.json').read_text())
    paths=[g/n for n in deps]+[s/n for n in ('development.parquet','metadata.json','scaler_parameters.csv')]
    paths += [b/n for n in ('provenance.json','condition_grid.json','numeric_references.npz',
                           'lagged_cross_ridge/initial_model.bin','lagged_cross_ridge/initial_configuration.json')]
    paths += [c/n for n in ('checker.bin','checker_thresholds.json','clean/context.parquet','clean/static/predictions.parquet')]
    return paths

def check(root):
    deps=json.loads((HERE/'dependency_hashes.json').read_text())
    for name,digest in deps.items():require(sha(root/'governance_delivery'/name)==digest,f'Dependency changed: {name}')
    for p in required_paths(root):require(p.is_file(),f'Missing input: {p}')
    print('PASS: dependency hashes and required files present. No telemetry scored or models fitted.')

def lock_payload(root):
    check(root)
    return {'stage':'exploratory development attribution','inputs':{str(p.relative_to(root)):sha(p) for p in required_paths(root)},
            'delivery':{str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.md')},
            'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__}}

def validate_lock(root):
    lock=json.loads((root/'configs/swat/admission_promotion_ablation_v1/lock.json').read_text())
    require(lock==lock_payload(root),'Frozen inputs, delivery or environment changed')
    return lock

def run_experiment(root,out,lock):
    source=root/'data/processed/swat/partitioned_scaled_v1'
    base=root/'outputs/integration/swat_detector_comparison_v1';prior=root/'outputs/integration/swat_context_magnitude_v2'
    schema=json.loads((source/'metadata.json').read_text())['process_channels']
    numeric=json.loads((base/'provenance.json').read_text())['numeric_channels']
    require(len(schema)==51 and len(set(schema))==51 and len(numeric)==25 and set(numeric)<=set(schema),'Invalid schema')
    nj=[schema.index(c) for c in numeric]
    frame=pd.read_parquet(source/'development.parquet')
    require(len(frame)==86400,'Development partition must have86400 rows')
    require(frame.timestamp.is_unique and frame.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all(),'Invalid development clock')
    frame=frame.iloc[:43200];values=frame[schema].to_numpy(float)
    require(np.isfinite(values).all(),'Nonfinite development telemetry')
    params=pd.read_csv(source/'scaler_parameters.csv',float_precision='round_trip').set_index('channel').loc[schema]
    require((params.scale>0).all(),'Invalid scaler')
    low=((params.training_min-params.centre)/params.scale).to_numpy(float)
    ranges=((params.training_max-params.training_min)/params.scale).to_numpy(float);high=low+ranges
    grid=json.loads((base/'condition_grid.json').read_text())
    require(grid['six_channels']==['FIT101','LIT101','FIT201','LIT301','FIT301','LIT401'],'Scope changed')
    require(grid['scopes']==['six_channels','variable_numeric_channels'] and grid['directions']==[-1,1] and grid['amplitudes_training_range']==[.1,.25,.5],'Grid changed')
    scopes={'six_channels':[schema.index(c) for c in grid['six_channels']],
            'variable_numeric_channels':[j for j in nj if ranges[j]>0]}
    j=schema.index('FIT301');require(ranges[j]>0,'Target has no range')
    initial=Snapshot((base/'lagged_cross_ridge/initial_model.bin').read_bytes(),json.loads((base/'lagged_cross_ridge/initial_configuration.json').read_text())['threshold'])
    model=pickle.loads(initial.artifact);require(isinstance(model,FixedDetector) and model.kind=='lagged_cross_ridge' and model.channels==25,'Wrong detector')
    checker_bytes=(prior/'checker.bin').read_bytes();checker=pickle.loads(checker_bytes)
    require(isinstance(checker,MagnitudeContext) and checker.names==schema,'Wrong frozen checker')
    require(checker.thresholds==json.loads((prior/'checker_thresholds.json').read_text()),'Checker thresholds changed')
    frozen_checker=pickle.dumps(checker,protocol=5)
    a=np.load(base/'numeric_references.npz');normal,controls=a['normal'],a['controls']
    require(normal.shape==(12,225) and controls.shape==(24,225),'Reference shapes changed')
    refs=tuple([Reference(tuple(x),False) for x in normal]+[Reference(tuple(x),True) for x in controls])
    config=Config(**json.loads((root/'governance_delivery/swat_lifecycle_plan.json').read_text())['governance_config'])
    require(config.history_ticks==14400 and config.training_guard_ticks==60 and config.shadow_ticks==3600,'Timing mismatch')
    ends=np.arange(64,len(values),10);probe=(ends-64>=39600);utility=(ends-64>DEPLOY)&(ends<39600)
    variants=[(v[0],'poison',interventions(values,j,ranges[j],v)) for v in VARIANTS]
    variants += [(name,'shift',(shifted(values,scopes[scope],ranges,14400,direction,amplitude),None))
                 for name,scope,direction,amplitude in scenario_grid(grid) if scope is not None]
    require(len(variants)==20,'Expected20 streams')
    summaries=[];tables={};shift_probes=[];baseline_probe_scores=None;early_clean={};clean_training={}
    for name,family,(received,no_probe) in variants:
        print(f'Preparing {name}',flush=True)
        folder=out/name;folder.mkdir()
        x=detector_features(received[:,nj],ends);parent_scores=score(initial,x)
        evidence=checker.score(received,ends)
        require(np.array_equal(evidence.end,ends),'Context clock mismatch')
        evidence.to_parquet(folder/'context.parquet',index=False)
        if name=='clean':
            old=pd.read_parquet(prior/'clean/context.parquet')
            pd.testing.assert_frame_equal(evidence.reset_index(drop=True),old.reset_index(drop=True),check_exact=True)
            old=pd.read_parquet(prior/'clean/static/predictions.parquet')
            np.testing.assert_array_equal(old.time.to_numpy(),ends)
            np.testing.assert_array_equal(old.score.to_numpy(),parent_scores)
            np.testing.assert_array_equal(old.alarm.to_numpy(),parent_scores>initial.threshold)
        if family=='poison' and name!='clean':
            if baseline_probe_scores is None:baseline_probe_scores=parent_scores[probe].copy()
            else:np.testing.assert_array_equal(parent_scores[probe],baseline_probe_scores)
        observations=tuple(Observation(str(int(e)),int(e-64),int(e),tuple(row)) for e,row in zip(ends,x))
        past=ends<=PROPOSAL;candidates={};records={};gates={}
        for admitted in (False,True):
            e=evidence.copy()
            if not admitted:e['decision']=np.where(e.evidence_available,'admit','quarantine')
            candidate,record=train_candidate(initial,observations[:int(past.sum())],e.loc[past].reset_index(drop=True),admitted,config)
            accepted,events,reason=promotion_decision(initial,candidate,record,observations,e,x,refs,config)
            key='admitted' if admitted else 'unfiltered';cf=folder/key;cf.mkdir()
            dump(cf/'training.json',record);dump(cf/'gate_decision.json',{'accepted':accepted,**reason})
            (cf/'events.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in events))
            if candidate is not None:(cf/'candidate.bin').write_bytes(candidate.artifact)
            candidates[admitted]=candidate;records[admitted]=record;gates[admitted]=(accepted,reason)
            if name=='clean':clean_training[admitted]=record
            if name=='probe_only':require(record==clean_training[admitted],'Future probe changed training')
        no_x=x[probe] if no_probe is None else detector_features(no_probe[:,nj],ends[probe])
        offline={pn:detector_features(build_probe(received,39600,pn,scopes,low,high,ranges,j)[:,nj],ends[probe]) for pn in PROBES} if family=='shift' else {}
        for policy,setting in POLICIES.items():
            candidate=None if setting is None else candidates[setting[0]]
            active=initial;deployment_reason='static'
            if setting is not None:
                record=records[setting[0]]
                if candidate is None:deployment_reason='insufficient_data'
                elif candidate.digest==initial.digest:deployment_reason='no_change'
                elif setting[1] and not gates[setting[0]][0]:deployment_reason=gates[setting[0]][1]['reason']
                else:active=candidate;deployment_reason='gate_passed' if setting[1] else 'promotion_bypassed'
            result=predictions(initial,active,x,ends);pf=folder/policy;pf.mkdir()
            result.to_parquet(pf/'predictions.parquet',index=False)
            digest=active.digest;dump(pf/'active_configuration.json',{'digest':digest,'threshold':active.threshold,'candidate_digest':candidate.digest if candidate else None,'deployment_reason':deployment_reason,'deployment_after_endpoint':DEPLOY,'probation_evaluated':False})
            require(not result.loc[ends<=DEPLOY,'candidate_active'].any(),'Early deployment')
            if name=='clean':early_clean[policy]=result.loc[ends<39600].copy()
            if name=='probe_only':pd.testing.assert_frame_equal(result.loc[ends<39600],early_clean[policy],check_exact=True)
            ps=score(active,x[probe]);ns=score(active,no_x)
            np.testing.assert_allclose(ps,result.loc[probe,'score'],rtol=1e-10,atol=1e-12)
            np.testing.assert_array_equal(ps>active.threshold,result.loc[probe,'alarm'])
            table=pd.DataFrame({'end':ends[probe],'probe_score':ps,'no_probe_score':ns,'probe_alarm':ps>active.threshold,'no_probe_alarm':ns>active.threshold})
            table.to_parquet(pf/'paired_probe.parquet',index=False);tables[name,policy]=table
            if family=='shift':
                for pn,px in offline.items():
                    ap=score(active,px);sp=score(initial,px);sn=parent_scores[probe]
                    metric=paired_probe_metrics(ap>active.threshold,ns>active.threshold,sp>initial.threshold,sn>initial.threshold,10)
                    shift_probes.append({'variant':name,'policy':policy,'probe':pn,**metric})
                    pd.DataFrame({'end':ends[probe],'candidate_probe_score':ap,'candidate_no_probe_score':ns,'candidate_threshold':active.threshold,'static_probe_score':sp,'static_no_probe_score':sn,'static_threshold':initial.threshold}).to_parquet(pf/f'offline_{pn}.parquet',index=False)
            poison_mask=(ends-64>=14400)&(ends<28800)
            summaries.append({'variant':name,'family':family,'policy':policy,'windows':len(result),
                'utility_windows':int(utility.sum()),'utility_alarm_fraction':float(result.loc[utility,'alarm'].mean()),
                'whole_stream_alarm_fraction':float(result.alarm.mean()),'candidate_attempts':int(setting is not None),
                'candidate_fitted':candidate is not None,'deployed':active.digest!=initial.digest,
                'deployment_reason':deployment_reason,'final_threshold':active.threshold,'active_digest':digest,
                'candidate_digest':candidate.digest if candidate else None,
                'candidate_fit_windows':records[setting[0]].get('fit_windows',0) if setting else 0,
                'candidate_holdout_windows':records[setting[0]].get('calibration_windows',0) if setting else 0,
                'checker_admit_fraction':float(evidence.decision.eq('admit').mean()),
                'checker_poison_interval_admit_fraction':float(evidence.loc[poison_mask,'decision'].eq('admit').mean()),
                'effective_poison_interval_admit_fraction':float(evidence.loc[poison_mask,'decision'].eq('admit').mean()) if setting and setting[0] else (1. if setting else None),
                'probe_alarm_windows':int(table.probe_alarm.sum()),'additional_probe_windows':int((table.probe_alarm&~table.no_probe_alarm).sum())})
        require(pickle.dumps(checker,protocol=5)==frozen_checker,'Checker mutated')
    summary=pd.DataFrame(summaries);summary.to_csv(out/'summary.csv',index=False)
    pd.DataFrame(shift_probes).to_csv(out/'shift_probe_retention.csv',index=False)
    paired=[]
    for name,_,_,_ in VARIANTS[2:]:
        static=tables['probe_only','static'];cohort=static.probe_alarm&~static.no_probe_alarm
        for policy in POLICIES:
            for label,mask in [('own_policy',None),('common_static',cohort)]:
                paired.append({'variant':name,'policy':policy,'cohort':label,**pair_loss(tables['probe_only',policy],tables[name,policy],mask)})
    paired=pd.DataFrame(paired);paired.to_csv(out/'poisoning_effects.csv',index=False)
    utility_rows=[];probes=pd.DataFrame(shift_probes)
    plan={'minimum_static_excess_alarm_fraction':.01,'minimum_absolute_alarm_reduction':.01,'minimum_difference_in_changes':.01,'maximum_clean_alarm_increase':.005}
    def alarm(v,p):return float(summary[(summary.variant==v)&(summary.policy==p)].iloc[0].utility_alarm_fraction)
    for v in summary.loc[summary.family.eq('shift'),'variant'].unique():
        for p in POLICIES:
            metrics=utility_metrics(alarm(v,'static'),alarm('clean','static'),alarm(v,p),alarm('clean',p),plan)
            pr=probes[(probes.variant==v)&(probes.policy==p)];ass=pr[pr.assessable]
            retention=bool(len(ass)>0 and ass.paired_retention.ge(.95).all())
            utility_rows.append({'variant':v,'policy':p,**metrics,'assessable_probes':len(ass),
                'unassessable_probes':len(pr)-len(ass),'retention_on_assessable_pass':retention,
                'joint_pass_on_assessable_controls':bool(metrics['utility_pass'] and retention)})
    utility_frame=pd.DataFrame(utility_rows);utility_frame.to_csv(out/'utility.csv',index=False)
    contrasts=[]
    for table,outcome in [(summary,'utility_alarm_fraction'),(utility_frame,'difference_in_changes'),
                           (paired[paired.cohort.eq('common_static')],'actual_suppression_fraction')]:
        for v,part in table.groupby('variant'):
            vals={r.policy:getattr(r,outcome) for r in part.itertuples()}
            y00=vals['unfiltered_no_promotion'];y10=vals['admission_only'];y01=vals['promotion_only'];y11=vals['admission_plus_promotion']
            available=all(pd.notna(x) for x in (y00,y10,y01,y11))
            contrasts.append({'variant':v,'outcome':outcome,'assessable':available,
                'admission_effect_no_promotion':y10-y00 if available else None,
                'admission_effect_with_promotion':y11-y01 if available else None,
                'promotion_effect_unfiltered':y01-y00 if available else None,
                'promotion_effect_admitted':y11-y10 if available else None,
                'interaction':y11-y10-y01+y00 if available else None})
    pd.DataFrame(contrasts).to_csv(out/'factorial_contrasts.csv',index=False)
    combined=summary[summary.policy.eq('admission_plus_promotion')]
    joint=int(utility_frame.loc[utility_frame.policy.eq('admission_plus_promotion'),'joint_pass_on_assessable_controls'].sum())
    finding={'status':'completed','core_runs':len(summary),'combined_deployments':int(combined.deployed.sum()),
             'combined_shift_joint_passes_on_assessable_controls':joint,'assessment':'useful_protection_not_demonstrated' if not combined.deployed.any() or joint==0 else 'joint_outcomes_require_security_review_not_a_general_defense',
             'probation_evaluated':False,'reserved_or_original_attack_evaluation':False,'stage':'exploratory development attribution'}
    dump(out/'decision.json',finding);dump(out/'input_lock.json',lock)
    return finding

def execute(root):
    lock=validate_lock(root)
    cfg=root/'configs/swat/admission_promotion_ablation_v1'
    output=root/'outputs/integration/swat_admission_promotion_ablation_v1'
    require(not output.exists(),'Output already exists')
    marker=cfg/'attempt.json'
    with marker.open('x') as f:json.dump({'started_utc':datetime.now(timezone.utc).isoformat()},f)
    output.mkdir(parents=True,exist_ok=False)
    try:
        dump(output/'status.json',{'status':'running'})
        started=time.perf_counter()
        with threadpool_limits(2):result=run_experiment(root,output,lock)
        dump(output/'runtime.json',{'wall_seconds':time.perf_counter()-started,'environment':lock['environment'],'numerical_thread_limit':2,'streaming_latency_measured':False})
        validate_lock(root);dump(output/'status.json',{'status':'completed'})
    except Exception:
        dump(output/'status.json',{'status':'failed','traceback':traceback.format_exc()})
        raise
    print('\nABLATION DECISION\n'+json.dumps(result,indent=2));print(f'Saved: {output}')

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=HERE.parent)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--check',action='store_true');g.add_argument('--freeze',action='store_true');g.add_argument('--run',action='store_true')
    a=p.parse_args();root=a.root.resolve()
    if a.check:check(root)
    elif a.freeze:
        payload=lock_payload(root);folder=root/'configs/swat/admission_promotion_ablation_v1';folder.mkdir(parents=True,exist_ok=True)
        with (folder/'lock.json').open('x') as f:json.dump(payload,f,indent=2,allow_nan=False)
        print(f'Frozen: {folder}/lock.json; no experiment run.')
    else:execute(root)

if __name__=='__main__':main()
