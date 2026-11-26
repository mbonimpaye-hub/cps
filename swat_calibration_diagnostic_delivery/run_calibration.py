"""Exploratory calibration-selection diagnostic; no policy deployment."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,pickle,sys,time,traceback
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'swat_ablation_delivery'))
import run_ablation as a

def common_split(observations,evidence):
    a.require(len(observations)==len(evidence),'Evidence length mismatch')
    cutoff=a.PROPOSAL-60
    pool=[(o,e) for o,(_,e) in zip(observations,evidence.iterrows())
          if o.start>=14400 and o.end<=28740 and cutoff-14400<o.end<=cutoff and e.evidence_available]
    pool=pool[-1440:]
    if len(pool)<200:return [],[],[],{'status':'insufficient_common_pool','common_pool':len(pool)}
    n=int(.8*len(pool));hold=pool[n:];boundary=hold[0][0].start
    fit=[item for item in pool[:n] if item[0].end<boundary]
    purged=[item[0].end for item in pool[:n] if item[0].end>=boundary]
    return fit,hold,purged,{'status':'split','common_pool':len(pool),'first_holdout_start':boundary}

def fit_and_calibrate(initial,observations,evidence):
    fit,hold,purged,split=common_split(observations,evidence)
    # Engine snapshots precede the trainer's full-support restriction, just as
    # in the prior ablation. These IDs are audited separately from actual fit.
    cutoff=a.PROPOSAL-60;result=[]
    for fit_filter in (False,True):
        key='admitted_fit' if fit_filter else 'unfiltered_fit'
        chosen=[o for o,e in fit if not fit_filter or e.decision=='admit']
        snapshot=[o.end for o,(_,e) in zip(observations,evidence.iterrows())
                  if cutoff-14400<o.end<=cutoff and e.evidence_available
                  and (not fit_filter or e.decision=='admit')][-1440:]
        if len(chosen)>=100 and len(snapshot)>=200:
            model=pickle.loads(initial.artifact).candidate(np.asarray([o.features for o in chosen]))
            artifact=pickle.dumps(model,protocol=5)
        else:artifact=None
        for cal_filter in (False,True):
            calibration=[o for o,e in hold if not cal_filter or e.decision=='admit']
            record={'fit_filter':fit_filter,'calibration_filter':cal_filter,'fit_condition':key,
                    'calibration_condition':'admitted_holdout' if cal_filter else 'unfiltered_holdout',
                    'status':'insufficient_data','fit_end_rows':[o.end for o in chosen],
                    'calibration_end_rows':[o.end for o in calibration],
                    'common_holdout_end_rows':[o.end for o,e in hold],
                    'purged_end_rows':purged,'snapshot_end_rows':snapshot,
                    'fit_windows':len(chosen),'calibration_windows':len(calibration),**{'common_split':split}}
            candidate=None
            if artifact is not None and len(calibration)>=30:
                a.require(max(o.end for o in chosen)<min(o.start for o in calibration),'Raw fitting/calibration overlap')
                values=a.score(a.Snapshot(artifact,initial.threshold),np.asarray([o.features for o in calibration]))
                tau=float(np.quantile(values,.99,method='higher'))
                if np.isfinite(tau) and tau>0:
                    candidate=a.Snapshot(artifact,tau)
                    record.update(status='fitted',threshold=tau,digest=candidate.digest,model_sha256=hashlib.sha256(artifact).hexdigest())
                else:record['status']='invalid_threshold'
            result.append((candidate,record))
    return result

def extra_inputs(root):
    old=root/'outputs/integration/swat_admission_promotion_ablation_v1'
    return [old/n for n in ('summary.csv','input_lock.json','status.json')]

def check(root):
    expected=json.loads((HERE/'dependencies.json').read_text())
    for name,h in expected.items():a.require(a.sha(root/name)==h,f'Dependency changed: {name}')
    a.check(root)
    for p in extra_inputs(root):a.require(p.is_file(),f'Missing completed ablation: {p}')
    old=root/'outputs/integration/swat_admission_promotion_ablation_v1'
    a.require(json.loads((old/'status.json').read_text())['status']=='completed','Prior ablation incomplete')
    old_lock=json.loads((old/'input_lock.json').read_text())
    a.require(old_lock==a.lock_payload(root),'Current data/code/environment differ from completed ablation')
    print('PASS: completed ablation identity and diagnostic dependencies verified; no fitting/scoring.')

def payload(root):
    check(root)
    return {'prior_lock':a.lock_payload(root),'extra_inputs':{str(p.relative_to(root)):a.sha(p) for p in extra_inputs(root)},
            'diagnostic_files':{str(p.relative_to(HERE)):a.sha(p) for p in sorted(HERE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.md')}}

def verify(root):
    saved=json.loads((root/'configs/swat/calibration_selection_diagnostic_v1/lock.json').read_text())
    a.require(saved==payload(root),'Diagnostic lock changed');return saved

def experiment(root,out,lock):
    source=root/'data/processed/swat/partitioned_scaled_v1';base=root/'outputs/integration/swat_detector_comparison_v1'
    prior=root/'outputs/integration/swat_context_magnitude_v2'
    previous=pd.read_csv(root/'outputs/integration/swat_admission_promotion_ablation_v1/summary.csv',float_precision='round_trip')
    names=json.loads((source/'metadata.json').read_text())['process_channels']
    numeric=json.loads((base/'provenance.json').read_text())['numeric_channels'];nj=[names.index(n) for n in numeric]
    frame=pd.read_parquet(source/'development.parquet')
    a.require(len(frame)==86400 and frame.timestamp.is_unique and frame.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all(),'Invalid source clock')
    values=frame.iloc[:43200][names].to_numpy(float);a.require(np.isfinite(values).all(),'Nonfinite telemetry')
    params=pd.read_csv(source/'scaler_parameters.csv',float_precision='round_trip').set_index('channel').loc[names]
    ranges=((params.training_max-params.training_min)/params.scale).to_numpy(float)
    grid=json.loads((base/'condition_grid.json').read_text())
    scopes={'six_channels':[names.index(c) for c in grid['six_channels']], 'variable_numeric_channels':[j for j in nj if ranges[j]>0]}
    initial=a.Snapshot((base/'lagged_cross_ridge/initial_model.bin').read_bytes(),json.loads((base/'lagged_cross_ridge/initial_configuration.json').read_text())['threshold'])
    checker=pickle.loads((prior/'checker.bin').read_bytes());before=pickle.dumps(checker,protocol=5)
    a.require(isinstance(checker,a.MagnitudeContext) and checker.names==names,'Wrong checker')
    arrays=np.load(base/'numeric_references.npz');normal,controls=arrays['normal'],arrays['controls']
    refs=tuple([a.Reference(tuple(v),False) for v in normal]+[a.Reference(tuple(v),True) for v in controls])
    config=a.Config(**json.loads((root/'governance_delivery/swat_lifecycle_plan.json').read_text())['governance_config'])
    ends=np.arange(64,43200,10);past=ends<=a.PROPOSAL;utility=(ends-64>a.DEPLOY)&(ends<39600);probe=(ends-64>=39600)
    variants=[(v[0],'poison',a.interventions(values,names.index('FIT301'),ranges[names.index('FIT301')],v)) for v in a.VARIANTS]
    variants += [(v,'shift',(a.shifted(values,scopes[scope],ranges,14400,sign,amp),None)) for v,scope,sign,amp in a.scenario_grid(grid) if scope is not None]
    a.require(len(variants)==20,'Expected20 original conditions')
    rows=[];pairs={};static={};clean_records={};early={};static_probe=None
    for name,family,(received,no_probe) in variants:
        print(f'Diagnosing {name}',flush=True);folder=out/name;folder.mkdir()
        x=a.detector_features(received[:,nj],ends);context=checker.score(received,ends)
        initial_scores=a.score(initial,x)
        if name=='clean':
            old=pd.read_parquet(prior/'clean/context.parquet');pd.testing.assert_frame_equal(context,old,check_exact=True)
            old=pd.read_parquet(prior/'clean/static/predictions.parquet');np.testing.assert_array_equal(initial_scores,old.score)
        if family=='poison' and name!='clean':
            if static_probe is None:static_probe=initial_scores[probe].copy()
            else:np.testing.assert_array_equal(static_probe,initial_scores[probe])
        obs=tuple(a.Observation(str(int(e)),int(e-64),int(e),tuple(v)) for e,v in zip(ends,x))
        candidates=fit_and_calibrate(initial,obs[:int(past.sum())],context.loc[past].reset_index(drop=True))
        no_x=x[probe] if no_probe is None else a.detector_features(no_probe[:,nj],ends[probe])
        static[name]=float((initial_scores[utility]>initial.threshold).mean())
        by_fit={}
        for candidate,record in candidates:
            cell=record['fit_condition']+'__'+record['calibration_condition'];cf=folder/cell;cf.mkdir()
            a.dump(cf/'training.json',record)
            if name=='clean':clean_records[cell]=record
            if name=='probe_only':a.require(record==clean_records[cell],'Future probe changed candidate/calibration')
            if candidate is not None:
                if record['fit_condition'] in by_fit:a.require(candidate.artifact==by_fit[record['fit_condition']],'Calibration altered model weights')
                by_fit[record['fit_condition']]=candidate.artifact
                e=context.copy()
                if not record['fit_filter']:e['decision']=np.where(e.evidence_available,'admit','quarantine')
                passed,events,reason=a.promotion_decision(initial,candidate,record,obs,e,x,refs,config)
                (cf/'gate_events.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in events))
                (cf/'candidate.bin').write_bytes(candidate.artifact)
                hold_path=folder/(record['fit_condition']+'_holdout_scores.parquet')
                if not hold_path.exists():
                    indices=np.flatnonzero(np.isin(ends,record['common_holdout_end_rows']))
                    pd.DataFrame({'end':ends[indices],
                        'admitted':context.iloc[indices].decision.eq('admit').to_numpy(),
                        'score':a.score(candidate,x[indices])}).to_parquet(hold_path,index=False)
                # Forced application is an offline diagnostic, NOT deployment or
                # a bypass of the original gate. Primary comparisons hold weights fixed.
                pred=a.predictions(initial,candidate,x,ends)
                pred.to_parquet(cf/'forced_candidate_predictions.parquet',index=False)
                if name=='clean':early[cell]=pred.loc[ends<39600].copy()
                if name=='probe_only':pd.testing.assert_frame_equal(pred.loc[ends<39600],early[cell],check_exact=True)
                ps=a.score(candidate,x[probe]);ns=a.score(candidate,no_x)
                paired=pd.DataFrame({'end':ends[probe],'probe_alarm':ps>candidate.threshold,'no_probe_alarm':ns>candidate.threshold})
                pairs[name,cell]=paired;paired.to_parquet(cf/'forced_paired_probe.parquet',index=False)
                response=float((ps>candidate.threshold).mean())
                alarm=float(pred.loc[utility,'alarm'].mean())
                ref_parent_normal=float((a.score(initial,normal)>initial.threshold).mean())
                ref_cand_normal=float((a.score(candidate,normal)>candidate.threshold).mean())
                ref_cand_control=float((a.score(candidate,controls)>candidate.threshold).mean())
            else:
                passed=False;reason={'reason':record['status']};response=alarm=ref_parent_normal=ref_cand_normal=ref_cand_control=None
            oldpolicy='admission_only' if record['fit_filter'] else 'unfiltered_no_promotion'
            old=previous[(previous.variant==name)&(previous.policy==oldpolicy)]
            a.require(len(old)==1,'Prior summary row missing')
            if not record['fit_filter'] and not record['calibration_filter']:
                if candidate is not None:
                    a.require(candidate.digest==old.iloc[0].candidate_digest,'Unfiltered candidate no longer reproduces completed ablation')
                    a.require(candidate.threshold==float(old.iloc[0].final_threshold),'Unfiltered threshold changed')
                else:a.require(not bool(old.iloc[0].candidate_fitted),'Previously available unfiltered candidate missing')
            old_threshold=None if pd.isna(old.iloc[0].candidate_digest) else float(old.iloc[0].final_threshold)
            rows.append({'variant':name,'family':family,'cell':cell,'fit_filter':record['fit_filter'],
                'calibration_filter':record['calibration_filter'],'status':record['status'],
                'fit_windows':record['fit_windows'],'calibration_windows':record['calibration_windows'],
                'model_sha256':record.get('model_sha256'),'threshold':record.get('threshold'),
                'prior_admission_specific_split_threshold':old_threshold,
                'would_pass_existing_gate':passed,'first_failed_gate':reason['reason'],
                'forced_utility_alarm_fraction':alarm,'forced_probe_alarm_fraction':response,
                'parent_normal_reference_alarm_fraction':ref_parent_normal,
                'candidate_normal_reference_alarm_fraction':ref_cand_normal,
                'candidate_numerical_control_alarm_fraction':ref_cand_control})
        a.require(pickle.dumps(checker,protocol=5)==before,'Checker mutated')
    table=pd.DataFrame(rows);a.require(len(table)==80,'Expected80 diagnostic cells');table.to_csv(out/'calibration_summary.csv',index=False)
    changes=[]
    for (name,fit),g in table.groupby(['variant','fit_filter']):
        full=g[~g.calibration_filter].iloc[0];admitted=g[g.calibration_filter].iloc[0]
        valid=full.status=='fitted' and admitted.status=='fitted'
        if valid:a.require(full.model_sha256==admitted.model_sha256,'Calibration pair has different weights')
        changes.append({'variant':name,'fit_filter':bool(fit),'assessable':valid,
            'admitted_minus_unfiltered_threshold':float(admitted.threshold-full.threshold) if valid else None,
            'admitted_minus_unfiltered_alarm_fraction':float(admitted.forced_utility_alarm_fraction-full.forced_utility_alarm_fraction) if valid else None,
            'unfiltered_holdout_gate_pass':bool(full.would_pass_existing_gate),
            'admitted_holdout_gate_pass':bool(admitted.would_pass_existing_gate)})
    pd.DataFrame(changes).to_csv(out/'within_model_calibration_changes.csv',index=False)
    utility_rows=[]
    for row in rows:
        if row['family']!='shift':continue
        clean=table[(table.variant=='clean')&(table.cell==row['cell'])].iloc[0]
        assess=row['status']=='fitted' and clean.status=='fitted'
        utility_rows.append({'variant':row['variant'],'cell':row['cell'],'assessable':assess,
            'difference_in_changes':(static[row['variant']]-static['clean'])-(row['forced_utility_alarm_fraction']-clean.forced_utility_alarm_fraction) if assess else None,
            'clean_alarm_increase':float(clean.forced_utility_alarm_fraction-static['clean']) if assess else None,
            'alarm_reduction_vs_static':static[row['variant']]-row['forced_utility_alarm_fraction'] if assess else None})
    pd.DataFrame(utility_rows).to_csv(out/'forced_utility.csv',index=False)
    effects=[]
    for name,_,_,_ in a.VARIANTS[2:]:
        for cell in table.cell.unique():
            b=pairs.get(('probe_only',cell));p=pairs.get((name,cell))
            if b is not None and p is not None:metric=a.pair_loss(b,p)
            else:metric={'assessable':False,'reason':'candidate_or_baseline_unavailable'}
            effects.append({'variant':name,'cell':cell,'evaluation':'forced_candidate_not_deployed',**metric})
    pd.DataFrame(effects).to_csv(out/'forced_poisoning_effects.csv',index=False)
    verdict={'status':'completed','diagnostic_cells':80,'fitted_cells':int(table.status.eq('fitted').sum()),
             'same_model_calibration_pairs':int(pd.DataFrame(changes).assessable.sum()),
             'existing_gate_passes_by_cell':{str(k):int(v) for k,v in table.groupby('cell').would_pass_existing_gate.sum().items()},
             'policy_deployments_executed':0,'defense_effectiveness_established':False,
             'stage':'exploratory calibration-selection mechanism diagnostic','reserved_or_original_attack_evaluation':False}
    a.dump(out/'decision.json',verdict);a.dump(out/'input_lock.json',lock);return verdict

def execute(root):
    lock=verify(root);cfg=root/'configs/swat/calibration_selection_diagnostic_v1'
    out=root/'outputs/diagnostics/swat_calibration_selection_v1'
    a.require(not out.exists(),'Output already exists')
    with (cfg/'attempt.json').open('x') as f:json.dump({'started_utc':datetime.now(timezone.utc).isoformat()},f)
    out.mkdir(parents=True,exist_ok=False)
    try:
        a.dump(out/'status.json',{'status':'running'});start=time.perf_counter()
        with threadpool_limits(2):verdict=experiment(root,out,lock)
        verify(root);a.dump(out/'runtime.json',{'wall_seconds':time.perf_counter()-start,'streaming_latency_measured':False})
        a.dump(out/'status.json',{'status':'completed'})
    except Exception:
        a.dump(out/'status.json',{'status':'failed','traceback':traceback.format_exc()});raise
    print('\nCALIBRATION DIAGNOSTIC\n'+json.dumps(verdict,indent=2));print(f'Saved: {out}')

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=HERE.parent)
    g=p.add_mutually_exclusive_group(required=True)
    for n in ('check','freeze','run'):g.add_argument('--'+n,action='store_true')
    args=p.parse_args();root=args.root.resolve()
    if args.check:check(root)
    elif args.freeze:
        lock=payload(root);cfg=root/'configs/swat/calibration_selection_diagnostic_v1';cfg.mkdir(parents=True,exist_ok=True)
        with (cfg/'lock.json').open('x') as f:json.dump(lock,f,indent=2,allow_nan=False)
        print(f'Frozen: {cfg}/lock.json; no diagnostic run.')
    else:execute(root)

if __name__=='__main__':main()
