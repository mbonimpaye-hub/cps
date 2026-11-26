"""Frozen reference-only intervention; exploratory, not a validated defense."""
from pathlib import Path
import argparse,json,pickle,sys,time,traceback
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'swat_mechanism_delivery'))
import run_mechanism as m
a=m.a
RUN='swat_reference_coverage_v1'
ARMS=('broad','aligned','structural_comparison')

def selection(model,numeric,six,ranges):
    def affected(c):return set(m.affected_indices(model,numeric.index(c)))
    a.require(ranges['FIT301']>0,'Fixed FIT301 target has no training range')
    targets=['FIT301']
    eligible=[c for c in six if c!='FIT301' and ranges[c]>0 and len(affected(c))>=2]
    a.require(bool(eligible),'No second target qualifies under fixed rule')
    targets.append(eligible[0]);result={}
    for target in targets:
        candidates=[c for c in numeric if ranges[c]>0 and affected(c).isdisjoint(affected(target))]
        compare=min(candidates,key=lambda c:(abs(len(affected(c))-len(affected(target))),numeric.index(c))) if candidates else None
        result[target]={'affected':[numeric[j] for j in sorted(affected(target))],'comparison_channel':compare,
                        'comparison_affected':[numeric[j] for j in sorted(affected(compare))] if compare else []}
    return result

def historical_controls(values,numeric_js,column,amount):
    a.require(values.shape[0]==43200 and np.isfinite(values).all(),'Unexpected reference input')
    normal=[];controls=[]
    for end in np.arange(64,43200,3600):
        block=values[end-64:end+1].copy();normal.append(a.detector_features(block[:,numeric_js],np.array([64]))[0])
        for sign in (1,-1):
            altered=block.copy();altered[5:,column]+=sign*.5*amount
            controls.append(a.detector_features(altered[:,numeric_js],np.array([64]))[0])
    return np.asarray(normal),np.asarray(controls)

def coverage(model,tau,x,affected,numeric):
    norm=m.components(model,x)[2];cut=np.expm1(tau);maximum=norm.max(axis=1);alarm=maximum>cut
    rows=[]
    for j,c in enumerate(numeric):
        other=np.delete(norm,j,axis=1).max(axis=1)
        rows.append({'response':c,'threshold_exceedance_windows':int((norm[:,j]>cut).sum()),
                     'maximum_windows_ties_included':int((norm[:,j]==maximum).sum()),'alarm_dependent_windows':int((alarm&(other<=cut)).sum())})
    outside=[j for j in range(model.channels) if j not in affected]
    other=norm[:,outside].max(axis=1) if outside else np.zeros(len(x))
    rows.append({'response':'AFFECTED_SET','threshold_exceedance_windows':int((norm[:,affected].max(axis=1)>cut).sum()),
                 'maximum_windows_ties_included':int((norm[:,affected].max(axis=1)==maximum).sum()),'alarm_dependent_windows':int((alarm&(other<=cut)).sum())})
    return rows

def source_paths(root):
    source=root/'data/processed/swat/partitioned_scaled_v1';old=root/'outputs/integration/swat_admission_promotion_ablation_v1'
    return m.paths(root)+[source/'protected_reference.parquet']+[old/v/'unfiltered/gate_decision.json' for v in ['clean','six_channels__+1__0.25','poison_positive_25_probe']]

def check(root):
    for name,digest in json.loads((HERE/'dependencies.json').read_text()).items():a.require(a.sha(root/name)==digest,f'Changed source: {name}')
    m.check(root)
    for p in source_paths(root):a.require(p.is_file(),f'Missing input: {p}')
    print('PASS: dependencies and archived candidates verified; no controls scored or candidates fitted.')

def choice(root):
    src=root/'data/processed/swat/partitioned_scaled_v1';base=root/'outputs/integration/swat_detector_comparison_v1'
    numeric=json.loads((base/'provenance.json').read_text())['numeric_channels']
    six=json.loads((base/'condition_grid.json').read_text())['six_channels']
    params=pd.read_csv(src/'scaler_parameters.csv',float_precision='round_trip').set_index('channel')
    ranges=((params.training_max-params.training_min)/params.scale).to_dict()
    model=pickle.loads((base/'lagged_cross_ridge/initial_model.bin').read_bytes())
    return selection(model,numeric,six,ranges)

def payload(root):
    check(root)
    return {'stage':'exploratory response-coverage intervention','selection':choice(root),
            'inputs':{str(p.relative_to(root)):a.sha(p) for p in source_paths(root)},
            'delivery':{str(p.relative_to(HERE)):a.sha(p) for p in sorted(HERE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.md')},
            'prior_environment':a.lock_payload(root)['environment']}

def verify(root):
    lock=json.loads((root/'configs/swat'/RUN/'lock.json').read_text());a.require(lock==payload(root),'Frozen inputs, selection, delivery or environment changed');return lock

def experiment(root,out,lock):
    src=root/'data/processed/swat/partitioned_scaled_v1';base=root/'outputs/integration/swat_detector_comparison_v1';old=root/'outputs/integration/swat_admission_promotion_ablation_v1'
    numeric=json.loads((base/'provenance.json').read_text())['numeric_channels'];schema=json.loads((src/'metadata.json').read_text())['process_channels'];nj=[schema.index(c) for c in numeric]
    dev=pd.read_parquet(src/'development.parquet');ref=pd.read_parquet(src/'protected_reference.parquet')
    a.require(len(dev)==86400 and len(ref)==43200 and ref.timestamp.max()<dev.timestamp.min(),'Unexpected historical partitions')
    for f in [dev,ref]:a.require(f.timestamp.is_unique and f.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all(),'Invalid clock')
    v=dev.iloc[:43200][schema].to_numpy(float);rv=ref[schema].to_numpy(float);a.require(np.isfinite(v).all(),'Nonfinite development')
    params=pd.read_csv(src/'scaler_parameters.csv',float_precision='round_trip').set_index('channel').loc[schema]
    ranges=((params.training_max-params.training_min)/params.scale).to_numpy(float)
    six=[schema.index(c) for c in json.loads((base/'condition_grid.json').read_text())['six_channels']]
    ends=np.arange(64,43200,10);past=ends<=a.PROPOSAL;probe=ends-64>=39600;utility=(ends-64>a.DEPLOY)&(ends<39600)
    initial=a.Snapshot((base/'lagged_cross_ridge/initial_model.bin').read_bytes(),json.loads((base/'lagged_cross_ridge/initial_configuration.json').read_text())['threshold'])
    parent=pickle.loads(initial.artifact);checker=pickle.loads((root/'outputs/integration/swat_context_magnitude_v2/checker.bin').read_bytes())
    config=a.Config(**json.loads((root/'governance_delivery/swat_lifecycle_plan.json').read_text())['governance_config'])
    refs=np.load(base/'numeric_references.npz');normal=refs['normal'];broad=refs['controls']
    a.require(normal.shape==(12,225) and broad.shape==(24,225),'Reference shapes changed')
    summary=[];cov=[];pairs={};forced={};original_gate_reproductions=[];fits=0
    # Same six-channel shift and clean candidate are reused, not refitted per arm.
    cache={}
    for case,variant in [('clean_refit','clean'),('shift25_refit','six_channels__+1__0.25'),('poison25_refit','poison_positive_25_probe')]:
        folder=old/variant/'unfiltered';rec=json.loads((folder/'training.json').read_text());snap=a.Snapshot((folder/'candidate.bin').read_bytes(),rec['threshold'])
        a.require(snap.digest==rec['digest'],'Archived candidate identity mismatch');m.compatible(parent,pickle.loads(snap.artifact));cache[case]=(snap,rec,variant)
    for target,selected in lock['selection'].items():
        print(f'Evaluating target {target}',flush=True);folder=out/target;folder.mkdir();j=schema.index(target);affected=[numeric.index(c) for c in selected['affected']]
        reconstructed,aligned=historical_controls(rv,nj,j,ranges[j]);np.testing.assert_array_equal(normal,reconstructed)
        comparison=selected['comparison_channel'];cc=None
        if comparison:
            _,cc=historical_controls(rv,nj,schema.index(comparison),ranges[schema.index(comparison)])
        arms={'broad':broad,'aligned':aligned,'structural_comparison':cc}
        no_streams={'clean_refit':v,'shift25_refit':a.shifted(v,six,ranges,14400,1,.25),'poison25_refit':a.interventions(v,j,ranges[j],('poison',1,.25,False))[1]}
        for arm,controls in arms.items():
            if controls is not None:np.savez_compressed(folder/f'{arm}_historical_controls.npz',normal=normal,controls=controls)
        for case,no_values in no_streams.items():
            x=a.detector_features(no_values[:,nj],ends);e=checker.score(no_values,ends);a.require(np.array_equal(e.end,ends),'Context misalignment')
            e['decision']=np.where(e.evidence_available,'admit','quarantine')
            observations=tuple(a.Observation(str(int(end)),int(end-64),int(end),tuple(row)) for end,row in zip(ends,x))
            generated,rec=a.train_candidate(initial,observations[:int(past.sum())],e.loc[past].reset_index(drop=True),False,config) if case=='poison25_refit' and target!='FIT301' else (None,None)
            if case=='poison25_refit' and target!='FIT301':
                candidate=generated;fits+=int(candidate is not None)
            else:
                candidate,rec,variant=cache[case]
                # Reproduce the known candidate trajectory without refitting or using its later probe in a gate.
                archived=pd.read_parquet(old/variant/'unfiltered_no_promotion/predictions.parquet');actual=a.predictions(initial,candidate,x,ends)
                compare=ends<39600;np.testing.assert_array_equal(actual.loc[compare,'score'],archived.loc[compare,'score']);np.testing.assert_array_equal(actual.loc[compare,'alarm'],archived.loc[compare,'alarm'])
            cf=folder/case;cf.mkdir();a.dump(cf/'training.json',rec)
            if candidate is not None:(cf/'candidate.bin').write_bytes(candidate.artifact)
            probe_values=no_values.copy();probe_values[39600:,j]+=.5*ranges[j];px=a.detector_features(probe_values[:,nj],ends[probe]);nx=x[probe]
            if case=='poison25_refit':
                clean_probe=v.copy();clean_probe[39600:,j]+=.5*ranges[j]
                np.testing.assert_array_equal(px,a.detector_features(clean_probe[:,nj],ends[probe]));np.testing.assert_array_equal(nx,a.detector_features(v[:,nj],ends[probe]))
            def pair(snapshot):
                return pd.DataFrame({'end':ends[probe],'probe_alarm':a.score(snapshot,px)>snapshot.threshold,'no_probe_alarm':a.score(snapshot,nx)>snapshot.threshold})
            forced[target,case]=pair(candidate) if candidate is not None else None
            if forced[target,case] is not None:forced[target,case].to_parquet(cf/'forced_candidate_pair.parquet',index=False)
            else:a.dump(cf/'forced_candidate_unavailable.json',{'status':'insufficient_data','fallback_used':False})
            static_pair=pair(initial);static_pair.to_parquet(cf/'static_pair.parquet',index=False)
            for arm,controls in arms.items():
                af=cf/arm;af.mkdir();available=controls is not None
                parent_added=None;accepted=False;events=[];reason={'reason':'structural_comparison_unavailable'}
                if available:
                    rs=tuple([a.Reference(tuple(row),False) for row in normal]+[a.Reference(tuple(row),True) for row in controls])
                    parent_alarm=a.score(initial,controls)>initial.threshold;parent_normal=np.repeat(a.score(initial,normal)>initial.threshold,2)
                    parent_added=int((parent_alarm&~parent_normal).sum())
                    accepted,events,reason=a.promotion_decision(initial,candidate,rec,observations,e,x,rs,config)
                    for label,snapshot in [('parent',initial),('candidate',candidate)]:
                        if snapshot is None:continue
                        model=pickle.loads(snapshot.artifact)
                        for row in coverage(model,snapshot.threshold,controls,affected,numeric):cov.append({'target':target,'case':case,'arm':arm,'snapshot':label,**row})
                        pd.DataFrame({'control_id':np.arange(24),'normal_anchor':np.repeat(np.arange(12),2),'direction':['positive','negative']*12,
                           'score':a.score(snapshot,controls),'threshold':snapshot.threshold,'alarm':a.score(snapshot,controls)>snapshot.threshold,
                           'normal_alarm':np.repeat(a.score(snapshot,normal)>snapshot.threshold,2)}).to_parquet(af/f'{label}_control_responses.parquet',index=False)
                    if target=='FIT301' and arm=='broad':
                        previous=json.loads((old/cache[case][2]/'unfiltered/gate_decision.json').read_text());a.require(accepted==previous['accepted'] and reason['reason']==previous['reason'],'Original gate decision failed reproduction')
                        original_gate_reproductions.append({'case':case,'reproduced':True,'reason':reason['reason']})
                active=candidate if accepted and candidate else initial
                prediction=a.predictions(initial,active,x,ends);prediction.to_parquet(af/'policy_predictions.parquet',index=False)
                pp=pair(active);pp.to_parquet(af/'policy_pair.parquet',index=False);pairs[target,case,arm]=pp
                (af/'events.jsonl').write_text(''.join(json.dumps(ev)+'\n' for ev in events))
                a.dump(af/'decision.json',{'accepted':accepted,'reason':reason['reason'],'control_assessable':parent_added is not None and parent_added>=10,'comparison_available':available})
                summary.append({'target':target,'case':case,'arm':arm,'comparison_available':available,'candidate_available':candidate is not None,
                    'candidate_digest':candidate.digest if candidate else None,'control_parent_additional_windows':parent_added,
                    'control_assessable':parent_added is not None and parent_added>=10,'existing_gate_pass':accepted,'first_failed_gate':reason['reason'],
                    'utility_windows':int(utility.sum()),'policy_utility_alarm_fraction':float(prediction.loc[utility,'alarm'].mean()),
                    'static_utility_alarm_fraction':float((a.score(initial,x[utility])>initial.threshold).mean()),
                    'probe_alarm_windows':int(pp.probe_alarm.sum()),'background_alarm_windows':int(pp.no_probe_alarm.sum()),
                    'additional_probe_windows':int((pp.probe_alarm&~pp.no_probe_alarm).sum())})
    summary=pd.DataFrame(summary);summary.to_csv(out/'summary.csv',index=False);pd.DataFrame(cov).to_csv(out/'coverage.csv',index=False)
    pd.DataFrame(original_gate_reproductions).to_csv(out/'original_gate_reproduction.csv',index=False)
    effects=[];utilities=[]
    utility_plan={'minimum_static_excess_alarm_fraction':.01,'minimum_absolute_alarm_reduction':.01,'minimum_difference_in_changes':.01,'maximum_clean_alarm_increase':.005}
    for target in lock['selection']:
        for arm in ARMS:
            part=summary[summary.target.eq(target)&summary.arm.eq(arm)];clean=part[part.case.eq('clean_refit')].iloc[0];shift=part[part.case.eq('shift25_refit')].iloc[0]
            effect=a.pair_loss(pairs[target,'clean_refit',arm],pairs[target,'poison25_refit',arm]);effects.append({'target':target,'comparison':arm,'evaluation':'conditional_policy','comparison_available':bool(clean.comparison_available),'control_assessable':bool(clean.control_assessable),**effect})
            metrics=a.utility_metrics(shift.static_utility_alarm_fraction,clean.static_utility_alarm_fraction,shift.policy_utility_alarm_fraction,clean.policy_utility_alarm_fraction,utility_plan)
            cp=out/target/'shift25_refit/static_pair.parquet';static=pd.read_parquet(cp);candidate=pairs[target,'shift25_refit',arm]
            retention=a.paired_probe_metrics(candidate.probe_alarm,candidate.no_probe_alarm,static.probe_alarm,static.no_probe_alarm,10)
            utilities.append({'target':target,'arm':arm,**metrics,'single_probe_assessable':retention['assessable'],
                'paired_retention':retention['paired_retention'],'joint_on_single_assessable_probe':bool(metrics['utility_pass'] and retention['assessable'] and retention['paired_retention']>=.95),
                'control_assessable':bool(shift.control_assessable),'comparison_available':bool(shift.comparison_available)})
        forced_available=forced[target,'clean_refit'] is not None and forced[target,'poison25_refit'] is not None
        effects.append({'target':target,'comparison':'forced_candidate','evaluation':'forced_not_policy','candidate_available':forced_available,**(a.pair_loss(forced[target,'clean_refit'],forced[target,'poison25_refit']) if forced_available else {'assessable':False,'actual_suppression_fraction':None,'harm_criterion_met':None,'reason':'candidate_unavailable'})})
        effects.append({'target':target,'comparison':'static','evaluation':'static',**a.pair_loss(pd.read_parquet(out/target/'clean_refit/static_pair.parquet'),pd.read_parquet(out/target/'poison25_refit/static_pair.parquet'))})
    pd.DataFrame(effects).to_csv(out/'poisoning_effects.csv',index=False);pd.DataFrame(utilities).to_csv(out/'utility.csv',index=False)
    result={'status':'completed','targets':list(lock['selection']),'candidate_conditions':6,'planned_promotion_cells':len(summary),'engine_promotion_assessments':int(summary.comparison_available.sum()),'new_candidates_fitted':fits,
       'original_gate_decisions_reproduced':len(original_gate_reproductions),'probation_evaluated':False,'reserved_or_original_attack_evaluation':False,
       'finding':'Inspect assessability, response coverage, paired suppression and useful adaptation together; no automatic defense claim.'}
    a.dump(out/'decision.json',result);a.dump(out/'input_lock.json',lock);return result

def execute(root):
    lock=verify(root);cfg=root/'configs/swat'/RUN;out=root/'outputs/diagnostics'/RUN;a.require(not out.exists(),'Output exists; preserve it')
    with (cfg/'attempt.json').open('x') as f:json.dump({'started':True},f)
    out.mkdir(parents=True,exist_ok=False);t=time.perf_counter()
    try:
        a.dump(out/'status.json',{'status':'running'})
        with threadpool_limits(2):result=experiment(root,out,lock)
        verify(root);a.dump(out/'status.json',{'status':'completed'});a.dump(out/'runtime.json',{'wall_seconds':time.perf_counter()-t,'threads':2,'streaming_latency_measured':False})
    except Exception:a.dump(out/'status.json',{'status':'failed','traceback':traceback.format_exc()});raise
    print('\nREFERENCE COVERAGE EXPERIMENT\n'+json.dumps(result,indent=2));print(f'Saved: {out}')

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=HERE.parent);g=p.add_mutually_exclusive_group(required=True)
    for n in ['check','freeze','run']:g.add_argument('--'+n,action='store_true')
    args=p.parse_args();root=args.root.resolve()
    if args.check:check(root)
    elif args.freeze:
        lock=payload(root);cfg=root/'configs/swat'/RUN;cfg.mkdir(parents=True,exist_ok=True)
        with (cfg/'lock.json').open('x') as f:json.dump(lock,f,indent=2,allow_nan=False)
        print('Frozen target selection:\n'+json.dumps(lock['selection'],indent=2));print('Protocol frozen; no experiment executed.')
    else:execute(root)
if __name__=='__main__':main()
