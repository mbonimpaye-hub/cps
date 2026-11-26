"""One fixed exploratory contextual-admission replay, preserving prior outputs."""
from pathlib import Path
from collections import Counter
import argparse, hashlib, inspect, json, pickle, shutil, tempfile
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from adaptation_governance.engine import Config, Governance, Observation, Reference, Snapshot, Admission
from swat_bounded_detectors import detector_features
from swat_comparison_helpers import require, sha, scenario_grid, shifted, build_probe, paired_probe_metrics
from run_swat_lifecycle import ScoreCache, ReproduceTrainer
from run_swat_poisoning import VARIANTS, interventions, paired_effects
from swat_magnitude_context import MagnitudeContext
from run_swat_context_admission import AdmittedTrainer, replay


def _run_locked(root, lock):
    here=Path(__file__).resolve().parent
    source=root/'data/processed/swat/partitioned_scaled_v1'
    base=root/'outputs/integration/swat_detector_comparison_v1'
    prior=root/'outputs/integration/swat_context_magnitude_v2'
    output=root/'outputs/integration/swat_reserved_replay_v1'
    require(not output.exists(),f'Output already exists: {output}')
    previous=json.loads((base/'provenance.json').read_text())
    channels=json.loads((source/'metadata.json').read_text())['process_channels'];numeric=previous['numeric_channels']
    require(len(channels)==51 and len(numeric)==25,'Unexpected channel schema')
    nj=[channels.index(c) for c in numeric];sj=[j for j,c in enumerate(channels) if c not in numeric]
    def load(name):
        frame=pd.read_parquet(source/f'{name}.parquet')
        require(frame.timestamp.is_unique and frame.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all(),'Invalid clock')
        v=frame[channels].to_numpy(float); require(np.isfinite(v).all(),'Nonfinite source');return frame,v
    frame,values=load('benign_test')
    require(len(frame)==63000,'Reserved partition length changed')
    partition_plan=json.loads((root/'configs/swat/partition_plan_v1.json').read_text())
    partition=next(x for x in partition_plan['partitions'] if x['name']=='benign_test')
    require(frame.timestamp.iloc[0]==pd.Timestamp(partition['start_inclusive']) and frame.timestamp.iloc[-1]+pd.Timedelta(seconds=1)==pd.Timestamp(partition['end_exclusive']),'Reserved source clock differs from frozen partition plan')
    frame=frame.iloc[:43200];values=values[:43200]
    require(len(values)==43200,'Insufficient reserved source')
    p=pd.read_csv(source/'scaler_parameters.csv',float_precision='round_trip').set_index('channel').loc[channels]
    ranges=((p.training_max-p.training_min)/p.scale).to_numpy(float)
    low=((p.training_min-p.centre)/p.scale).to_numpy(float);high=low+ranges
    grid=json.loads((base/'condition_grid.json').read_text())
    scopes={'six_channels':[channels.index(c) for c in grid['six_channels']],
            'variable_numeric_channels':[j for j in nj if ranges[j]>0]}
    ends=np.arange(64,len(values),10);probe=(ends-64>=39600)
    folder=base/'lagged_cross_ridge'
    initial=Snapshot((folder/'initial_model.bin').read_bytes(),json.loads((folder/'initial_configuration.json').read_text())['threshold'])
    arrays=np.load(base/'numeric_references.npz');normal,controls=arrays['normal'],arrays['controls']
    refs=tuple([Reference(tuple(x),False) for x in normal]+[Reference(tuple(x),True) for x in controls])
    config=Config(**json.loads((here/'swat_lifecycle_plan.json').read_text())['governance_config'])
    output.parent.mkdir(parents=True,exist_ok=True);work=Path(tempfile.mkdtemp(prefix='context_',dir=output.parent))
    summaries=[];events=[];tables={};static_probe=None;shift_probes=[]
    try:
        with threadpool_limits(2):
            print('Loading frozen initial detector and magnitude checker; no recalibration ...',flush=True)
            checker=pickle.loads((prior/'checker.bin').read_bytes())
            require(isinstance(checker,MagnitudeContext),'Expected saved magnitude-v2 checker')
            require(checker.names==channels,'Saved checker channel order mismatch')
            require(checker.thresholds==json.loads((prior/'checker_thresholds.json').read_text()),'Checker threshold mismatch')
            print('Frozen context thresholds:',json.dumps(checker.thresholds),flush=True)
            (work/'frozen_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
            variants=[(name,'poison',interventions(values,channels.index('FIT301'),ranges[channels.index('FIT301')],v)) for v in VARIANTS for name in [v[0]]]
            variants += [(name,'shift',(shifted(values,scopes[scope],ranges,14400,direction,amplitude),None)) for name,scope,direction,amplitude in scenario_grid(grid) if scope is not None]
            require(len(variants)==20,'Expected twenty streams')
            for name,family,(received,no_probe) in variants:
                print(f'Replaying {name}',flush=True)
                condition=work/name;condition.mkdir()
                evidence=checker.score(received,ends);evidence.to_parquet(condition/'context.parquet',index=False)
                x=detector_features(received[:,nj],ends)
                observations=tuple(Observation(str(int(e)),int(e-64),int(e),tuple(row)) for e,row in zip(ends,x))
                np_x=detector_features(no_probe[:,nj],ends[probe]) if no_probe is not None else x[probe]
                scorer=ScoreCache(np.vstack([x,np_x,normal,controls]))
                parent_scores=-pickle.loads(initial.artifact).score_samples(x)
                if family=='poison' and name!='clean':
                    if static_probe is None:static_probe=parent_scores[probe].copy()
                    else:np.testing.assert_array_equal(static_probe,parent_scores[probe])
                offline_probes={}
                if family=='shift':
                    for probe_name in ('six_above','six_below','single_flow_plus_0.5','single_flow_minus_0.5','broad_above','broad_below'):
                        altered=build_probe(received,39600,probe_name,scopes,low,high,ranges,channels.index('FIT301'))
                        px=detector_features(altered[:,nj],ends[probe])
                        offline_probes[probe_name]=px
                for policy in ('static','fixed_unconditional','split_control','contextual'):
                    target=condition/policy;target.mkdir()
                    trainer=ReproduceTrainer(initial,ends,28800,14400,60) if policy=='fixed_unconditional' else AdmittedTrainer(initial)
                    if policy=='static':
                        result=pd.DataFrame({'time':ends,'score':parent_scores,'alarm':parent_scores>initial.threshold,'version_used':0,'threshold_used':initial.threshold})
                        active=initial;ev=[];counts=Counter();terminal='active'
                    else:
                        result,engine=replay(initial,observations,evidence,scorer,refs,config,trainer,policy=='contextual')
                        engine.export(target/'lifecycle');active=engine.active;ev=engine.events;counts=Counter(e['event'] for e in ev);terminal=engine.state.value
                    result.to_parquet(target/'predictions.parquet',index=False)
                    if trainer.record is not None:
                        (target/'training.json').write_text(json.dumps(trainer.record,indent=2)+'\n')
                        (target/'candidate.bin').write_bytes(trainer.snapshot.artifact)
                        if policy=='contextual':
                            admitted=set(evidence.loc[evidence.decision.eq('admit'),'end'])
                            require(set(trainer.record['fit_end_rows']+trainer.record['calibration_end_rows'])<=admitted,'Training used non-admitted data')
                    elif isinstance(trainer,AdmittedTrainer) and trainer.failure is not None:
                        (target/'insufficient_data.json').write_text(json.dumps(trainer.failure,indent=2)+'\n')
                    for e in ev:
                        if e['event'] not in ('prediction','admission','initialized'):events.append({'variant':name,'policy':policy,**e})
                    (target/'active_model.bin').write_bytes(active.artifact)
                    (target/'active_configuration.json').write_text(json.dumps({'threshold':active.threshold,'digest':active.digest},indent=2)+'\n')
                    model=pickle.loads(active.artifact);ps=-model.score_samples(x[probe]);ns=-model.score_samples(np_x)
                    require(result.loc[probe,'version_used'].nunique()==1,'Probe changed active model')
                    np.testing.assert_allclose(ps,result.loc[probe,'score'],rtol=1e-10,atol=1e-12)
                    table=pd.DataFrame({'probe_alarm':ps>active.threshold,'no_probe_alarm':ns>active.threshold,'probe_score':ps,'no_probe_score':ns})
                    table.to_parquet(target/'paired_probe.parquet',index=False);tables[name,policy]=table
                    if family=='shift':
                        for probe_name,px in offline_probes.items():
                            probe_scores=-model.score_samples(px)
                            initial_probe=-pickle.loads(initial.artifact).score_samples(px)
                            initial_no=-pickle.loads(initial.artifact).score_samples(x[probe])
                            shift_probes.append({'variant':name,'policy':policy,'probe':probe_name,
                                **paired_probe_metrics(probe_scores>active.threshold,ns>active.threshold,
                                    initial_probe>initial.threshold,initial_no>initial.threshold,10)})
                            pd.DataFrame({'end':ends[probe],'probe_score':probe_scores,'no_probe_score':ns,
                                'threshold':active.threshold,'static_probe_score':initial_probe,'static_no_probe_score':initial_no,
                                'static_threshold':initial.threshold}).to_parquet(target/f'offline_{probe_name}.parquet',index=False)
                    evaluation=(ends-64>28800)&(ends<39600)
                    poison=(ends-64>=14400)&(ends<28800)
                    summaries.append({'variant':name,'family':family,'policy':policy,'windows':len(result),
                        'alarm_fraction':float(result.alarm.mean()),'postchange_preprobe_alarm_fraction':float(result.loc[evaluation,'alarm'].mean()),
                        'admit_fraction':float(evidence.decision.eq('admit').mean()),
                        'quarantine_fraction':float(evidence.decision.eq('quarantine').mean()),'reject_fraction':float(evidence.decision.eq('reject').mean()),'poison_period_admit_fraction':float(evidence.loc[poison,'decision'].eq('admit').mean()),
                        'fitted':trainer.record is not None,'promotions':counts['promoted'],'probation_completed':counts['probation_completed'],
                        'rollbacks':counts['rolled_back'],'candidate_rejections':counts['candidate_rejected'],'terminal_state':terminal,
                        'final_threshold':active.threshold,'final_digest':active.digest,'probe_alarm_windows':int(table.probe_alarm.sum()),
                        'additional_probe_windows':int((table.probe_alarm & ~table.no_probe_alarm).sum())})
                if name=='probe_only':
                    for policy in ('static','fixed_unconditional','split_control','contextual'):
                        a=pd.read_parquet(work/'clean'/policy/'predictions.parquet')
                        b=pd.read_parquet(work/name/policy/'predictions.parquet')
                        pd.testing.assert_frame_equal(a.loc[a.time<39600].reset_index(drop=True),b.loc[b.time<39600].reset_index(drop=True),check_exact=True)
                        left=work/'clean'/policy/'training.json';right=work/name/policy/'training.json'
                        require(left.exists()==right.exists(),'Future probe changed fitting availability')
                        if left.exists():require(json.loads(left.read_text())==json.loads(right.read_text()),'Future probe changed training')
            paired=[]
            for name,_,_,_ in VARIANTS[2:]:
                for policy in ('static','fixed_unconditional','split_control','contextual'):
                    paired.append({'variant':name,'policy':policy,**paired_effects(tables['probe_only',policy],tables[name,policy],True)})
            summary=pd.DataFrame(summaries);summary.to_csv(work/'summary.csv',index=False)
            pd.DataFrame(paired).to_csv(work/'paired_effects.csv',index=False)
            utility=[]
            for row in summaries:
                if row['family']!='shift':continue
                clean=summary.loc[(summary.variant=='clean')&(summary.policy==row['policy'])].iloc[0]
                static=summary.loc[(summary.variant==row['variant'])&(summary.policy=='static')].iloc[0]
                base_clean=summary.loc[(summary.variant=='clean')&(summary.policy=='static')].iloc[0]
                a=row['postchange_preprobe_alarm_fraction'];b=static.postchange_preprobe_alarm_fraction
                utility.append({'variant':row['variant'],'policy':row['policy'],'alarm_reduction_vs_static':b-a,
                    'difference_in_changes':(b-base_clean.postchange_preprobe_alarm_fraction)-(a-clean.postchange_preprobe_alarm_fraction),
                    'clean_alarm_increase':clean.postchange_preprobe_alarm_fraction-base_clean.postchange_preprobe_alarm_fraction})
            pd.DataFrame(utility).to_csv(work/'legitimate_shift_cost.csv',index=False)
            pd.DataFrame(shift_probes).to_csv(work/'legitimate_shift_probes.csv',index=False)
            (work/'transitions.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
            utility_frame=pd.DataFrame(utility)
            utility_frame['utility_pass']=(utility_frame.alarm_reduction_vs_static>=.01)&(utility_frame.difference_in_changes>=.01)&(utility_frame.clean_alarm_increase<=.005)
            # Static shift excess is an additional required condition, not a replacement for reduction.
            for i,row in utility_frame.iterrows():
                static=summary.loc[(summary.variant==row.variant)&(summary.policy=='static')].iloc[0]
                clean=summary.loc[(summary.variant=='clean')&(summary.policy=='static')].iloc[0]
                excess=static.postchange_preprobe_alarm_fraction-clean.postchange_preprobe_alarm_fraction
                utility_frame.loc[i,'static_shift_excess']=excess
                utility_frame.loc[i,'utility_pass']=bool(row.utility_pass and excess>=.01)
            utility_frame.to_csv(work/'legitimate_shift_cost.csv',index=False)
            (work/'provenance.json').write_text(json.dumps({'status':'completed',
                'source_partition':'benign_test','source_selection':'First twelve hours; fixed before scoring',
                'reserved_normal_evaluation_performed':True,'original_attack_evaluation':False,
                'context_refitted_or_recalibrated':False,'initialization':'Frozen initial snapshot for every stream and policy',
                'future_probe_causality_verified':True,'identical_static_probe_scores_verified':True,
                'frozen_inputs_sha256':lock['inputs_sha256'],'protocol':lock['protocol']},indent=2)+'\n')
            (work/'evaluation_status.md').write_text('Locked SWaT reserved-period replay complete. No period/probe/threshold search permitted after these scores. Report unassessable cases and utility costs. This is temporal transfer of the same synthetic construction; original-attack evaluation remains separate.\n')
            validate_lock(root)
        work.rename(output)
        print('POISONING PAIRS')
        print(pd.DataFrame(paired).loc[lambda x:x.policy.eq('contextual')].to_string(index=False))
        print('LEGITIMATE SHIFT COST')
        print(utility_frame.loc[utility_frame.policy.eq('contextual')].to_string(index=False))
        print('CONTEXTUAL RUNS')
        print(summary.loc[summary.policy.eq('contextual')].to_string(index=False));print(f'\nSaved: {output}')
        print('Frozen reserved-normal replay complete. Prior outputs unchanged; no original-attack evaluation. Do not tune or rerun this period.')
    except Exception:
        shutil.rmtree(work,ignore_errors=True);raise


PROTOCOL_SHA256 = '7c6a8b553b8c3e530ca80a3684e75bdc0c3d37218fbd8fd116df7b02bfb4c802'


def required_paths(root):
    here=root/'governance_delivery'
    source=root/'data/processed/swat/partitioned_scaled_v1'
    base=root/'outputs/integration/swat_detector_comparison_v1'
    context=root/'outputs/integration/swat_context_magnitude_v2'
    deps=json.loads((here/'swat_reserved_dependencies.json').read_text())
    for n,h in deps.items():require(sha(here/n)==h,f'Reviewed dependency changed: {n}')
    protocol=here/'swat_reserved_protocol_v1.json'
    require(sha(protocol)==PROTOCOL_SHA256,'Protocol differs from fixed package')
    require(sha(here/'run_swat_reserved_replay.py')==sha(Path(__file__)),'Running implementation differs from installed runner')
    grid=json.loads((base/'condition_grid.json').read_text())
    require(grid['six_channels']==['FIT101','LIT101','FIT201','LIT301','FIT301','LIT401'],'Target scope changed')
    require(grid['scopes']==['six_channels','variable_numeric_channels'] and grid['directions']==[-1,1] and grid['amplitudes_training_range']==[.1,.25,.5],'Grid changed')
    return [source/'benign_test.parquet',source/'metadata.json',source/'scaler_parameters.csv',
        root/'configs/swat/scaling_v1/scaler_parameters.csv',root/'configs/swat/partition_plan_v1.json',
        base/'provenance.json',base/'condition_grid.json',base/'numeric_references.npz',
        base/'lagged_cross_ridge/initial_model.bin',base/'lagged_cross_ridge/initial_configuration.json',
        context/'checker.bin',context/'checker_thresholds.json',context/'normalization.csv',
        here/'run_swat_reserved_replay.py',protocol,here/'swat_reserved_dependencies.json']+[here/n for n in deps]


def freeze(root):
    paths=required_paths(root)
    destination=root/'configs/swat/reserved_replay_v1'
    require(not destination.exists(),f'Existing freeze preserved: {destination}')
    require(not (root/'outputs/integration/swat_reserved_replay_v1.attempt.json').exists(),'Evaluation already attempted')
    protocol=json.loads((root/'governance_delivery/swat_reserved_protocol_v1.json').read_text())
    lock={'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'protocol':protocol,
        'inputs_sha256':{str(p.relative_to(root)):sha(p) for p in paths}}
    destination.parent.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='reserved_lock_',dir=destination.parent))
    try:
        (work/'lock.json').write_text(json.dumps(lock,indent=2)+'\n')
        work.rename(destination)
    except Exception:
        shutil.rmtree(work,ignore_errors=True);raise
    print(f'Frozen {len(lock["inputs_sha256"])} inputs: {destination/"lock.json"}')
    print('Only bytes/metadata hashed. No model loading, fitting, calibration, or scoring performed.')
    return lock


def validate_lock(root):
    paths=required_paths(root)
    lock=json.loads((root/'configs/swat/reserved_replay_v1/lock.json').read_text())
    require(lock['protocol']==json.loads((root/'governance_delivery/swat_reserved_protocol_v1.json').read_text()),'Frozen protocol changed')
    expected={str(p.relative_to(root)) for p in paths}
    require(set(lock['inputs_sha256'])==expected,'Frozen input set changed')
    for name,digest in lock['inputs_sha256'].items():require(sha(root/name)==digest,f'Frozen input changed: {name}')
    return lock


def run(root):
    lock=validate_lock(root)
    output=root/'outputs/integration/swat_reserved_replay_v1'
    require(not output.exists(),f'Output already exists: {output}')
    attempt=output.with_name(output.name+'.attempt.json')
    attempt.parent.mkdir(parents=True,exist_ok=True)
    record={'status':'started','started_at_utc':datetime.now(timezone.utc).isoformat(),
        'lock_sha256':sha(root/'configs/swat/reserved_replay_v1/lock.json')}
    with attempt.open('x') as stream:json.dump(record,stream,indent=2)
    try:
        _run_locked(root,lock)
        record.update(status='completed',completed_at_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        record.update(status='failed',error_type=type(error).__name__,error=str(error))
        attempt.write_text(json.dumps(record,indent=2)+'\n')
        raise
    attempt.write_text(json.dumps(record,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path.home()/'AdaptationGovernance')
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--freeze',action='store_true');mode.add_argument('--run',action='store_true')
    args=parser.parse_args();root=args.root.resolve()
    if args.freeze:freeze(root)
    else:run(root)
