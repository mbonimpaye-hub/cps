"""One fixed exploratory contextual-admission replay, preserving prior outputs."""
from pathlib import Path
from collections import Counter
import argparse, hashlib, inspect, json, pickle, shutil, tempfile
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


def run(root):
    here=Path(__file__).resolve().parent
    source=root/'data/processed/swat/partitioned_scaled_v1'
    base=root/'outputs/integration/swat_detector_comparison_v1'
    prior=root/'outputs/integration/swat_context_admission_v1'
    output=root/'outputs/integration/swat_context_magnitude_v2'
    require(not output.exists(),f'Output already exists: {output}')
    dependencies=json.loads((here/'swat_magnitude_dependencies.json').read_text())
    for name,digest in dependencies.items(): require(sha(here/name)==digest,f'Dependency changed: {name}')
    previous=json.loads((base/'provenance.json').read_text())
    for relative,digest in previous['inputs_sha256'].items():require(sha(root/relative)==digest,f'Comparison input changed: {relative}')
    channels=json.loads((source/'metadata.json').read_text())['process_channels'];numeric=previous['numeric_channels']
    require(len(channels)==51 and len(numeric)==25,'Unexpected channel schema')
    nj=[channels.index(c) for c in numeric];sj=[j for j,c in enumerate(channels) if c not in numeric]
    def load(name):
        frame=pd.read_parquet(source/f'{name}.parquet')
        require(frame.timestamp.is_unique and frame.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all(),'Invalid clock')
        v=frame[channels].to_numpy(float); require(np.isfinite(v).all(),'Nonfinite source');return frame,v
    _,calibration=load('calibration')
    frame,values=load('development');frame=frame.iloc[:43200];values=values[:43200]
    require(len(values)==43200,'Insufficient development')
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
    used=[source/f'{n}.parquet' for n in ('calibration','development')]+[source/'metadata.json',source/'scaler_parameters.csv',base/'provenance.json',base/'condition_grid.json',base/'numeric_references.npz',folder/'initial_model.bin',folder/'initial_configuration.json',Path(__file__),here/'swat_magnitude_context.py',here/'swat_magnitude_plan.json',here/'swat_magnitude_dependencies.json',prior/'checker.bin',prior/'summary.csv']+[here/n for n in dependencies]
    summaries=[];events=[];tables={};static_probe=None;shift_probes=[];reproduction=[];closure_rows=[]
    try:
        with threadpool_limits(2):
            print('Loading frozen predictors and calibrating magnitude scores ...',flush=True)
            frozen_bytes=(prior/'checker.bin').read_bytes();original=pickle.loads(frozen_bytes)
            require(original.names==channels,'Saved checker channel order mismatch')
            checker=MagnitudeContext.from_frozen(original)
            cal=checker.calibrate_magnitude(calibration)
            require(pickle.dumps(original,protocol=5)==pickle.dumps(pickle.loads(frozen_bytes),protocol=5),'Original checker mutated')
            pd.DataFrame(checker.normalization).to_csv(work/'normalization.csv',index=False)
            print('MAGNITUDE THRESHOLDS',json.dumps(checker.thresholds),flush=True)
            print('Calibration decision fractions:',cal.decision.value_counts(normalize=True).to_dict(),flush=True)
            pd.DataFrame(checker.qualification).to_json(work/'qualification.json',orient='records',indent=2)
            cal.to_parquet(work/'calibration_scores.parquet',index=False)
            (work/'checker.bin').write_bytes(pickle.dumps(checker,protocol=5))
            (work/'checker_thresholds.json').write_text(json.dumps(checker.thresholds,indent=2)+'\n')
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
                    if policy!='contextual':
                        old_path=prior/name/policy/'predictions.parquet';used.append(old_path)
                        old=pd.read_parquet(old_path)
                        fields=['time','score','alarm','version_used','threshold_used']
                        pd.testing.assert_frame_equal(result[fields].reset_index(drop=True),old[fields].reset_index(drop=True),check_exact=True)
                        reproduction.append({'variant':name,'policy':policy,'predictions_exact':True})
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
            (work/'provenance.json').write_text(json.dumps({'status':'completed','inputs_sha256':{str(p):sha(p) for p in used},
                'checker_fit':'Reused v1 context_fit predictors; no checker refitting','normalization_fit':'first calibration half residual q95 and target range','threshold_fit':'second calibration half',
                'reserved_test_evaluation':False,'exploratory_after_known_poisoning_result':True,
                'limitations':['Synthetic numerical offsets; physical feasibility unverified','Context and detector evidence are dependent',
                'No guarantee against manipulated context','Overlapping windows are dependent','Shift labels are experimental declarations, not operational facts',
                'Admission may prevent beneficial adaptation; report all conditions','No hyperparameter search'],
                'policies':['static','fixed_unconditional','split_control','contextual']},indent=2)+'\n')
            pd.DataFrame(reproduction).to_csv(work/'unchanged_control_reproduction.csv',index=False)
            previous_summary=pd.read_csv(prior/'summary.csv')
            for row in summaries:
                previous_row=previous_summary
                previous_row=previous_row.loc[(previous_row.variant==row['variant'])&(previous_row.policy==row['policy'])].iloc[0]
                closure_rows.append({'variant':row['variant'],'policy':row['policy'],
                    'rank_v1_admit_fraction':float(previous_row.admit_fraction),'magnitude_v2_admit_fraction':row['admit_fraction'],
                    'rank_v1_promotions':int(previous_row.promotions),'magnitude_v2_promotions':row['promotions'],
                    'rank_v1_probe_alarm_windows':int(previous_row.probe_alarm_windows),'magnitude_v2_probe_alarm_windows':row['probe_alarm_windows']})
            pd.DataFrame(closure_rows).to_csv(work/'rank_vs_magnitude.csv',index=False)
            (work/'branch_status.md').write_text('SWaT development scoring branch closed after one fixed magnitude revision. No further scoring configurations scheduled regardless of outcome. Inspect all paired poisoning, legitimate-shift utility, and sensitivity results; do not infer successful defense from withholding every update. Next dataset: BATADAL. Reserved-test evaluation remains pending a frozen final protocol.\n')
        work.rename(output)
        print('POISONING PAIRS')
        print(pd.DataFrame(paired).loc[lambda x:x.policy.eq('contextual')].to_string(index=False))
        print('LEGITIMATE SHIFT COST')
        print(pd.DataFrame(utility).loc[lambda x:x.policy.eq('contextual')].to_string(index=False))
        print('CONTEXTUAL RUNS')
        print(summary.loc[summary.policy.eq('contextual')].to_string(index=False));print(f'\nSaved: {output}')
        print('Single fixed revision complete; this scoring branch is closed. Prior outputs unchanged; no reserved-test evaluation.')
    except Exception:
        shutil.rmtree(work,ignore_errors=True);raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path.home()/'AdaptationGovernance')
    args=parser.parse_args();run(args.root.resolve())
