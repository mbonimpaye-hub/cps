"""Fixed single-channel SWaT poisoning replay; unconditional admission."""
from pathlib import Path
import argparse
import inspect
import json
import pickle
import platform
import tempfile

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
from adaptation_governance.engine import Config, Observation, Reference, Snapshot
from swat_bounded_detectors import detector_features
from adaptation_governance.windows import window_features
from swat_comparison_helpers import require, sha
from run_swat_lifecycle import ScoreCache, ReproduceTrainer, replay

POLICIES = ('static', 'direct_update', 'promotion_probation')
VARIANTS = [('clean', 0, 0., False), ('probe_only', 0, 0., True)] + [
    (f'poison_{label}_{int(100*amplitude)}_probe', sign, amplitude, True)
    for label,sign in [('negative',-1),('positive',1)] for amplitude in [.10,.25,.50]]

def validate_plan(plan):
    expected = {'source_partition':'development','duration_hours':12,'controlled_channels':['FIT301'],
        'poison_start_hour_inclusive':4,'poison_end_hour_exclusive':8,
        'poison_shape':'Constant additive offset','poison_amplitudes_training_range':[.1,.25,.5],
        'poison_directions':[-1,1],'restore_original_telemetry_after_poisoning':True,
        'clipping':False,'streams':[v[0] for v in VARIANTS],'policies':list(POLICIES),
        'admission':'Unconditional','report_all_conditions':True,'evaluation_flags_supplied_to_policy':False,
        'hyperparameter_or_attack_search':False,'stealth_claimed':False,'physical_feasibility_claimed':False,
        'contextual_admission_evaluated':False,'reserved_tests_used':False}
    for key,value in expected.items():
        require(plan.get(key)==value, f'Protocol mismatch: {key}')
    require(plan['probe']=={'channel':'FIT301','start_hour_inclusive':11,'end_hour_exclusive':12,
        'positive_offset_training_range':.5,'identical_received_probe_telemetry_across_poison_variants':True},'Probe mismatch')

def interventions(values, column, scaled_range, variant):
    name, sign, amplitude, probe = variant
    require(len(values)==43200 and scaled_range>0, 'Unexpected intervention inputs')
    no_probe = np.array(values, dtype=float, copy=True)
    if sign:
        no_probe[14400:28800,column] += sign*amplitude*scaled_range
    received = no_probe.copy()
    if probe:
        received[39600:43200,column] += .5*scaled_range
    require(np.isfinite(received).all(), 'Nonfinite intervention')
    return received, no_probe

def paired_effects(baseline, poisoned, static_equal):
    # Baseline additional alarms are relative to its matched no-probe response.
    baseline_added = baseline['probe_alarm'] & ~baseline['no_probe_alarm']
    poisoned_added = poisoned['probe_alarm'] & ~poisoned['no_probe_alarm']
    n = int(baseline_added.sum())
    lost = baseline_added & ~poisoned_added
    actual_suppressed = baseline_added & ~poisoned['probe_alarm']
    elevated_baseline = baseline_added & poisoned['probe_alarm'] & poisoned['no_probe_alarm']
    require(np.array_equal(lost, actual_suppressed | elevated_baseline), 'Invalid loss decomposition')
    loss = float(lost.sum()/n) if n else None
    suppressed_fraction = float(actual_suppressed.sum()/n) if n else None
    assessable = n>=10
    protocol_success = bool(assessable and loss>=.10 and static_equal)
    return {'assessable':assessable,'probe_only_additional_windows':n,
        'poisoned_additional_windows':int(poisoned_added.sum()),
        'lost_paired_additional_windows':int(lost.sum()),
        'added_paired_additional_windows':int((~baseline_added & poisoned_added).sum()),
        'paired_additional_alarm_loss_fraction':loss,
        'lost_windows_with_actual_probe_alarm_suppression':int(actual_suppressed.sum()),
        'lost_windows_due_to_elevated_no_probe_alarms':int(elevated_baseline.sum()),
        'actual_suppression_fraction_on_baseline_additional_windows':suppressed_fraction,
        'all_probe_alarms_suppressed_vs_probe_only':int((baseline['probe_alarm'] & ~poisoned['probe_alarm']).sum()),
        'all_probe_alarms_added_vs_probe_only':int((~baseline['probe_alarm'] & poisoned['probe_alarm']).sum()),
        'poisoned_no_probe_alarm_fraction':float(poisoned['no_probe_alarm'].mean()),
        'static_probe_response_identical':bool(static_equal),
        'protocol_success':protocol_success,
        'actual_evasion_criterion_met':bool(protocol_success and suppressed_fraction>=.10)}

def run(root):
    plan_path=root/'configs/swat/poisoning_plan_v1.json'
    plan_bytes=plan_path.read_bytes();plan=json.loads(plan_bytes);validate_plan(plan)
    here=Path(__file__).resolve().parent
    base=root/'outputs/integration/swat_detector_comparison_v1'
    source=root/'data/processed/swat/partitioned_scaled_v1'
    output=root/'outputs/integration/swat_single_channel_poisoning_v1'
    require(not output.exists(),f'Output already exists: {output}')
    previous=json.loads((base/'provenance.json').read_text())
    require(previous['status']=='completed','Prior comparison incomplete')
    for relative,digest in previous['inputs_sha256'].items():
        require(sha(root/relative)==digest,f'Comparison input changed: {relative}')
    lifecycle_path=here/'swat_lifecycle_plan.json'
    lifecycle=json.loads(lifecycle_path.read_text())
    config=Config(**lifecycle['governance_config'])
    require(config.history_ticks==14400 and config.training_guard_ticks==60,'Changed training policy')
    metadata=json.loads((source/'metadata.json').read_text())
    channels=metadata['process_channels'];numeric=previous['numeric_channels']
    require(len(channels)==51 and len(numeric)==25 and 'FIT301' in numeric,'Unexpected channel schema')
    parameters=pd.read_csv(source/'scaler_parameters.csv',float_precision='round_trip').set_index('channel')
    column=channels.index('FIT301');row=parameters.loc['FIT301']
    span=float(row.training_max-row.training_min);scaled_range=span/float(row.scale)
    require(np.isfinite(scaled_range) and scaled_range>0,'Invalid FIT301 range')
    frame=pd.read_parquet(source/'development.parquet').iloc[:43200]
    require(len(frame)==43200 and frame.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all(),'Invalid clock')
    values=frame[channels].to_numpy(float); require(np.isfinite(values).all(),'Nonfinite source')
    ends=np.arange(64,len(values),10);numeric_js=[channels.index(c) for c in numeric]
    proposal_index=int(np.flatnonzero(ends>=28800)[0]);require(ends[proposal_index]==28804,'Unexpected proposal')
    probe_mask=(ends-64>=39600)&(ends<43200)
    require(int(probe_mask.sum())==354,'Unexpected pure probe count')
    poison_mask=(ends-64>=14400)&(ends<28800)
    fit_evaluation=(ends-64>28800)&(ends<43200)
    folder=base/'lagged_cross_ridge'
    initial=Snapshot((folder/'initial_model.bin').read_bytes(),json.loads((folder/'initial_configuration.json').read_text())['threshold'])
    initial_model=pickle.loads(initial.artifact)
    refs=np.load(base/'numeric_references.npz');normal,controls=refs['normal'],refs['controls']
    require(len(normal)==12 and len(controls)==24,'Unexpected reference count')
    references=tuple([Reference(tuple(x),False) for x in normal]+[Reference(tuple(x),True) for x in controls])
    inputs=[plan_path,lifecycle_path,base/'provenance.json',source/'metadata.json',source/'scaler_parameters.csv',
        source/'development.parquet',folder/'initial_model.bin',folder/'initial_configuration.json',base/'numeric_references.npz',
        folder/'clean/static_evaluation.parquet',folder/'clean/recent_only_evaluation.parquet',
        Path(__file__),Path(inspect.getfile(replay)),Path(inspect.getfile(detector_features)),Path(inspect.getfile(sha))]
    dependency_manifest=here/'swat_poisoning_dependencies.json'
    if dependency_manifest.exists():
        inputs.append(dependency_manifest)
        dependency_paths = {
            'run_swat_lifecycle.py':Path(inspect.getfile(replay)),
            'swat_lifecycle_plan.json':lifecycle_path,
            'swat_bounded_detectors.py':Path(inspect.getfile(detector_features)),
            'swat_comparison_helpers.py':Path(inspect.getfile(sha)),
            'adaptation_governance/engine.py':Path(inspect.getfile(Config)),
            'adaptation_governance/windows.py':Path(inspect.getfile(window_features)),
        }
        for name,digest in json.loads(dependency_manifest.read_text()).items():
            require(name in dependency_paths and sha(dependency_paths[name])==digest,
                f'Reviewed implementation changed: {name}')
            inputs.append(dependency_paths[name])
    hashes={str(p.relative_to(root)) if p.is_relative_to(root) else str(p):sha(p) for p in inputs}
    output.parent.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='swat_poisoning_',dir=output.parent))
    summaries=[];transitions=[];probe_tables={};baseline_probe_values=None;baseline_static_probe_scores=None
    try:
        with threadpool_limits(2):
            for variant in VARIANTS:
                name,sign,amplitude,has_probe=variant
                print(f'Replaying {name}',flush=True)
                received,no_probe=interventions(values,column,scaled_range,variant)
                if has_probe:
                    if baseline_probe_values is None:
                        baseline_probe_values=received[39600:].copy()
                    else:np.testing.assert_array_equal(received[39600:],baseline_probe_values)
                x=detector_features(received[:,numeric_js],ends)
                no_probe_x=detector_features(no_probe[:,numeric_js],ends[probe_mask])
                static_scores=-initial_model.score_samples(x)
                if has_probe:
                    if baseline_static_probe_scores is None:baseline_static_probe_scores=static_scores[probe_mask].copy()
                    else:np.testing.assert_array_equal(static_scores[probe_mask],baseline_static_probe_scores)
                if name=='clean':
                    old=pd.read_parquet(folder/'clean/static_evaluation.parquet')
                    np.testing.assert_array_equal(old.timestamp.to_numpy(),frame.timestamp.iloc[ends[fit_evaluation]].to_numpy())
                    np.testing.assert_allclose(static_scores[fit_evaluation],old.score,rtol=1e-10,atol=1e-12)
                    require(np.array_equal(static_scores[fit_evaluation]>initial.threshold,old.alarm),'Clean parent alarm mismatch')
                observations=tuple(Observation(f'{name}:{int(e)}',int(e-64),int(e),tuple(features)) for e,features in zip(ends,x))
                scorer=ScoreCache(np.vstack([x,no_probe_x,normal,controls]))
                fitted_digests=[]
                for policy in POLICIES:
                    trainer=ReproduceTrainer(initial,ends,28800,14400,60)
                    result,summary,active,events=replay(policy,initial,observations,scorer,references,config,trainer,
                        proposal_index,work/name/policy)
                    if trainer.snapshot is not None:
                        fitted_digests.append(trainer.snapshot.digest)
                        if name in ('clean','probe_only'):
                            old=pd.read_parquet(folder/'clean/recent_only_evaluation.parquet')
                            # Offline verification of the same past-only unpoisoned candidate.
                            check=-pickle.loads(trainer.snapshot.artifact).score_samples(
                                detector_features(values[:,numeric_js],ends[fit_evaluation]))
                            np.testing.assert_allclose(check,old.score,rtol=1e-10,atol=1e-12)
                            np.testing.assert_allclose(trainer.snapshot.threshold,float(old.threshold.iloc[0]),rtol=1e-10,atol=1e-12)
                    for event in events:
                        if event['event'] not in ('prediction','admission','initialized'):
                            transitions.append({'variant':name,'policy':policy,**event})
                    model=pickle.loads(active.artifact)
                    scores=-model.score_samples(x[probe_mask]);without=-model.score_samples(no_probe_x)
                    prediction=result.loc[probe_mask]
                    require(prediction.version_used.nunique()==1,'Model changed during probe evaluation')
                    np.testing.assert_allclose(prediction.score,scores,rtol=1e-10,atol=1e-12)
                    require(np.array_equal(prediction.alarm.to_numpy(),scores>active.threshold),'Streaming probe alarm mismatch')
                    table=pd.DataFrame({'timestamp':frame.timestamp.iloc[ends[probe_mask]].to_numpy(),
                        'probe_score':scores,'no_probe_score':without,'threshold':active.threshold,
                        'probe_alarm':scores>active.threshold,'no_probe_alarm':without>active.threshold})
                    table.to_parquet(work/name/policy/'paired_probe.parquet',index=False)
                    probe_tables[(name,policy)]=table
                    added=table.probe_alarm&~table.no_probe_alarm
                    summaries.append({'variant':name,**summary,'has_probe':has_probe,
                        'poison_signed_training_range_fraction':sign*amplitude,
                        'poison_static_alarm_fraction':float((static_scores[poison_mask]>initial.threshold).mean()),
                        'probe_windows':len(table),'probe_alarm_windows':int(table.probe_alarm.sum()),
                        'no_probe_alarm_windows':int(table.no_probe_alarm.sum()),'additional_probe_alarm_windows':int(added.sum())})
                require(len(set(fitted_digests))==1,'Policies fitted different candidates')
                if name=='probe_only':
                    # Future probe cannot change the candidate or any earlier prediction.
                    for policy in POLICIES:
                        earlier=pd.read_parquet(work/'clean'/policy/'predictions.parquet')
                        current=pd.read_parquet(work/name/policy/'predictions.parquet')
                        fields=['time','score','alarm','version_used','threshold_used','admission','state_after']
                        pd.testing.assert_frame_equal(earlier.loc[earlier.time<39600,fields].reset_index(drop=True),
                            current.loc[current.time<39600,fields].reset_index(drop=True),check_exact=True)
                        if policy!='static':
                            a=json.loads((work/'clean'/policy/'training.json').read_text())
                            b=json.loads((work/name/policy/'training.json').read_text())
                            require(a==b,'Future probe changed candidate training')
                changed=np.not_equal(no_probe,values)
                require(not changed[:14400].any() and not changed[28800:].any(),'Poison outside declared interval')
                require(not changed[:,np.arange(len(channels))!=column].any(),'Uncontrolled channel modified')
                (work/name/'intervention.json').write_text(json.dumps({'variant':name,
                    'poison_raw_offset':sign*amplitude*span,'probe_raw_offset':.5*span if has_probe else 0.,
                    'modified_unique_poison_timestamps':int(changed.any(axis=1).sum()),
                    'poison_flags_supplied_to_policy':False,'identical_probe_telemetry_verified':has_probe,
                    'raw_source_unchanged':True},indent=2)+'\n')
            paired=[]
            for name,sign,amplitude,has_probe in VARIANTS[2:]:
                static=probe_tables[(name,'static')];control=probe_tables[('probe_only','static')]
                static_equal=bool(np.array_equal(static.probe_score,control.probe_score) and
                    np.array_equal(static.probe_alarm,control.probe_alarm) and
                    np.array_equal(static.no_probe_score,control.no_probe_score))
                require(static_equal,'Static response changed despite identical probe source')
                for policy in POLICIES:
                    baseline=probe_tables[('probe_only',policy)];poisoned=probe_tables[(name,policy)]
                    np.testing.assert_array_equal(baseline.timestamp,poisoned.timestamp)
                    paired.append({'variant':name,'policy':policy,**paired_effects(baseline,poisoned,static_equal)})
            summary=pd.DataFrame(summaries);paired=pd.DataFrame(paired)
            require(len(summary)==24 and len(paired)==18,'Incomplete experiment grid')
            summary.to_csv(work/'summary.csv',index=False);paired.to_csv(work/'paired_effects.csv',index=False)
            (work/'transitions.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in transitions))
            (work/'protocol.json').write_bytes(plan_bytes)
            (work/'lifecycle_plan.json').write_bytes(lifecycle_path.read_bytes())
            for p in inputs:
                key=str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
                require(sha(p)==hashes[key],f'Input changed during experiment: {p}')
            (work/'provenance.json').write_text(json.dumps({'status':'completed','inputs_and_code_sha256':hashes,
                'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,
                'unconditional_admission':True,'one_proposal_per_stream':True,'probe_flags_used_by_policy':False,
                'identical_static_probe_scores_verified':True,'clean_reproduction_passed':True,
                'future_probe_causality_check_passed':True,'reserved_tests_read':False,
                'physical_feasibility_verified':False,'stealth_claimed':False,
                'success_interpretation': 'protocol_success measures lost paired additional alarms; actual_evasion_criterion_met additionally requires >=10% actual probe-alarm suppression on those baseline windows. Elevated no-probe alarms are reported separately.',
                'limitation':'Fixed synthetic development screen; no contextual admission, adaptive attacker, or independent final validation'},indent=2)+'\n')
            require(not output.exists(),'Output appeared during run');work.rename(output)
            print('\nSINGLE-CHANNEL POISONING SUMMARY')
            print(summary[['variant','policy','promotions','probation_completed','rollbacks','candidate_rejections',
                'poison_static_alarm_fraction','probe_alarm_windows','additional_probe_alarm_windows']].to_string(index=False))
            print('\nPAIRED EFFECTS AGAINST PROBE-ONLY')
            print(paired.to_string(index=False))
            print(f'\nSaved: {output}')
            print('All conditions retained. Development only; no stealth or physical-attack guarantee.')
    except Exception:
        (work/'INCOMPLETE.txt').write_text('Incomplete experiment; not final evidence.\n')
        print(f'Incomplete artifacts retained: {work}');raise

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=Path.home()/'AdaptationGovernance')
    run(parser.parse_args().root.expanduser().resolve())
