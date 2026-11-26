"""Frozen TEP baseline and conditional fixed sensitivity screen."""
import argparse
import hashlib
import json
import pickle
import platform
import shutil
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
from tep_ridge import CHANNELS,CONFIG,Detector,calibrate,scores,probe,paired

HERE=Path(__file__).resolve().parent
ROLES=['detector_fit','calibration','development']
RULES=['channel_calibrated','global_reference']

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def environment():
    return dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)

def check(source,expected=HERE/'expected_metadata'):
    manifest=json.loads((expected/'output_manifest.json').read_text())
    for p in sorted(expected.iterdir()):
        if not p.is_file(): continue
        actual=source/p.name
        if sha(actual)!=sha(p): raise ValueError('Preparation metadata differs: '+p.name)
        if p.name in manifest and sha(actual)!=manifest[p.name]: raise ValueError('Invalid supplied manifest')
    hashes={}
    for role in ROLES:
        key='scaled/'+role+'.parquet';p=source/key
        if sha(p)!=manifest[key]: raise ValueError('Changed prepared telemetry: '+key)
        hashes[key]=sha(p)
    for p in expected.iterdir(): hashes[p.name]=sha(source/p.name)
    print('PASS: three permitted telemetry file hashes and supplied metadata verified; no telemetry scored.')
    return hashes

def freeze(source,config,expected=HERE/'expected_metadata'):
    hashes=check(source,expected)
    if config.exists(): raise FileExistsError(config)
    config.mkdir(parents=True)
    write(config/'lock.json',dict(inputs=hashes,code={n:sha(HERE/n) for n in ['tep_ridge.py','run_baseline.py','protocol.json']},
        environment=environment(),source=str(source.resolve())))
    print('Frozen:',config/'lock.json')

def verify_lock(source,config,expected):
    lock=json.loads((config/'lock.json').read_text());hashes=check(source,expected)
    if hashes!=lock['inputs'] or str(source.resolve())!=lock['source']: raise ValueError('Locked input identity changed')
    if environment()!=lock['environment']: raise ValueError('Environment differs from freeze')
    if {n:sha(HERE/n) for n in lock['code']}!=lock['code']: raise ValueError('Code/protocol differs from freeze')
    return lock

def load_role(source,role):
    f=pd.read_parquet(source/'scaled'/f'{role}.parquet')
    plan=pd.read_csv(source/'partition_plan.csv').set_index('partition').loc[role]
    if len(f)!=int(plan.rows) or set(f.simulationRun)!=set(range(int(plan.first_run),int(plan.last_run)+1)):
        raise ValueError('Partition membership differs')
    if not f.groupby('simulationRun',sort=False).size().eq(int(plan.samples_per_run)).all(): raise ValueError('Run length differs')
    return f

def execute(source,out,config,expected=HERE/'expected_metadata'):
    lock=verify_lock(source,config,expected)
    if out.exists(): raise FileExistsError(out)
    with (config/'attempt.json').open('x') as f: json.dump(dict(status='started',environment=environment()),f)
    out.parent.mkdir(parents=True,exist_ok=True);work=Path(tempfile.mkdtemp(prefix='.tep-baseline-',dir=out.parent))
    try:
        fit=load_role(source,'detector_fit');print('Fitting fixed cross-channel ridge ...')
        detector=Detector().fit(fit)
        with (work/'detector.pkl').open('wb') as f: pickle.dump(detector,f)
        detector.fit_ids.to_csv(work/'fit_windows.csv',index=False)
        predictors=[dict(target=CHANNELS[j],neighbours=[CHANNELS[k] for k in near],residual_scale=float(s))
            for j,near,s in zip(detector.targets,detector.neighbours,detector.scales)]
        write(work/'predictors.json',predictors)
        cal_frame=load_role(source,'calibration');cal_ids,cal_q=detector.residuals(cal_frame)
        cal=calibrate(cal_q,cal_ids)
        write(work/'calibration.json',{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in cal.items()})
        cal_ids['calibration_role']=np.where(cal_ids.simulationRun.isin(cal['c1_runs']),'channel_scale_C1','threshold_C2')
        cal_ids.to_csv(work/'calibration_support.csv',index=False)
        np.savez_compressed(work/'calibration_residuals.npz',residuals=cal_q)
        dev=load_role(source,'development');dev_ids,dev_q=detector.residuals(dev)
        np.savez_compressed(work/'development_residuals.npz',residuals=dev_q)
        clean_rows=[];run_rows=[];clean_predictions=[];gates={}
        for role,ids,q in [('calibration',cal_ids,cal_q),('development',dev_ids,dev_q)]:
            for rule in RULES:
                s,tau=scores(q,cal,rule);alarms=s>tau
                pred=ids[['simulationRun','sample']].copy();pred['partition']=role;pred['rule']=rule
                pred['score']=s;pred['threshold']=tau;pred['alarm']=alarms;clean_predictions.append(pred)
                byrun=pred.groupby('simulationRun',sort=False).alarm.agg(['size','sum','mean'])
                fraction=float(alarms.mean());run_fraction=float(byrun['mean'].le(.05).mean())
                clean_rows.append(dict(partition=role,rule=rule,windows=len(ids),alarm_windows=int(alarms.sum()),
                    alarm_fraction=fraction,run_fraction_at_or_below_five_percent=run_fraction,threshold=tau))
                for run,r in byrun.iterrows(): run_rows.append(dict(partition=role,rule=rule,simulationRun=int(run),
                    windows=int(r['size']),alarm_windows=int(r['sum']),alarm_fraction=float(r['mean'])))
                if role=='development': gates[rule]=bool(fraction<=.02 and run_fraction>=.9)
        pd.concat(clean_predictions,ignore_index=True).to_parquet(work/'clean_predictions.parquet',index=False)
        pd.DataFrame(clean_rows).to_csv(work/'clean_summary.csv',index=False)
        pd.DataFrame(run_rows).to_csv(work/'clean_by_run.csv',index=False)
        probe_rows=[];pairs=[]
        if gates['channel_calibrated']:
            parameters=pd.read_csv(source/'scaler_parameters.csv',float_precision='round_trip').set_index('channel')
            ranges=parameters.training_range/parameters.scale
            cases=[('single_'+c,[c],True) for c in CONFIG['single_targets']]
            cases += [('six_channels',CONFIG['six_channels'],True),('broad_all_targets',[CHANNELS[j] for j in detector.targets],False)]
            for run,part in dev.groupby('simulationRun',sort=False):
                part=part.reset_index(drop=True);ids,base_q=detector.residuals(part)
                pure=(ids['sample'].to_numpy()-59>=201)&(ids['sample'].to_numpy()<=400)
                for case,channels,limited in cases:
                    for sign in [-1,1]:
                        changed=probe(part,channels,sign,ranges);changed_ids,q=detector.residuals(changed)
                        pd.testing.assert_frame_equal(ids,changed_ids)
                        for rule in RULES:
                            base_s,tau=scores(base_q,cal,rule);changed_s,_=scores(q,cal,rule)
                            clean=base_s>tau;alarm=changed_s>tau
                            record=dict(simulationRun=int(run),rule=rule,probe=case,sign=sign,
                                controlled_channels=len(channels),limited_scope=limited,**paired(clean,alarm,pure))
                            probe_rows.append(record)
                            pair=ids.copy();pair['rule']=rule;pair['probe']=case;pair['sign']=sign
                            pair['pure_probe_support']=pure;pair['clean_score']=base_s;pair['probe_score']=changed_s
                            pair['clean_alarm']=clean;pair['probe_alarm']=alarm;pairs.append(pair)
        probe_columns=['simulationRun','rule','probe','sign','controlled_channels','limited_scope',
            'pure_windows','clean_alarm_windows','probe_alarm_windows','additional_alarm_windows',
            'suppressed_alarm_windows','additional_alarm_fraction','sensitivity_pass']
        table=pd.DataFrame(probe_rows,columns=probe_columns);table.to_csv(work/'probe_summary.csv',index=False)
        if pairs: pd.concat(pairs,ignore_index=True).to_parquet(work/'probe_pairs.parquet',index=False)
        sensitivity={}
        if len(table):
            for rule in RULES:
                limited=table.loc[table.rule.eq(rule)&table.limited_scope]
                counts=limited.groupby('simulationRun').sensitivity_pass.sum()
                singles={}
                for c in CONFIG['single_targets']:
                    both=limited.loc[limited.probe.eq('single_'+c)].groupby('simulationRun').sensitivity_pass.all()
                    singles[c]=float(both.mean())
                sensitivity[rule]=dict(run_fraction_with_two_limited_passes=float(counts.ge(2).mean()),
                    bidirectional_single_pass_run_fractions=singles,
                    sensitivity_gate_pass=bool(counts.ge(2).mean()>=.8 and max(singles.values())>=.8))
        decision=dict(status='completed',fitted_targets=len(detector.targets),clean_gate=gates,
            sensitivity=sensitivity,sensitivity_executed=bool(len(table)),
            proceed_to_governance_protocol_design=bool(gates['channel_calibrated'] and sensitivity.get('channel_calibrated',{}).get('sensitivity_gate_pass',False)),
            if_gate_fails='Close this fixed screen; do not change neighbours, amplitudes, thresholds or target set on these results',
            adaptation_evaluated=False,defense_effectiveness_established=False,reserved_or_fault_telemetry_read=False,
            interpretation='Simulation runs are reporting groups, not proven independent replications; sensor offsets are synthetic, not physical process faults')
        write(work/'decision.json',decision);write(work/'configuration.json',CONFIG);write(work/'input_lock.json',lock)
        if verify_lock(source,config,expected)!=lock: raise ValueError('Input identity changed during execution')
        write(work/'output_manifest.json',{str(p.relative_to(work)):sha(p) for p in sorted(work.rglob('*')) if p.is_file()})
        if out.exists(): raise FileExistsError(out)
        work.rename(out);write(config/'attempt.json',dict(status='completed',output=str(out)))
        print(pd.DataFrame(clean_rows).to_string(index=False));print(json.dumps(decision,indent=2));print('Saved:',out)
        return decision
    except Exception:
        shutil.rmtree(work,ignore_errors=True);raise

if __name__=='__main__':
    root=Path.home()/'AdaptationGovernance';p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=root/'data/processed/tep/prepared_v1')
    p.add_argument('--out',type=Path,default=root/'outputs/pilots/tep_ridge_baseline_v1')
    p.add_argument('--config',type=Path,default=root/'configs/tep/ridge_baseline_v1')
    g=p.add_mutually_exclusive_group(required=True)
    for name in ['check','freeze','run']: g.add_argument('--'+name,action='store_true')
    a=p.parse_args();source=a.source.expanduser();out=a.out.expanduser();config=a.config.expanduser()
    with threadpool_limits(2):
        if a.check: check(source)
        elif a.freeze: freeze(source,config)
        else: execute(source,out,config)
