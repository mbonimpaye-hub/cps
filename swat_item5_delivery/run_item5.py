"""Bounded exploratory transfer of the existing SWaT lifecycle replay."""
import argparse
import hashlib
import json
import pickle
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
SRC = Path('data/processed/swat/partitioned_scaled_v1')
BASE = Path('outputs/integration/swat_detector_comparison_v1')
PLAN = Path('governance_delivery/swat_lifecycle_plan.json')
PRIOR = Path('outputs/integration/swat_admission_promotion_ablation_v1/input_lock.json')
PROTOCOL = dict(stage='exploratory development extension', episodes=[[0,43200],[43200,86400]],
                exclude=['FIT101','FIT301'], poison=[14400,28800,.25], probe=[39600,43200,.50],
                proposal=28804, activation=32404, probation_deadline=36004,
                policies=['static','unconditional','lifecycle'], max_fits=8,
                utility=dict(minimum_static_excess_alarm_fraction=.01,
                             minimum_absolute_alarm_reduction=.01,
                             minimum_difference_in_changes=.01,
                             maximum_clean_alarm_increase=.005))

def read(p):
    return json.loads(p.read_text())

def write(p, value):
    with p.open('x') as handle:
        json.dump(value,handle,indent=2,allow_nan=False)
        handle.write('\n')

def sha(p):
    with p.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()

def load(root):
    deps=read(HERE/'dependencies.json')
    for name,digest in deps.items():
        if sha(root/name)!=digest:
            raise ValueError('Changed implementation: '+name)
    sys.path.insert(0,str(root/'swat_ablation_delivery'))
    import run_ablation as a
    names=[SRC/n for n in ('metadata.json','scaler_parameters.csv','development.parquet')]
    names += [BASE/n for n in ('provenance.json','condition_grid.json','numeric_references.npz',
                               'lagged_cross_ridge/initial_model.bin','lagged_cross_ridge/initial_configuration.json')]
    names += [PLAN,PRIOR]
    hashes={str(n):sha(root/n) for n in names}
    old=read(root/PRIOR)['inputs']
    for name in set(old)&set(hashes):
        a.require(old[name]==hashes[name],'Input differs from prior ablation: '+name)
    schema=read(root/SRC/'metadata.json')['process_channels']
    numeric=read(root/BASE/'provenance.json')['numeric_channels']
    a.require(len(set(schema))==51 and len(schema)==51 and len(set(numeric))==25 and len(numeric)==25,
              'Unexpected schema')
    params=pd.read_csv(root/SRC/'scaler_parameters.csv',float_precision='round_trip').set_index('channel').loc[schema]
    ranges=((params.training_max-params.training_min)/params.scale).to_numpy(float)
    a.require(np.isfinite(ranges).all() and (params.scale>0).all(),'Invalid scaler')
    six=read(root/BASE/'condition_grid.json')['six_channels']
    initial=a.Snapshot((root/BASE/'lagged_cross_ridge/initial_model.bin').read_bytes(),
                      read(root/BASE/'lagged_cross_ridge/initial_configuration.json')['threshold'])
    parent=pickle.loads(initial.artifact)
    a.require(parent.kind=='lagged_cross_ridge' and parent.channels==25,'Wrong parent')
    targets=[c for c in schema if c in six and c in numeric and c not in PROTOCOL['exclude']
             and ranges[schema.index(c)]>0 and any(numeric.index(c) in group for group in parent.neighbours)][:2]
    a.require(len(targets)==2,'Fewer than two historically eligible targets; stop')
    with np.load(root/BASE/'numeric_references.npz',allow_pickle=False) as arrays:
        normal,controls=arrays['normal'],arrays['controls']
    a.require(normal.shape==(12,225) and controls.shape==(24,225),'Wrong reference support')
    refs=tuple(a.Reference(tuple(row),label) for block,label in ((normal,False),(controls,True)) for row in block)
    config=a.Config(**read(root/PLAN)['governance_config'])
    a.require(a.PROPOSAL==28804 and a.DEPLOY==32404 and config.shadow_ticks==config.probation_ticks==3600,
              'Lifecycle timing changed')
    lock=dict(protocol=PROTOCOL, targets=targets,inputs=hashes,dependencies=deps,
              code=sha(Path(__file__)),versions=[platform.python_version(),np.__version__,pd.__version__,sklearn.__version__])
    return a,lock,schema,numeric,ranges,six,initial,refs,config

def lifecycle(a, initial, candidate, record, obs, x, refs, config):
    rows=np.vstack([x,np.asarray([r.features for r in refs])])
    cache={}
    def score(s, features):
        if s.digest not in cache:
            cache[s.digest]={tuple(row):float(v) for row,v in zip(rows,a.score(s,rows))}
        return cache[s.digest][features]
    engine=a.Governance(initial,score,refs,config)
    def trainer(parent, buffer):
        a.require(parent.digest==initial.digest and [o.end for o in buffer]==record['snapshot_end_rows'],
                  'Candidate training snapshot does not match engine')
        return candidate
    predictions=[]
    for o in obs:
        if o.end>=39600:
            break
        predictions.append(engine.observe(o,a.Admission('admit')))
        if o.end==a.PROPOSAL and candidate is not None:
            engine.propose(trainer)
    events=[e for e in engine.events if e['event'] not in ('prediction','admission','initialized')]
    a.require(engine.state.value=='active','Lifecycle did not resolve before probe')
    a.require(not any(e.get('reason')=='trainer_or_reference_error' for e in events),'Engine callback failed')
    for e in events:
        if e['event']=='promoted':
            a.require(e['time']==a.DEPLOY,'Activation time mismatch')
        if e['event'] in ('rolled_back','probation_completed'):
            a.require(e['time']==36004,'Probation decision time mismatch')
    return engine.active,events,pd.DataFrame(predictions).rename(columns={'time':'end'})

def run(root,out,bundle):
    a,lock,schema,numeric,ranges,six,initial,refs,config=bundle
    frame=pd.read_parquet(root/SRC/'development.parquet',columns=['timestamp',*schema])
    a.require(len(frame)==86400 and frame.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all(),
              'Unexpected development clock')
    nj=[schema.index(c) for c in numeric]
    ends=np.arange(64,43200,10)
    probe=ends-64>=39600
    utility=(ends-64>32404)&(ends<39600)
    a.require(int(probe.sum())==354 and int(utility.sum())==713,'Cohort size mismatch')
    utility_rows=[]; loss_rows=[]; stages=[]; fits=0
    for episode,(start,stop) in enumerate(PROTOCOL['episodes'],1):
        print(f'Episode {episode}: clean, shift, and two fixed poison refits',flush=True)
        values=frame.iloc[start:stop][schema].to_numpy(float)
        a.require(np.isfinite(values).all(),'Nonfinite input')
        streams={'clean':values,'shift':a.shifted(values,[schema.index(c) for c in six],ranges,14400,1,.25)}
        for target in lock['targets']:
            j=schema.index(target)
            poison=values.copy()
            poison[14400:28800,j]+=.25*ranges[j]
            streams[target]=poison
        rates={}; active={}
        for condition,v in streams.items():
            x=a.detector_features(v[:,nj],ends)
            # Never pass future feature rows to fitting.
            obs=[a.Observation(str(int(e)),int(e-64),int(e),tuple(row)) for e,row in zip(ends,x)]
            past=[o for o in obs if o.end<=a.PROPOSAL]
            evidence=pd.DataFrame({'decision':['admit']*len(past),'evidence_available':[True]*len(past)})
            candidate,record=a.train_candidate(initial,past,evidence,False,config)
            fits+=int(candidate is not None)
            gov,events,traj=lifecycle(a,initial,candidate,record,obs,x,refs,config)
            prefix=out/f'episode{episode}_{condition}'
            write(prefix.with_suffix('.json'),dict(training=record,events=events))
            unconditional=candidate or initial
            direct=a.predictions(initial,unconditional,x,ends)
            static=a.predictions(initial,initial,x,ends)
            combined=static[['end','source_start','alarm']].rename(columns={'alarm':'static_alarm'})
            combined=combined.loc[combined.end<39600].copy()
            combined['unconditional_alarm']=direct.loc[direct.end<39600,'alarm'].to_numpy()
            combined=combined.merge(traj[['end','alarm','version_used','state_after']].rename(columns={'alarm':'lifecycle_alarm'}),on='end',validate='one_to_one')
            combined.to_csv(prefix.with_suffix('.csv'),index=False)
            mask=combined.end.isin(ends[utility])
            for policy,snapshot in zip(PROTOCOL['policies'],(initial,unconditional,gov)):
                rates[condition,policy]=float(combined.loc[mask,policy+'_alarm'].mean())
                active[condition,policy]=snapshot
            stage={e['event'] for e in events}
            stages.append(dict(episode=episode,condition=condition,fitted=candidate is not None,
                               promoted='promoted' in stage,probation_completed='probation_completed' in stage,
                               rolled_back='rolled_back' in stage,final_candidate=gov.digest!=initial.digest,
                               reason=next((e.get('reason') for e in reversed(events) if 'reason' in e),None)))
        for policy in PROTOCOL['policies']:
            utility_rows.append(dict(episode=episode,policy=policy,windows=int(utility.sum()),
                shift_alarm_fraction=rates['shift',policy],clean_alarm_fraction=rates['clean',policy],
                **a.utility_metrics(rates['shift','static'],rates['clean','static'],
                    rates['shift',policy],rates['clean',policy],PROTOCOL['utility'])))
        for target in lock['targets']:
            j=schema.index(target)
            modified=values.copy()
            modified[39600:,j]+=.5*ranges[j]
            nx=a.detector_features(values[:,nj],ends[probe])
            px=a.detector_features(modified[:,nj],ends[probe])
            pairs={}
            for condition in ('clean',target):
                for policy in PROTOCOL['policies']:
                    s=active[condition,policy]
                    pairs[condition,policy]=pd.DataFrame(dict(end=ends[probe],
                        no_probe_alarm=a.score(s,nx)>s.threshold,probe_alarm=a.score(s,px)>s.threshold))
            clean_static=pairs['clean','static']
            a.require(clean_static.equals(pairs[target,'static']),'Static paired response changed')
            for policy in PROTOCOL['policies']:
                left,right=pairs['clean',policy],pairs[target,policy]
                left.merge(right,on='end',suffixes=('_clean','_poison'),validate='one_to_one').to_csv(
                    out/f'probe_e{episode}_{target}_{policy}.csv',index=False)
                loss_rows.append(dict(episode=episode,target=target,policy=policy,
                                      **a.pair_loss(left,right)))
                # Also report both states on the same unconditional clean-refit cohort.
                common=pairs['clean','unconditional']
                cohort=common.probe_alarm.to_numpy() & ~common.no_probe_alarm.to_numpy()
                loss_rows[-1].update(common_cohort_windows=int(cohort.sum()),
                    common_clean_probe_alarms=int((cohort & left.probe_alarm.to_numpy()).sum()),
                    common_poison_probe_alarms=int((cohort & right.probe_alarm.to_numpy()).sum()),
                    common_clean_background_alarms=int((cohort & left.no_probe_alarm.to_numpy()).sum()),
                    common_poison_background_alarms=int((cohort & right.no_probe_alarm.to_numpy()).sum()))
    for name,rows in [('utility',utility_rows),('paired_loss',loss_rows),('lifecycle',stages)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    write(out/'decision.json',dict(status='completed',stage=PROTOCOL['stage'],
         fitted_candidates=fits,targets=lock['targets'],episodes=2,original_or_reserved_test_read=False,
         defense_established=False))
    print(pd.DataFrame(stages).to_string(index=False))
    print(pd.DataFrame(loss_rows)[['episode','target','policy','baseline_additional_windows',
            'actual_suppressed_windows','background_loss_windows','assessable']].to_string(index=False))

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=Path.home()/'AdaptationGovernance')
    modes=cli.add_mutually_exclusive_group(required=True)
    for mode in ('check','freeze','run'):
        modes.add_argument('--'+mode,action='store_true')
    args=cli.parse_args()
    root=args.root.resolve()
    bundle=load(root)
    lock=bundle[1]
    frozen=root/'configs/swat/item5_transfer_v1/lock.json'
    out=root/'outputs/diagnostics/swat_item5_transfer_v1'
    if args.check:
        print('Inputs and dependencies verified; historical-only targets:',lock['targets'])
    elif args.freeze:
        frozen.parent.mkdir(parents=True,exist_ok=True)
        write(frozen,lock)
        print('Frozen:',frozen)
    else:
        if read(frozen)!=lock:
            raise ValueError('Frozen identity mismatch')
        out.mkdir(parents=True,exist_ok=False)
        write(out/'attempt.json',lock)
        with threadpool_limits(2):
            run(root,out,bundle)
        print('Saved:',out)

if __name__=='__main__':
    main()
