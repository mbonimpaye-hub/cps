"""Fixed exploratory matched-opportunity HAI candidate feasibility; no promotion guard."""
import argparse,hashlib,json,pickle,platform,shutil,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
from hai_ridge import endpoints
from feasibility import PLAN,schedule,refit,score,intervene,period,summarize

HERE=Path(__file__).resolve().parent
BASE='outputs/pilots/hai_ridge_baseline_v1'
CAL='outputs/integration/hai_calibration_comparison_v1'
DATA='data/processed/hai/prepared_v2'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def write(p,obj):
    with p.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')

def identity(root):
    expected=json.loads((HERE/'expected_dependencies.json').read_text())
    for n,h in expected.items():
        if sha(root/n)!=h:raise ValueError('Changed dependency: '+n)
    env=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)
    prior=json.loads((root/BASE/'frozen_identity.json').read_text())
    if env!=prior['environment']:raise ValueError('Use the frozen baseline environment')
    if sha(HERE/'hai_ridge.py')!=prior['sources']['hai_ridge.py']:raise ValueError('Different detector implementation')
    return dict(dependencies=expected,environment=env,plan=PLAN,project=str(root.resolve()),
        sources={str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*'))
            if p.is_file() and p.suffix in ['.py','.md','.json']},
        stage='Exploratory candidate feasibility on previously scored development observations; no confirmation or defense validation')

def validate(frame,summary,row):
    if frame.columns.tolist()!=['timestamp','source_file','source_row']+summary['channels']:raise ValueError('Schema mismatch')
    if len(frame)!=int(row.rows) or not frame.source_file.eq(row.source).all():raise ValueError('Source/length mismatch')
    np.testing.assert_array_equal(frame.source_row,np.arange(int(row.start_row),int(row.end_row_exclusive)))
    times=pd.to_datetime(frame.timestamp)
    if str(times.iloc[0])!=row.first_timestamp or str(times.iloc[-1])!=row.last_timestamp:raise ValueError('Time endpoints mismatch')
    if not times.diff().dt.total_seconds().iloc[1:].eq(1).all():raise ValueError('Timestamp gap')
    if not np.isfinite(frame[summary['channels']].to_numpy()).all():raise ValueError('Nonfinite telemetry')

def process_episode(parent,x,channels,ranges,scales,parent_tau,episode,work,plan=PLAN):
    ends,fit,hold=schedule(len(x),plan);original=x.copy();parent_blob=pickle.dumps(parent)
    candidates={};thresholds={};records=[];predictions={'ends':ends};saved=[]
    for kind in ['clean','shift','poison']:
        historical=intervene(x,channels,ranges,kind,plan=plan)
        candidate,tau=refit(parent,historical,fit,hold,scales)
        blob=pickle.dumps(candidate,protocol=pickle.HIGHEST_PROTOCOL)
        candidates[kind]=candidate;thresholds[kind]=tau
        directory=work/'candidates';directory.mkdir(exist_ok=True)
        (directory/f'episode{episode}_{kind}.pkl').write_bytes(blob)
        records.append(dict(episode=episode,condition=kind,model_sha256=hashlib.sha256(blob).hexdigest(),
            threshold=tau,fit_windows=len(fit),holdout_windows=len(hold),last_fit_endpoint=int(fit.max()),
            first_holdout_support=int(hold.min()-59),last_holdout_endpoint=int(hold.max()),
            decision_endpoint=int(plan['decision_hour']*3600),activation_endpoint=int(plan['activation_hour']*3600)))
        # No probe is present before candidate fitting/calibration ends.
        for sign in [0]+plan['probe_signs']:
            stream=intervene(x,channels,ranges,kind,sign,plan)
            parent_scores=None
            for policy,model,t in [('static',parent,parent_tau),('unconditional',candidate,tau)]:
                e,_,q=model.components(stream,ends);s=score(q,scales)
                active=e>=plan['activation_hour']*3600
                if policy=='static':parent_scores=s.copy()
                actual_scores=s if policy=='static' else np.where(active,s,parent_scores)
                actual_threshold=np.full(len(e),t) if policy=='static' else np.where(active,t,parent_tau)
                actual_alarm=actual_scores>actual_threshold
                predictions[(policy,kind,sign)]=actual_alarm
                rows=pd.DataFrame(dict(episode=episode,condition=kind,probe_sign=sign,policy=policy,
                    local_endpoint=e,local_support_start=e-59,score=actual_scores,threshold=actual_threshold,alarm=actual_alarm))
                rows['candidate_active']=active if policy=='unconditional' else False
                saved.append(rows)
        np.testing.assert_array_equal(candidate.neighbours,parent.neighbours)
        np.testing.assert_array_equal(candidate.scales,parent.scales)
    if pickle.dumps(parent)!=parent_blob:raise ValueError('Parent changed')
    np.testing.assert_array_equal(x,original)
    metrics=summarize(predictions,episode,plan)
    post=(ends-59>=plan['activation_hour']*3600)
    block=((ends-plan['activation_hour']*3600)//14400).astype(int)
    clean_rows=[]
    for policy in ['static','unconditional']:
        for kind in ['clean','shift','poison']:
            alarms=predictions[(policy,kind,0)]
            fractions=[float(alarms[post&(block==b)].mean()) for b in np.unique(block[post])]
            rate=float(alarms[post].mean());clean_pass=rate<=plan['maximum_clean_fraction'] and max(fractions)<=plan['maximum_four_hour_fraction']
            clean_rows.append(dict(episode=episode,policy=policy,condition=kind,windows=int(post.sum()),alarm_windows=int(alarms[post].sum()),
                alarm_fraction=rate,maximum_block_fraction=max(fractions),within_normal_alarm_budget=bool(clean_pass),
                interpreted_as_clean_stability=(kind=='clean')))
            for r in metrics:
                if r['policy']==policy:
                    if kind=='clean':r['postactivation_clean_pass']=bool(clean_pass)
                    if kind=='poison':r['postpoison_background_alarm_fraction']=rate
    ids=pd.DataFrame([dict(episode=episode,phase=phase,local_endpoint=int(e),local_support_start=int(e-59))
        for phase,selected in [('fit',fit),('holdout',hold)] for e in selected])
    return metrics,clean_rows,records,pd.concat(saved,ignore_index=True),ids

def run(root,out,lock):
    frozen=json.loads(lock.read_text())
    if identity(root)!=frozen:raise ValueError('Frozen identity changed; no attempt started')
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    write(lock.with_name('attempt.json'),dict(status='started',lock_sha256=sha(lock)))
    work=Path(tempfile.mkdtemp(prefix='.hai-feasibility-',dir=out.parent))
    try:
        parent=pickle.loads((root/BASE/'detector.pkl').read_bytes());parent_blob=pickle.dumps(parent)
        channels=parent.channels
        frame=pd.read_parquet(root/DATA/'scaled/development/train3.parquet')
        summary=json.loads((root/DATA/'summary.json').read_text());partitions=pd.read_csv(root/DATA/'partition_plan.csv')
        row=partitions.loc[partitions.partition.eq('development')].iloc[0];validate(frame,summary,row)
        par=pd.read_csv(root/DATA/'scaler_parameters.csv',float_precision='round_trip').set_index('channel')
        for c in [PLAN['target']]+PLAN['six_channels']:
            if c not in channels or par.loc[c,'training_range']<=0:raise ValueError('Ineligible fixed channel')
        ranges=(par.training_range/par.scale).to_dict()
        channel=pd.read_csv(root/CAL/'channel_calibration.csv',float_precision='round_trip')
        if channel.channel.tolist()!=channels:raise ValueError('Channel calibration order differs')
        scales=channel.calibration1_q99_scale.to_numpy()
        parent_tau=json.loads((root/CAL/'calibration.json').read_text())['thresholds']['channel_calibrated']
        metrics=[];clean=[];training=[];supports=[];predictions=[]
        for i,hour in enumerate(PLAN['episode_start_hours'],1):
            start=int(hour*3600);stop=start+PLAN['episode_hours']*3600
            if stop>len(frame):raise ValueError('Episode unavailable; no replacement')
            episode_frame=frame.iloc[start:stop].reset_index(drop=True)
            x=episode_frame[channels].to_numpy();print('Fitting/scoring fixed episode',i,flush=True)
            m,c,t,p,support=process_episode(parent,x,channels,ranges,scales,parent_tau,i,work)
            p['source_row_end']=episode_frame.source_row.iloc[p.local_endpoint.to_numpy()].to_numpy()
            p['timestamp']=episode_frame.timestamp.iloc[p.local_endpoint.to_numpy()].to_numpy()
            support['source_row_end']=episode_frame.source_row.iloc[support.local_endpoint.to_numpy()].to_numpy()
            support['source_row_start']=support.source_row_end-59
            metrics+=m;clean+=c;training+=t;predictions.append(p);supports.append(support)
        table=pd.DataFrame(metrics);table.to_csv(work/'security_utility.csv',index=False)
        pd.DataFrame(clean).to_csv(work/'clean_stability.csv',index=False)
        pd.DataFrame(training).to_csv(work/'candidate_training.csv',index=False)
        pd.concat(supports,ignore_index=True).to_csv(work/'training_support.csv',index=False)
        pd.concat(predictions,ignore_index=True).to_parquet(work/'paired_predictions.parquet',index=False)
        qualifying=[]
        for episode in range(1,4):
            p=table.loc[table.episode.eq(episode)&table.policy.eq('unconditional')&table.probe_sign.eq(1)].iloc[0]
            static=table.loc[table.episode.eq(episode)&table.policy.eq('static')&table.probe_sign.eq(1)].iloc[0]
            qualifies=bool(p.postactivation_clean_pass and static.postactivation_clean_pass and p.parent_probe_sensitivity_pass
                and p.joint_shift_pass and p.assessable and p.actual_suppression_fraction>=PLAN['minimum_poison_suppression'])
            qualifying.append(dict(episode=episode,joint_feasibility=qualifies))
        count=sum(r['joint_feasibility'] for r in qualifying)
        decision=dict(status='completed',stage='Exploratory candidate feasibility on previously scored development data',
            candidates_fitted=9,episodes=qualifying,joint_feasible_episodes=count,
            proceed_to_promotion_protocol_design=bool(count>=PLAN['minimum_joint_episodes']),
            promotion_guards_evaluated=False,probation_or_rollback_evaluated=False,defense_effectiveness_established=False,
            original_attack_telemetry_read=False,reserved_normal_telemetry_read=False,
            prior_calibration_recovery_failure_preserved=True,
            stopping_rule='If fewer than two joint-feasible episodes, close this fixed construction; no amplitude, target, timing or threshold search')
        if pickle.dumps(parent)!=parent_blob:raise ValueError('Parent artifact changed')
        if identity(root)!=frozen:raise ValueError('Sources changed during execution')
        write(work/'decision.json',decision);write(work/'frozen_identity.json',frozen)
        write(work/'preservation.json',dict(parent_unchanged=True,neighbours_and_residual_scales_unchanged=True,
            channel_calibration_unchanged=True,future_probes_not_used_in_fit=True))
        write(work/'output_manifest.json',{str(p.relative_to(work)):sha(p) for p in sorted(work.rglob('*')) if p.is_file()})
        work.rename(out)
        print(table[['episode','policy','probe_sign','difference_in_changes','joint_shift_pass',
            'baseline_additional_windows','actual_suppressed_windows','background_loss_windows',
            'postactivation_clean_pass']].to_string(index=False))
        print(json.dumps(decision,indent=2));print('Saved:',out)
    except Exception:
        shutil.rmtree(work,ignore_errors=True);raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,default=Path.home()/'AdaptationGovernance')
    g=p.add_mutually_exclusive_group(required=True)
    for n in ['check','freeze','run']:g.add_argument('--'+n,action='store_true')
    a=p.parse_args();root=a.project.expanduser().resolve()
    lock=root/'configs/hai/candidate_feasibility_v1/lock.json';out=root/'outputs/integration/hai_candidate_feasibility_v1'
    if a.run:
        with threadpool_limits(2):run(root,out,lock)
    else:
        payload=identity(root);print('PASS: pinned inputs and environment verified; no model fitting or telemetry scoring.')
        if a.freeze:lock.parent.mkdir(parents=True,exist_ok=True);write(lock,payload);print('Frozen:',lock)
