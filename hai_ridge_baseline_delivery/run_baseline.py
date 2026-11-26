"""One frozen HAI baseline. Reads fit/calibration/development only."""
import argparse
import hashlib
import json
import pickle
import platform
import shutil
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
from hai_ridge import CONFIG, Detector, endpoints

HERE = Path(__file__).resolve().parent
FILES = ['summary.json', 'channels.csv', 'partition_plan.csv', 'scaler_parameters.csv',
         'scaled/detector_fit/train1.parquet', 'scaled/calibration/train2.parquet',
         'scaled/development/train3.parquet']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()


def write_json(path, data):
    with path.open('x') as f: json.dump(data,f,indent=2,allow_nan=False);f.write('\n')


def expected():
    return json.loads((HERE/'expected_metadata/summary.json').read_text())


def eligibility(data):
    stats=pd.read_csv(data/'channels.csv')
    par=pd.read_csv(data/'scaler_parameters.csv',float_precision='round_trip')
    source=stats.loc[stats.file.eq('train1.csv')].set_index('channel')
    if source.index.has_duplicates: raise ValueError('Duplicate channel metadata')
    selected=[c for c in par.channel if int(source.loc[c,'unique'])>20]
    if len(selected)<6: raise ValueError('Insufficient eligible channels')
    return selected


def identity(data):
    for name in FILES:
        if not (data/name).is_file(): raise FileNotFoundError(data/name)
    for name in FILES[:4]:
        if sha(data/name)!=sha(HERE/'expected_metadata'/name):
            raise ValueError('Preprocessing metadata changed: '+name)
    return {'inputs':{name:sha(data/name) for name in FILES},
            'sources':{str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*'))
                       if p.is_file() and p.suffix in ('.py','.md','.json','.csv')},
            'configuration':CONFIG,'eligible_channels':eligibility(data),
            'environment':dict(python=platform.python_version(),numpy=np.__version__,
                               pandas=pd.__version__,sklearn=sklearn.__version__)}


def validate(frame, role, summary):
    expected_columns=['timestamp','source_file','source_row']+summary['channels']
    if frame.columns.tolist()!=expected_columns: raise ValueError('Unexpected schema')
    plan=pd.read_csv(HERE/'expected_metadata/partition_plan.csv')
    row=plan.loc[plan.partition.eq(role)].iloc[0]
    if len(frame)!=row.rows: raise ValueError('Partition length mismatch')
    if not frame.source_file.eq(row.source).all(): raise ValueError('Source mismatch')
    np.testing.assert_array_equal(frame.source_row,np.arange(row.start_row,row.end_row_exclusive))
    times=pd.to_datetime(frame.timestamp)
    if str(times.iloc[0])!=row.first_timestamp or str(times.iloc[-1])!=row.last_timestamp:
        raise ValueError('Timestamp endpoints mismatch')
    if not times.diff().dt.total_seconds().iloc[1:].eq(1).all():
        raise ValueError('Timestamp grid mismatch')
    if not np.isfinite(frame[summary['channels']].to_numpy()).all(): raise ValueError('Nonfinite data')


def run(data, out, lock):
    current=identity(data)
    frozen=json.loads(lock.read_text())
    if current!=frozen: raise ValueError('Frozen identity mismatch; no run started')
    if out.exists(): raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    attempt=out.with_name(out.name+'_attempt.json')
    write_json(attempt,{'status':'started','lock_sha256':sha(lock)})
    work=Path(tempfile.mkdtemp(prefix='.hai-ridge-',dir=out.parent))
    try:
        channels=frozen['eligible_channels']
        summary=expected()
        fit=pd.read_parquet(data/FILES[4]);validate(fit,'detector_fit',summary)
        x=fit[channels].to_numpy()
        print('Fitting fixed ridge:',len(channels),'targets',flush=True)
        model=Detector().fit(x,channels)
        # Pickle round trip must preserve actual fitting responses.
        blob=pickle.dumps(model,protocol=pickle.HIGHEST_PROTOCOL)
        model2=pickle.loads(blob)
        e,score,_=model.components(x,model.fit_ends)
        np.testing.assert_array_equal(score,model2.components(x,e)[1])
        (work/'detector.pkl').write_bytes(blob)
        pd.DataFrame({'source_row_end':model.fit_ends,'source_row_start':model.fit_ends-59,
                      'source_file':fit.source_file.iloc[0]}).to_csv(work/'fit_windows.csv',index=False)
        pd.DataFrame([{'channel':c,'residual_scale':model.scales[j],
                       'neighbours':json.dumps([channels[k] for k in model.neighbours[j]])}
                      for j,c in enumerate(channels)]).to_csv(work/'predictors.csv',index=False)
        del fit,x,model2
        reports=[]; blocks=[];contributors=[]
        threshold=None
        for role,filename in [('calibration',FILES[5]),('development',FILES[6])]:
            print('Scoring',role,flush=True)
            frame=pd.read_parquet(data/filename);validate(frame,role,summary)
            ends,scores,residual=model.components(frame[channels].to_numpy())
            if role=='calibration':
                threshold=float(np.quantile(scores,CONFIG['threshold_quantile'],method='higher'))
            alarm=scores>threshold
            largest=residual.argmax(axis=1)
            result=frame.iloc[ends][['timestamp','source_file','source_row']].reset_index(drop=True)
            result['support_start_row']=frame.source_row.iloc[ends-59].to_numpy()
            result['score']=scores;result['alarm']=alarm
            result['largest_residual_channel']=np.asarray(channels)[largest]
            result.to_parquet(work/(role+'_scores.parquet'),index=False)
            np.savez_compressed(work/(role+'_residuals.npz'),
                                normalized_absolute_residuals=residual,
                                channels=np.asarray(channels),source_row=result.source_row.to_numpy())
            block_ids=((pd.to_datetime(result.timestamp)-pd.to_datetime(frame.timestamp.iloc[0])).dt.total_seconds()//14400).astype(int)
            for b in sorted(block_ids.unique()):
                mask=block_ids.eq(b).to_numpy()
                blocks.append(dict(partition=role,four_hour_block=int(b),windows=int(mask.sum()),
                                   alarm_windows=int(alarm[mask].sum()),alarm_fraction=float(alarm[mask].mean())))
            for j,c in enumerate(channels):
                contributors.append(dict(partition=role,channel=c,residual_q95=float(np.quantile(residual[:,j],.95)),
                    residual_maximum=float(residual[:,j].max()),
                    largest_contributor_windows=int((largest==j).sum()),
                    largest_contributor_alarm_windows=int(((largest==j)&alarm).sum())))
            reports.append(dict(partition=role,windows=len(scores),alarm_windows=int(alarm.sum()),
                                alarm_fraction=float(alarm.mean()),
                                alarm_runs=int((alarm & ~np.r_[False,alarm[:-1]]).sum())))
        if identity(data)!=frozen: raise ValueError('Inputs or code changed during run')
        dev=reports[-1]
        dev_blocks=[b for b in blocks if b['partition']=='development']
        gate={'clean_alarm_gate_pass':bool(dev['alarm_fraction']<=CONFIG['maximum_development_alarm_fraction']
                  and all(b['alarm_fraction']<=CONFIG['maximum_four_hour_alarm_fraction'] for b in dev_blocks)),
              'overall_limit':.02,'four_hour_limit':.05,
              'anomaly_sensitivity_evaluated':False,'governance_evaluated':False,
              'interpretation':'Clean stability only. Passing does not authorize a defense claim.',
              'if_gate_fails':'Stop this fixed baseline branch; do not tune on development.'}
        pd.DataFrame(reports).to_csv(work/'summary.csv',index=False)
        pd.DataFrame(blocks).to_csv(work/'four_hour_blocks.csv',index=False)
        pd.DataFrame(contributors).to_csv(work/'contributors.csv',index=False)
        write_json(work/'decision.json',gate)
        write_json(work/'configuration.json',dict(configuration=CONFIG,threshold=threshold,
                    modeled_channels=channels,preprocessed_channels=len(summary['channels']),
                    excluded_channels=[c for c in summary['channels'] if c not in channels],
                    reserved_telemetry_read=False,protected_reference_read=False,
                    context_fit_read=False,adaptation_performed=False,
                    note='60-second decision grid context; predictors use only other channels at t-1 and t-5.'))
        write_json(work/'frozen_identity.json',frozen)
        write_json(work/'output_manifest.json',{str(p.relative_to(work)):sha(p)
                    for p in sorted(work.rglob('*')) if p.is_file()})
        work.rename(out)
        print(pd.DataFrame(reports).to_string(index=False))
        print('Threshold:',threshold);print(json.dumps(gate,indent=2));print('Saved:',out)
    except Exception:
        shutil.rmtree(work,ignore_errors=True)
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path.home()/'AdaptationGovernance')
    group=p.add_mutually_exclusive_group(required=True)
    for option in ('check','freeze','run'): group.add_argument('--'+option,action='store_true')
    args=p.parse_args();root=args.project.expanduser().resolve()
    data=root/'data/processed/hai/prepared_v2'
    lock=root/'configs/hai/ridge_baseline_v1/lock.json'
    out=root/'outputs/pilots/hai_ridge_baseline_v1'
    if args.run:
        with threadpool_limits(limits=2): run(data,out,lock)
    else:
        payload=identity(data)
        print('PASS: required files and supplied preprocessing metadata verified. No telemetry scored.')
        print('Eligible numeric targets:',len(payload['eligible_channels']))
        if args.freeze:
            lock.parent.mkdir(parents=True,exist_ok=True);write_json(lock,payload)
            print('Frozen:',lock)


if __name__=='__main__':main()
