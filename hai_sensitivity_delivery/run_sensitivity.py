"""Fixed synthetic sensitivity controls for the unchanged HAI ridge detector."""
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
from hai_ridge import Detector, endpoints

HERE=Path(__file__).resolve().parent
BASE='outputs/pilots/hai_ridge_baseline_v1'
DATA='data/processed/hai/prepared_v2'
PLAN={'starts_seconds':[43200,129600,216000], 'duration_seconds':3600,
      'range_fraction':.5, 'signs':[-1,1],
      'single_targets':['P1_FT01','P3_FIT01'],
      'six_channels':['P1_FT01','P1_LIT01','P1_PIT01','P2_SIT01','P3_FIT01','P4_ST_PT01'],
      'minimum_additional_alarm_windows':10,'required_additional_fraction':.8,
      'required_limited_passes_per_location':2,
      'required_bidirectional_single_locations':2,
      'score_atol':1e-10,'score_rtol':1e-10}


def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()


def write_json(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def environment():
 return dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)


def identity(root):
 expected=json.loads((HERE/'expected_dependencies.json').read_text())
 actual={}
 for name,digest in expected.items():
  path=root/name
  if not path.is_file():raise FileNotFoundError(path)
  actual[name]=sha(path)
  if actual[name]!=digest:raise ValueError('Dependency changed: '+name)
 original=json.loads((root/BASE/'frozen_identity.json').read_text())
 if environment()!=original['environment']:raise ValueError('Use the original frozen baseline Python environment')
 if sha(HERE/'hai_ridge.py')!=original['sources']['hai_ridge.py']:
  raise ValueError('Copied detector implementation differs from frozen baseline')
 if not json.loads((root/BASE/'decision.json').read_text())['clean_alarm_gate_pass']:
  raise ValueError('Baseline clean gate did not pass')
 config=json.loads((root/BASE/'configuration.json').read_text())
 channels=config['modeled_channels']
 par=pd.read_csv(root/DATA/'scaler_parameters.csv',float_precision='round_trip').set_index('channel')
 for c in PLAN['single_targets']+PLAN['six_channels']:
  if c not in channels or not par.loc[c,'training_range']>0:raise ValueError('Ineligible fixed probe target '+c)
 return {'dependencies':actual,'plan':PLAN,'environment':environment(),
         'sources':{str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*'))
                    if p.is_file() and p.suffix in ('.py','.json','.md')}}


def perturb(x,channels,group,offsets,start,stop):
 if not 0<=start<stop<=len(x):raise ValueError('Probe interval outside development')
 out=x.copy()
 for c in group:out[start:stop,channels.index(c)]+=offsets[c]
 return out


def pure_endpoints(n,start,stop):
 e=endpoints(n)
 return e[(e-59>=start)&(e<stop)]


def paired_metrics(clean,probe,threshold):
 a=np.asarray(clean)>threshold;b=np.asarray(probe)>threshold
 if len(a)==0:raise ValueError('No full-support endpoints')
 additional=(~a)&b;suppressed=a&(~b)
 return {'windows':len(a),'clean_alarm_windows':int(a.sum()),'probe_alarm_windows':int(b.sum()),
         'additional_alarm_windows':int(additional.sum()),'suppressed_alarm_windows':int(suppressed.sum()),
         'additional_alarm_fraction':float(additional.mean()),'clean_alarm_fraction':float(a.mean()),
         'probe_alarm_fraction':float(b.mean()),'mean_score_change':float(np.mean(np.asarray(probe)-clean))}


def decision(report):
 limited=report[report.scope.ne('broad')]
 counts={str(int(start)):int(limited.loc[limited.start_seconds.eq(start),'sensitivity_pass'].sum())
         for start in PLAN['starts_seconds']}
 targets=[]
 for c in PLAN['single_targets']:
  part=limited[limited.group.eq('single_'+c)]
  locations=sum(bool(part.loc[part.start_seconds.eq(start),'sensitivity_pass'].all())
                and len(part.loc[part.start_seconds.eq(start)])==2 for start in PLAN['starts_seconds'])
  targets.append({'channel':c,'bidirectional_pass_locations':int(locations),
                  'eligible_for_separate_followup_design':bool(locations>=PLAN['required_bidirectional_single_locations'])})
 gate=all(n>=PLAN['required_limited_passes_per_location'] for n in counts.values()) and any(t['eligible_for_separate_followup_design'] for t in targets)
 return {'status':'completed','sensitivity_gate_pass':bool(gate),'limited_passes_by_location':counts,
         'single_target_results':targets,'conditions':len(report),
         'broad_controls_count_toward_gate':False,'model_refitted':False,'threshold_changed':False,
         'adaptation_evaluated':False,'reserved_or_original_attack_telemetry_read':False,
         'interpretation':'Synthetic numerical sensitivity only; no physical attack or defense claim.',
         'stopping_rule':'If gate fails, close this fixed screen. No wider amplitudes or replacement targets.'}


def run(root,out,lock):
 frozen=json.loads(lock.read_text())
 if identity(root)!=frozen:raise ValueError('Frozen identity changed; no attempt started')
 if out.exists():raise FileExistsError(out)
 out.parent.mkdir(parents=True,exist_ok=True)
 write_json(out.with_name(out.name+'_attempt.json'),{'status':'started','lock_sha256':sha(lock)})
 work=Path(tempfile.mkdtemp(prefix='.hai-sensitivity-',dir=out.parent))
 try:
  config=json.loads((root/BASE/'configuration.json').read_text());channels=config['modeled_channels'];threshold=config['threshold']
  # Only a trusted locally fitted baseline pickle with pinned hash/environment.
  model=pickle.loads((root/BASE/'detector.pkl').read_bytes())
  if model.channels!=channels:raise ValueError('Model channel order mismatch')
  before=hashlib.sha256(pickle.dumps(model)).hexdigest()
  frame=pd.read_parquet(root/DATA/'scaled/development/train3.parquet')
  summary=json.loads((root/DATA/'summary.json').read_text())
  plan=pd.read_csv(root/DATA/'partition_plan.csv');row=plan.loc[plan.partition.eq('development')].iloc[0]
  if frame.columns.tolist()!=['timestamp','source_file','source_row']+summary['channels']:raise ValueError('Schema mismatch')
  if len(frame)!=row.rows or not frame.source_file.eq(row.source).all():raise ValueError('Source/length mismatch')
  np.testing.assert_array_equal(frame.source_row,np.arange(row.start_row,row.end_row_exclusive))
  times=pd.to_datetime(frame.timestamp)
  if str(times.iloc[0])!=row.first_timestamp or str(times.iloc[-1])!=row.last_timestamp:raise ValueError('Timestamp bounds mismatch')
  if not times.diff().dt.total_seconds().iloc[1:].eq(1).all():raise ValueError('Timestamp gap')
  x=frame[channels].to_numpy();original=x.copy()
  print('Reproducing archived clean development predictions ...',flush=True)
  ends,scores,_=model.components(x)
  archived=pd.read_parquet(root/BASE/'development_scores.parquet')
  np.testing.assert_array_equal(frame.source_row.iloc[ends],archived.source_row)
  np.testing.assert_array_equal(frame.timestamp.iloc[ends],archived.timestamp)
  np.testing.assert_allclose(scores,archived.score,atol=PLAN['score_atol'],rtol=PLAN['score_rtol'])
  np.testing.assert_array_equal(scores>threshold,archived.alarm)
  par=pd.read_csv(root/DATA/'scaler_parameters.csv',float_precision='round_trip').set_index('channel')
  groups=[('single_'+c,'single',[c]) for c in PLAN['single_targets']]
  groups += [('six_channels','six',PLAN['six_channels']),('broad_channels','broad',channels)]
  rows=[];pair_records=[]
  for start in PLAN['starts_seconds']:
   stop=start+PLAN['duration_seconds'];e=pure_endpoints(len(x),start,stop)
   if stop>len(x) or len(e)==0:raise ValueError('Predeclared probe support unavailable; no replacement')
   indices=np.searchsorted(ends,e);clean=scores[indices]
   for name,scope,group in groups:
    for sign in PLAN['signs']:
     label=f'start{start}__{name}__{sign:+d}'
     print('Scoring',label,flush=True)
     offsets={c:sign*PLAN['range_fraction']*float(par.loc[c,'training_range']/par.loc[c,'scale']) for c in group}
     changed=perturb(x,channels,group,offsets,start,stop)
     _,probe,residuals=model.components(changed,e)
     metrics=paired_metrics(clean,probe,threshold)
     passed=metrics['additional_alarm_windows']>=PLAN['minimum_additional_alarm_windows'] and metrics['additional_alarm_fraction']>=PLAN['required_additional_fraction']
     rows.append(dict(scenario=label,start_seconds=start,stop_seconds=stop,group=name,scope=scope,
                      sign=sign,range_fraction=PLAN['range_fraction'],controlled_channels=len(group),
                      sensitivity_pass=bool(passed),**metrics))
     largest=residuals.argmax(axis=1)
     for i,end in enumerate(e):
      pair_records.append({'scenario':label,'source_row_end':int(frame.source_row.iloc[end]),
          'source_row_start':int(frame.source_row.iloc[end-59]),'timestamp':str(frame.timestamp.iloc[end]),
          'clean_score':float(clean[i]),'probe_score':float(probe[i]),
          'clean_alarm':bool(clean[i]>threshold),'probe_alarm':bool(probe[i]>threshold),
          'largest_probe_residual_channel':channels[largest[i]]})
  np.testing.assert_array_equal(x,original)
  if hashlib.sha256(pickle.dumps(model)).hexdigest()!=before:raise ValueError('Detector changed')
  if identity(root)!=frozen:raise ValueError('Inputs/code changed during scoring')
  report=pd.DataFrame(rows);gate=decision(report)
  report.to_csv(work/'probe_summary.csv',index=False)
  pd.DataFrame(pair_records).to_parquet(work/'paired_windows.parquet',index=False)
  write_json(work/'decision.json',gate)
  write_json(work/'reproduction.json',{'clean_alarm_reproduction_exact':True,
      'maximum_absolute_score_difference':float(np.max(np.abs(scores-archived.score.to_numpy()))),
      'score_tolerance':{'atol':PLAN['score_atol'],'rtol':PLAN['score_rtol']},
      'source_values_preserved':True,'model_preserved':True,'threshold':threshold})
  write_json(work/'frozen_identity.json',frozen)
  write_json(work/'output_manifest.json',{str(p.relative_to(work)):sha(p) for p in sorted(work.rglob('*')) if p.is_file()})
  work.rename(out)
  print(report.to_string(index=False));print(json.dumps(gate,indent=2));print('Saved:',out)
 except Exception:
  shutil.rmtree(work,ignore_errors=True);raise


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,default=Path.home()/'AdaptationGovernance')
 group=p.add_mutually_exclusive_group(required=True)
 for name in ['check','freeze','run']:group.add_argument('--'+name,action='store_true')
 args=p.parse_args();root=args.project.expanduser().resolve()
 lock=root/'configs/hai/sensitivity_screen_v1/lock.json';out=root/'outputs/pilots/hai_sensitivity_screen_v1'
 if args.run:
  with threadpool_limits(limits=2):run(root,out,lock)
 else:
  payload=identity(root);print('PASS: frozen baseline dependencies verified. No probe scored.')
  if args.freeze:
   lock.parent.mkdir(parents=True,exist_ok=True);write_json(lock,payload);print('Frozen:',lock)

if __name__=='__main__':main()
