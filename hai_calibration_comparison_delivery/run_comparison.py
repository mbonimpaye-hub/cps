"""One post-diagnostic calibration correction, evaluated once on reserved normal data."""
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
from hai_ridge import Detector,endpoints
from calibration_rules import RULES,calibration_masks,calibrate,score_rules,paired

HERE=Path(__file__).resolve().parent
BASE='outputs/pilots/hai_ridge_baseline_v1'
DATA='data/processed/hai/prepared_v2'
RESERVED=['original/benign_test/train3.parquet','scaled/benign_test/train3.parquet']
PLAN={'starts_seconds':[28800,86400,144000],'duration_seconds':3600,
      'range_fraction':.5,'signs':[-1,1],
      'single_targets':['P1_FT01','P3_FIT01'],
      'six_channels':['P1_FT01','P1_LIT01','P1_PIT01','P2_SIT01','P3_FIT01','P4_ST_PT01'],
      'maximum_clean_alarm_fraction':.02,'maximum_four_hour_alarm_fraction':.05,
      'maximum_clean_increase_vs_matched':.005,
      'required_additional_fraction':.8,'minimum_additional_windows':10,
      'required_limited_passes_per_location':2,'required_bidirectional_single_locations':2,
      'minimum_mean_limited_gain_vs_matched':.1,'score_atol':1e-10,'score_rtol':1e-10}


def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()


def write_json(p,data):
 with p.open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')


def environment():
 return dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)


def identity(root):
 expected=json.loads((HERE/'expected_dependencies.json').read_text());hashes={}
 for n,digest in expected.items():
  hashes[n]=sha(root/n)
  if hashes[n]!=digest:raise ValueError('Changed dependency: '+n)
 old=json.loads((root/BASE/'frozen_identity.json').read_text())
 if old['environment']!=environment():raise ValueError('Use frozen baseline software environment')
 if sha(HERE/'hai_ridge.py')!=old['sources']['hai_ridge.py']:raise ValueError('Detector implementation differs')
 if not json.loads((root/BASE/'decision.json').read_text())['clean_alarm_gate_pass']:
  raise ValueError('Initial clean gate failed')
 # Hashing bytes during check/freeze does not compute reserved scores.
 for n in RESERVED:hashes[DATA+'/'+n]=sha(root/DATA/n)
 return {'dependencies':hashes,'plan':PLAN,'environment':environment(),
         'sources':{str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*'))
                    if p.is_file() and p.suffix in ('.py','.md','.json')},
         'stage':'One exploratory correction with prospective reserved-normal scoring; prior development outcomes known.'}


def validate_reserved(original,scaled,summary,plan,parameters):
 row=plan.loc[plan.partition.eq('benign_test')].iloc[0];channels=summary['channels']
 columns=['timestamp','source_file','source_row']+channels
 for frame in (original,scaled):
  if frame.columns.tolist()!=columns or len(frame)!=int(row.rows):raise ValueError('Reserved schema/length mismatch')
  if not frame.source_file.eq(row.source).all():raise ValueError('Reserved source mismatch')
  np.testing.assert_array_equal(frame.source_row,np.arange(row.start_row,row.end_row_exclusive))
  times=pd.to_datetime(frame.timestamp)
  if str(times.iloc[0])!=row.first_timestamp or str(times.iloc[-1])!=row.last_timestamp:raise ValueError('Reserved time bounds mismatch')
  if not times.diff().dt.total_seconds().iloc[1:].eq(1).all():raise ValueError('Reserved timestamp gap')
  if not np.isfinite(frame[channels].to_numpy()).all():raise ValueError('Nonfinite reserved values')
 pd.testing.assert_frame_equal(original[columns[:3]],scaled[columns[:3]])
 par=parameters.set_index('channel').loc[channels]
 expected=(original[channels].to_numpy()-par.centre.to_numpy())/par.scale.to_numpy()
 np.testing.assert_array_equal(expected,scaled[channels].to_numpy())


def perturb(x,channels,controlled,par,start,stop,sign):
 if not 0<=start<stop<=len(x):raise ValueError('Probe outside fixed evaluation interval')
 changed=x.copy()
 for c in controlled:
  changed[start:stop,channels.index(c)]+=sign*PLAN['range_fraction']*float(par.loc[c,'training_range']/par.loc[c,'scale'])
 return changed


def assess(clean,blocks,probes):
 outcomes=[]
 matched=float(clean.loc[clean.rule.eq('matched_global'),'alarm_fraction'].iloc[0])
 for rule in RULES:
  c=float(clean.loc[clean.rule.eq(rule),'alarm_fraction'].iloc[0])
  b=blocks[blocks.rule.eq(rule)];limited=probes[probes.rule.eq(rule)&probes.scope.ne('broad')]
  counts={str(start):int(limited.loc[limited.start_seconds.eq(start),'sensitivity_pass'].sum()) for start in PLAN['starts_seconds']}
  target_results=[]
  for target in PLAN['single_targets']:
   part=limited[limited.group.eq('single_'+target)]
   n=sum(len(part[part.start_seconds.eq(start)])==2 and bool(part.loc[part.start_seconds.eq(start),'sensitivity_pass'].all()) for start in PLAN['starts_seconds'])
   target_results.append({'channel':target,'bidirectional_pass_locations':int(n),
                          'single_target_pass':bool(n>=PLAN['required_bidirectional_single_locations'])})
  sensitivity=all(n>=PLAN['required_limited_passes_per_location'] for n in counts.values()) and any(t['single_target_pass'] for t in target_results)
  stability=c<=PLAN['maximum_clean_alarm_fraction'] and bool((b.alarm_fraction<=PLAN['maximum_four_hour_alarm_fraction']).all())
  outcomes.append({'rule':rule,'clean_alarm_fraction':c,'clean_stability_pass':bool(stability),
                   'clean_increase_vs_matched':c-matched,'sensitivity_pass':bool(sensitivity),
                   'limited_passes_by_location':counts,'single_target_results':target_results,
                   'mean_limited_additional_fraction':float(limited.additional_alarm_fraction.mean()),
                   'joint_pass':bool(stability and sensitivity)})
 corrected=next(o for o in outcomes if o['rule']=='channel_calibrated')
 control=next(o for o in outcomes if o['rule']=='matched_global')
 gain=corrected['mean_limited_additional_fraction']-control['mean_limited_additional_fraction']
 recovery=corrected['joint_pass'] and corrected['clean_increase_vs_matched']<=PLAN['maximum_clean_increase_vs_matched'] and gain>=PLAN['minimum_mean_limited_gain_vs_matched']
 return {'status':'completed','rules':outcomes,'limited_gain_vs_matched':gain,
         'recovery_demonstrated_on_fixed_synthetic_controls':bool(recovery),
         'model_refitted':False,'governance_evaluated':False,'original_attack_telemetry_read':False,
         'reserved_normal_scored':True,'defense_effectiveness_established':False,
         'stopping_rule':'No configuration search. A failed correction stays failed; a pass requires a separate utility/poisoning protocol.'}


def run(root,out,lock):
 frozen=json.loads(lock.read_text())
 if identity(root)!=frozen:raise ValueError('Frozen identity changed; no attempt started')
 if out.exists():raise FileExistsError(out)
 out.parent.mkdir(parents=True,exist_ok=True)
 write_json(out.with_name(out.name+'_attempt.json'),{'status':'started','lock_sha256':sha(lock)})
 work=Path(tempfile.mkdtemp(prefix='.hai-calibration-',dir=out.parent))
 try:
  data=root/DATA;base=root/BASE
  config=json.loads((base/'configuration.json').read_text());channels=config['modeled_channels']
  model=pickle.loads((base/'detector.pkl').read_bytes())
  if model.channels!=channels:raise ValueError('Model schema differs')
  before=hashlib.sha256(pickle.dumps(model)).hexdigest()
  summary=json.loads((data/'summary.json').read_text());plan=pd.read_csv(data/'partition_plan.csv')
  par=pd.read_csv(data/'scaler_parameters.csv',float_precision='round_trip');params=par.set_index('channel')
  for c in PLAN['single_targets']+PLAN['six_channels']:
   if c not in channels or params.loc[c,'training_range']<=0:raise ValueError('Ineligible fixed target')
  cal=np.load(base/'calibration_residuals.npz',allow_pickle=False)
  np.testing.assert_array_equal(cal['channels'],channels)
  q=cal['normalized_absolute_residuals'];archived=pd.read_parquet(base/'calibration_scores.parquet')
  np.testing.assert_array_equal(cal['source_row'],archived.source_row)
  np.testing.assert_allclose(np.log1p(q.max(axis=1)),archived.score,atol=PLAN['score_atol'],rtol=PLAN['score_rtol'])
  np.testing.assert_array_equal(np.log1p(q.max(axis=1))>config['threshold'],archived.alarm)
  row=plan.loc[plan.partition.eq('calibration')].iloc[0]
  expected_rows=int(row.start_row)+endpoints(int(row.rows))
  np.testing.assert_array_equal(archived.source_row,expected_rows)
  first,second,boundary=calibration_masks(archived.source_row,int(row.start_row),int(row.rows))
  calibration=calibrate(q,first,second,config['threshold'])
  # Calibration is fully determined before reserved values are opened.
  pd.DataFrame({'channel':channels,'calibration1_q99_scale':calibration['channel_scales']}).to_csv(work/'channel_calibration.csv',index=False)
  write_json(work/'calibration.json',{'thresholds':calibration['thresholds'],
     'first_windows':int(first.sum()),'second_windows':int(second.sum()),
     'purged_windows':int((~(first|second)).sum()),'source_boundary_row':boundary,
     'predictor_weights_changed':False})
  pd.DataFrame({'source_row_end':archived.source_row,'support_start_row':archived.source_row-59,
                'calibration_stage':np.where(first,'channel_scale',np.where(second,'aggregate_threshold','purged'))}).to_csv(work/'calibration_support.csv',index=False)
  print('Calibration frozen from saved responses. Opening reserved normal partition ...',flush=True)
  original=pd.read_parquet(data/RESERVED[0]);frame=pd.read_parquet(data/RESERVED[1])
  validate_reserved(original,frame,summary,plan,par)
  del original
  x=frame[channels].to_numpy();initial=x.copy();ends,_,residuals=model.components(x)
  clean_scores=score_rules(residuals,calibration);clean=[];blocks=[];prediction=[]
  block_ids=((pd.to_datetime(frame.timestamp.iloc[ends])-pd.to_datetime(frame.timestamp.iloc[0])).dt.total_seconds()//14400).astype(int).to_numpy()
  for rule in RULES:
   scores=clean_scores[rule];tau=calibration['thresholds'][rule];alarm=scores>tau
   clean.append(dict(rule=rule,windows=len(scores),alarm_windows=int(alarm.sum()),alarm_fraction=float(alarm.mean()),
                     alarm_runs=int((alarm&~np.r_[False,alarm[:-1]]).sum())))
   for b in np.unique(block_ids):
    mask=block_ids==b;blocks.append(dict(rule=rule,four_hour_block=int(b),windows=int(mask.sum()),alarm_windows=int(alarm[mask].sum()),alarm_fraction=float(alarm[mask].mean())))
   part=frame.iloc[ends][['timestamp','source_file','source_row']].reset_index(drop=True)
   part['support_start_row']=frame.source_row.iloc[ends-59].to_numpy();part['rule']=rule;part['score']=scores;part['alarm']=alarm
   prediction.append(part)
  groups=[('single_'+c,'single',[c]) for c in PLAN['single_targets']]
  groups += [('six_channels','six',PLAN['six_channels']),('broad_channels','broad',channels)]
  probes=[];paired_rows=[]
  for start in PLAN['starts_seconds']:
   stop=start+PLAN['duration_seconds'];e=ends[(ends-59>=start)&(ends<stop)]
   if stop>len(x) or not len(e):raise ValueError('Fixed location unavailable; no replacement')
   pos=np.searchsorted(ends,e)
   for group,scope,controlled in groups:
    for sign in PLAN['signs']:
     label=f'start{start}__{group}__{sign:+d}';print('Scoring',label,flush=True)
     changed=perturb(x,channels,controlled,params,start,stop,sign)
     _,_,rq=model.components(changed,e);probe_scores=score_rules(rq,calibration)
     for rule in RULES:
      metrics=paired(clean_scores[rule][pos],probe_scores[rule],calibration['thresholds'][rule])
      passing=metrics['additional_alarm_windows']>=PLAN['minimum_additional_windows'] and metrics['additional_alarm_fraction']>=PLAN['required_additional_fraction']
      probes.append(dict(scenario=label,rule=rule,group=group,scope=scope,start_seconds=start,
                         sign=sign,controlled_channels=len(controlled),sensitivity_pass=bool(passing),**metrics))
      p=frame.iloc[e][['timestamp','source_file','source_row']].reset_index(drop=True)
      p['support_start_row']=frame.source_row.iloc[e-59].to_numpy();p['scenario']=label;p['rule']=rule
      p['clean_score']=clean_scores[rule][pos];p['probe_score']=probe_scores[rule]
      p['clean_alarm']=p.clean_score>calibration['thresholds'][rule];p['probe_alarm']=p.probe_score>calibration['thresholds'][rule]
      paired_rows.append(p)
  np.testing.assert_array_equal(initial,x)
  if hashlib.sha256(pickle.dumps(model)).hexdigest()!=before:raise ValueError('Predictor model changed')
  if identity(root)!=frozen:raise ValueError('Inputs/code changed during run')
  clean=pd.DataFrame(clean);blocks=pd.DataFrame(blocks);probes=pd.DataFrame(probes)
  outcome=assess(clean,blocks,probes)
  clean.to_csv(work/'clean_summary.csv',index=False);blocks.to_csv(work/'four_hour_blocks.csv',index=False)
  probes.to_csv(work/'probe_summary.csv',index=False)
  pd.concat(prediction,ignore_index=True).to_parquet(work/'clean_predictions.parquet',index=False)
  pd.concat(paired_rows,ignore_index=True).to_parquet(work/'paired_windows.parquet',index=False)
  write_json(work/'decision.json',outcome);write_json(work/'frozen_identity.json',frozen)
  write_json(work/'preservation.json',{'predictor_model_unchanged':True,'source_values_unchanged':True,
                                     'original_baseline_threshold_unchanged':True,'new_predictors_fitted':0})
  write_json(work/'output_manifest.json',{str(p.relative_to(work)):sha(p) for p in sorted(work.rglob('*')) if p.is_file()})
  work.rename(out);print(clean.to_string(index=False));print(json.dumps(outcome,indent=2));print('Saved:',out)
 except Exception:
  shutil.rmtree(work,ignore_errors=True);raise


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,default=Path.home()/'AdaptationGovernance')
 g=p.add_mutually_exclusive_group(required=True)
 for n in ['check','freeze','run']:g.add_argument('--'+n,action='store_true')
 args=p.parse_args();root=args.project.expanduser().resolve()
 lock=root/'configs/hai/calibration_comparison_v1/lock.json';out=root/'outputs/integration/hai_calibration_comparison_v1'
 if args.run:
  with threadpool_limits(limits=2):run(root,out,lock)
 else:
  payload=identity(root);print('PASS: dependencies and reserved file bytes verified; no reserved telemetry scored.')
  if args.freeze:lock.parent.mkdir(parents=True,exist_ok=True);write_json(lock,payload);print('Frozen:',lock)

if __name__=='__main__':main()
