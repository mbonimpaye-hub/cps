"""Retrospective attribution of the unchanged, completed HAI sensitivity screen."""
import argparse
import hashlib
import importlib.util
import json
import pickle
import shutil
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from hai_ridge import Detector

HERE=Path(__file__).resolve().parent
SCREEN='outputs/pilots/hai_sensitivity_screen_v1'
TOL=1e-10


def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()


def write_json(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def load_screen(root):
 pins=json.loads((HERE/'expected_sources.json').read_text())
 for name,digest in pins.items():
  if sha(root/name)!=digest:raise ValueError('Original screen source changed: '+name)
 if sha(HERE/'hai_ridge.py')!=sha(root/'hai_sensitivity_delivery/hai_ridge.py'):
  raise ValueError('Copied detector implementation changed')
 spec=importlib.util.spec_from_file_location('hai_frozen_sensitivity',root/'hai_sensitivity_delivery/run_sensitivity.py')
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 return module


def identity(root,screen):
 current=screen.identity(root)
 previous=json.loads((root/'configs/hai/sensitivity_screen_v1/lock.json').read_text())
 if current!=previous:raise ValueError('Completed screen lock no longer matches')
 folder=root/SCREEN
 if json.loads((folder/'frozen_identity.json').read_text())!=previous:raise ValueError('Output identity mismatch')
 for name,digest in json.loads((folder/'output_manifest.json').read_text()).items():
  if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Invalid manifest path')
  if sha(folder/name)!=digest:raise ValueError('Screen output changed: '+name)
 state=json.loads((folder/'decision.json').read_text())
 if state['status']!='completed' or state['conditions']!=24 or state['sensitivity_gate_pass']:
  raise ValueError('Audit expects the completed failed 24-condition screen')
 baseline_manifest=json.loads((root/screen.BASE/'output_manifest.json').read_text())
 baseline_residual_hashes={}
 for name in ('calibration_residuals.npz','development_residuals.npz'):
  digest=sha(root/screen.BASE/name)
  if digest!=baseline_manifest[name]:raise ValueError('Baseline residual artifact changed: '+name)
  baseline_residual_hashes[name]=digest
 return {'prior_identity':current,'screen_outputs':{str(p.relative_to(folder)):sha(p)
            for p in sorted(folder.rglob('*')) if p.is_file()},
         'baseline_residual_artifacts':baseline_residual_hashes,
         'audit_sources':{str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*'))
                          if p.is_file() and p.suffix in ('.py','.md','.json')},
         'analysis_tolerance':TOL,'new_conditions':0,'new_candidates':0}


def affected_indices(model,controlled):
 controlled=set(controlled)
 return [j for j in range(len(model.channels)) if j in controlled or controlled.intersection(model.neighbours[j])]


def response_metrics(clean,probe,affected,dominant,threshold):
 if clean.shape!=probe.shape or not affected:raise ValueError('Incompatible residual matrices')
 cut=np.expm1(threshold)
 cmax=clean.max(axis=1);pmax=probe.max(axis=1)
 score_c=np.log1p(cmax);score_p=np.log1p(pmax)
 changed=np.max(np.abs(probe[:,affected]-clean[:,affected]),axis=1)>TOL
 same=np.isclose(score_c,score_p,rtol=TOL,atol=TOL)
 others=[j for j in range(clean.shape[1]) if j!=dominant]
 c_without=clean[:,others].max(axis=1) if others else np.zeros(len(clean))
 p_without=probe[:,others].max(axis=1) if others else np.zeros(len(probe))
 return dict(windows=len(clean),affected_predictors=len(affected),
   affected_response_changed_windows=int(changed.sum()),
   aggregate_score_unchanged_windows=int(same.sum()),
   changed_affected_response_without_aggregate_change=int((changed&same).sum()),
   clean_affected_above_threshold=int((clean[:,affected].max(axis=1)>cut).sum()),
   probe_affected_above_threshold=int((probe[:,affected].max(axis=1)>cut).sum()),
   clean_affected_maximum=float(clean[:,affected].max()),
   probe_affected_maximum=float(probe[:,affected].max()),
   clean_dominant_maximum=float(clean[:,dominant].max()),
   probe_dominant_maximum=float(probe[:,dominant].max()),
   clean_dominant_tied_max_windows=int((clean[:,dominant]==cmax).sum()),
   probe_dominant_tied_max_windows=int((probe[:,dominant]==pmax).sum()),
   clean_other_residuals_above_same_threshold=int((c_without>cut).sum()),
   probe_other_residuals_above_same_threshold=int((p_without>cut).sum()),
   mean_aggregate_score_change=float(np.mean(score_p-score_c)))


def run(root,out,lock,screen):
 frozen=json.loads(lock.read_text())
 if identity(root,screen)!=frozen:raise ValueError('Audit lock changed; no attempt started')
 if out.exists():raise FileExistsError(out)
 out.parent.mkdir(parents=True,exist_ok=True)
 write_json(out.with_name(out.name+'_attempt.json'),{'status':'started','lock_sha256':sha(lock)})
 work=Path(tempfile.mkdtemp(prefix='.hai-response-audit-',dir=out.parent))
 try:
  base=root/screen.BASE;data=root/screen.DATA
  config=json.loads((base/'configuration.json').read_text());channels=config['modeled_channels'];threshold=config['threshold']
  model=pickle.loads((base/'detector.pkl').read_bytes())
  if model.channels!=channels:raise ValueError('Model schema mismatch')
  model_before=hashlib.sha256(pickle.dumps(model)).hexdigest()
  par=pd.read_csv(data/'scaler_parameters.csv',float_precision='round_trip').set_index('channel')
  # Stored calibration residuals only: no calibration telemetry is reopened.
  manifest=json.loads((base/'output_manifest.json').read_text())
  for name in ('calibration_residuals.npz','development_residuals.npz'):
   if sha(base/name)!=manifest[name]:raise ValueError('Baseline residual artifact changed')
  cal=np.load(base/'calibration_residuals.npz',allow_pickle=False)
  np.testing.assert_array_equal(cal['channels'],channels)
  cal_r=cal['normalized_absolute_residuals']
  frame=pd.read_parquet(data/'scaled/development/train3.parquet')
  x=frame[channels].to_numpy();x_before=x.copy()
  print('Reproducing full clean development responses ...',flush=True)
  ends,clean_scores,clean_r=model.components(x)
  archived=pd.read_parquet(base/'development_scores.parquet')
  np.testing.assert_array_equal(frame.source_row.iloc[ends],archived.source_row)
  np.testing.assert_array_equal(frame.timestamp.iloc[ends],archived.timestamp)
  np.testing.assert_allclose(clean_scores,archived.score,atol=TOL,rtol=TOL)
  np.testing.assert_array_equal(clean_scores>threshold,archived.alarm)
  dev_archive=np.load(base/'development_residuals.npz',allow_pickle=False)
  np.testing.assert_array_equal(dev_archive['channels'],channels)
  np.testing.assert_array_equal(dev_archive['source_row'],archived.source_row)
  np.testing.assert_allclose(clean_r,dev_archive['normalized_absolute_residuals'],atol=TOL,rtol=TOL)
  winners=clean_r.argmax(axis=1)
  counts=np.bincount(winners,minlength=len(channels));dominant=int(np.argmax(counts))
  cut=float(np.expm1(threshold));baseline_rows=[]
  for partition,rs in [('calibration',cal_r),('development',clean_r)]:
   maximum=rs.max(axis=1)
   for j,c in enumerate(channels):
    baseline_rows.append(dict(partition=partition,channel=c,windows=len(rs),
      residual_scale=float(model.scales[j]),normalized_q50=float(np.median(rs[:,j])),
      normalized_q95=float(np.quantile(rs[:,j],.95)),normalized_maximum=float(rs[:,j].max()),
      individually_above_global_threshold=int((rs[:,j]>cut).sum()),
      tied_maximum_windows=int((rs[:,j]==maximum).sum()),
      first_argmax_windows=int((rs.argmax(axis=1)==j).sum())))
  saved_pairs=pd.read_parquet(root/SCREEN/'paired_windows.parquet')
  saved_report=pd.read_csv(root/SCREEN/'probe_summary.csv')
  rows=[];detail=[];window_records=[];reproduced=[]
  groups=[('single_'+c,[c]) for c in screen.PLAN['single_targets']]
  groups += [('six_channels',screen.PLAN['six_channels']),('broad_channels',channels)]
  for start in screen.PLAN['starts_seconds']:
   stop=start+screen.PLAN['duration_seconds'];e=screen.pure_endpoints(len(x),start,stop)
   clean=clean_r[np.searchsorted(ends,e)]
   for group,controlled in groups:
    affected=affected_indices(model,[channels.index(c) for c in controlled])
    for sign in screen.PLAN['signs']:
     label=f'start{start}__{group}__{sign:+d}';print('Attributing',label,flush=True)
     offsets={c:sign*screen.PLAN['range_fraction']*float(par.loc[c,'training_range']/par.loc[c,'scale']) for c in controlled}
     changed=screen.perturb(x,channels,controlled,offsets,start,stop)
     _,scores,rs=model.components(changed,e)
     pair=saved_pairs.loc[saved_pairs.scenario.eq(label)].reset_index(drop=True)
     if len(pair)!=len(e):raise ValueError('Prior paired cohort missing or changed')
     np.testing.assert_array_equal(pair.source_row_end,frame.source_row.iloc[e])
     np.testing.assert_array_equal(pair.source_row_start,frame.source_row.iloc[e-59])
     np.testing.assert_array_equal(pd.to_datetime(pair.timestamp),frame.timestamp.iloc[e])
     np.testing.assert_allclose(scores,pair.probe_score,atol=TOL,rtol=TOL)
     np.testing.assert_allclose(np.log1p(clean.max(axis=1)),pair.clean_score,atol=TOL,rtol=TOL)
     np.testing.assert_array_equal(scores>threshold,pair.probe_alarm)
     np.testing.assert_array_equal(np.log1p(clean.max(axis=1))>threshold,pair.clean_alarm)
     metrics=screen.paired_metrics(np.log1p(clean.max(axis=1)),scores,threshold)
     stored=saved_report.loc[saved_report.scenario.eq(label)]
     if len(stored)!=1:raise ValueError('Prior summary missing')
     for key,value in metrics.items():np.testing.assert_allclose(value,stored.iloc[0][key],atol=TOL,rtol=TOL)
     reproduced.append(label)
     rows.append(dict(scenario=label,group=group,start_seconds=start,sign=sign,
                 dominant_channel=channels[dominant],normalized_alarm_cut=cut,
                 **response_metrics(clean,rs,affected,dominant,threshold)))
     for j,c in enumerate(channels):
      delta=rs[:,j]-clean[:,j]
      detail.append(dict(scenario=label,channel=c,directly_controlled=c in controlled,
        structurally_affected=j in affected,neighbours=json.dumps([channels[k] for k in model.neighbours[j]]),
        changed_residual_windows=int((np.abs(delta)>TOL).sum()),
        mean_absolute_normalized_residual_change=float(np.mean(np.abs(delta))),
        clean_normalized_q95=float(np.quantile(clean[:,j],.95)),
        probe_normalized_q95=float(np.quantile(rs[:,j],.95)),
        probe_normalized_maximum=float(rs[:,j].max()),
        clean_above_threshold=int((clean[:,j]>cut).sum()),probe_above_threshold=int((rs[:,j]>cut).sum()),
        clean_absolute_residual_q95_original_units=float(np.quantile(clean[:,j],.95)*model.scales[j]*par.loc[c,'scale']),
        probe_absolute_residual_q95_original_units=float(np.quantile(rs[:,j],.95)*model.scales[j]*par.loc[c,'scale'])))
     for i,end in enumerate(e):
      window_records.append(dict(scenario=label,source_row_end=int(frame.source_row.iloc[end]),
        clean_score=float(np.log1p(clean[i].max())),probe_score=float(scores[i]),
        clean_dominant_residual=float(clean[i,dominant]),probe_dominant_residual=float(rs[i,dominant]),
        clean_affected_maximum=float(clean[i,affected].max()),probe_affected_maximum=float(rs[i,affected].max()),
        clean_maximum=float(clean[i].max()),probe_maximum=float(rs[i].max()),normalized_alarm_cut=cut))
  if len(reproduced)!=24:raise ValueError('Incomplete fixed condition replay')
  np.testing.assert_array_equal(x,x_before)
  if hashlib.sha256(pickle.dumps(model)).hexdigest()!=model_before:raise ValueError('Model changed')
  if identity(root,screen)!=frozen:raise ValueError('Source/inputs changed during audit')
  pd.DataFrame(baseline_rows).to_csv(work/'baseline_residuals.csv',index=False)
  pd.DataFrame(rows).to_csv(work/'response_summary.csv',index=False)
  pd.DataFrame(detail).to_csv(work/'channel_responses.csv',index=False)
  pd.DataFrame(window_records).to_parquet(work/'window_attribution.parquet',index=False)
  result={'status':'completed','reproduced_conditions':len(reproduced),
    'descriptive_dominant_channel':channels[dominant],
    'development_first_argmax_windows':int(counts[dominant]),'development_windows':len(clean_r),
    'threshold':threshold,'normalized_alarm_cut':cut,
    'model_or_threshold_changed':False,'new_conditions':0,'new_candidates':0,
    'governance_or_reserved_attack_evaluation':False,
    'interpretation':'Retrospective residual attribution only. Inspect activation and threshold margins before naming masking as the cause.',
    'branch_status':'Original failed sensitivity gate remains unchanged; no configuration search authorized by this audit.'}
  write_json(work/'audit_summary.json',result);write_json(work/'frozen_identity.json',frozen)
  write_json(work/'output_manifest.json',{str(p.relative_to(work)):sha(p) for p in sorted(work.rglob('*')) if p.is_file()})
  work.rename(out);print(json.dumps(result,indent=2));print('Saved:',out)
 except Exception:
  shutil.rmtree(work,ignore_errors=True);raise


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,default=Path.home()/'AdaptationGovernance')
 g=p.add_mutually_exclusive_group(required=True)
 for n in ('check','freeze','run'):g.add_argument('--'+n,action='store_true')
 args=p.parse_args();root=args.project.expanduser().resolve();screen=load_screen(root)
 lock=root/'configs/hai/response_attribution_v1/lock.json';out=root/'outputs/diagnostics/hai_response_attribution_v1'
 if args.run:
  with threadpool_limits(limits=2):run(root,out,lock,screen)
 else:
  payload=identity(root,screen);print('PASS: completed screen identity verified; no responses scored.')
  if args.freeze:lock.parent.mkdir(parents=True,exist_ok=True);write_json(lock,payload);print('Frozen:',lock)

if __name__=='__main__':main()
