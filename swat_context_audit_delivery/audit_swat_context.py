"""Inspect frozen residuals; no fitting, threshold selection, or policy replay."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,pickle,shutil,sys,tempfile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def audit(checker,values,ends):
    from swat_context import inputs,midpoint
    v=np.asarray(values,float);ends=np.asarray(ends,int)
    if not np.isfinite(v).all() or (ends<64).any() or (ends>=len(v)).any():
        raise ValueError('Invalid finite telemetry/window support')
    times=np.arange(5,len(v));individual=[];records=[]
    for m in checker.models:
        residual=np.abs(v[times,m['target']]-m['model'].predict(inputs(v,times,m['target'],m['neighbours'],m['kind'])))
        ranks=midpoint(m['reference'],residual)
        rolling=pd.Series(ranks,index=times).rolling(60,min_periods=60).max().loc[ends].to_numpy()
        full=np.full(len(v),np.nan);full[times]=residual
        individual.append((m,rolling,full))
    global_scores={kind:np.max([rank for m,rank,_ in individual if m['kind']==kind],axis=0) for kind in ('temporal','cross')}
    selected=np.unique(np.concatenate([np.arange(e-59,e+1) for e in ends]))
    for m,rank,residual in individual:
        r=residual[selected];ref=m['reference'];q95=float(np.quantile(ref,.95))
        records.append({'kind':m['kind'],'channel':checker.names[m['target']],
            'reference_samples':len(ref),'reference_max':float(ref.max()),'reference_q95':q95,
            'current_residual_median':float(np.median(r)),'current_residual_q95':float(np.quantile(r,.95)),
            'current_residual_max':float(r.max()),'fraction_above_reference_max':float((r>ref.max()).mean()),
            'q95_ratio_to_reference':float(np.quantile(r,.95)/q95) if q95>0 else None,
            'window_fraction_rank_one':float((rank==1).mean()),
            'largest_rank_contributor_including_ties':float((rank==global_scores[m['kind']]).mean())})
    return pd.DataFrame(records),global_scores,individual


def run(root):
    sys.path.insert(0,str(root/'governance_delivery'))
    from run_swat_poisoning import VARIANTS,interventions
    from swat_comparison_helpers import scenario_grid,shifted
    source=root/'data/processed/swat/partitioned_scaled_v1'
    prior=root/'outputs/integration/swat_context_admission_v1'
    base=root/'outputs/integration/swat_detector_comparison_v1'
    checker=pickle.loads((prior/'checker.bin').read_bytes())
    channels=json.loads((source/'metadata.json').read_text())['process_channels']
    if channels!=checker.names:raise ValueError('Checker/source channel order mismatch')
    pars=pd.read_csv(source/'scaler_parameters.csv',float_precision='round_trip').set_index('channel').loc[channels]
    ranges=((pars.training_max-pars.training_min)/pars.scale).to_numpy(float)
    grid=json.loads((base/'condition_grid.json').read_text())
    scopes={'six_channels':[channels.index(c) for c in grid['six_channels']],
        'variable_numeric_channels':[j for j in checker.numeric if ranges[j]>0]}
    paths=[prior/'checker.bin',prior/'checker_thresholds.json',source/'metadata.json',source/'scaler_parameters.csv',base/'condition_grid.json',Path(__file__),root/'governance_delivery/swat_context.py',root/'governance_delivery/run_swat_poisoning.py',root/'governance_delivery/swat_comparison_helpers.py']
    loaded={}
    for name in ('calibration','development'):
        path=source/f'{name}.parquet';paths.append(path);frame=pd.read_parquet(path)
        if not frame.timestamp.is_unique or not frame.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all():raise ValueError('Invalid source clock')
        loaded[name]=frame[channels].to_numpy(float)
    cal=loaded['calibration'];values=loaded['development'][:43200]
    if len(cal)!=86400 or len(values)!=43200:raise ValueError('Unexpected SWaT partition size')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output=root/'outputs/audit'/f'swat_context_residuals_{stamp}'
    output.parent.mkdir(parents=True,exist_ok=True);work=Path(tempfile.mkdtemp(prefix='residual_audit_',dir=output.parent))
    reports=[];comparisons=[];components=[];clean_individual=None
    try:
        with threadpool_limits(2):
            # Inspect the same calibration half used for thresholds, resetting boundary history.
            streams=[('calibration_threshold_half',cal[len(cal)//2:],prior/'calibration_scores.parquet')]
            streams += [(v[0],interventions(values,channels.index('FIT301'),ranges[channels.index('FIT301')],v)[0],prior/v[0]/'context.parquet') for v in VARIANTS]
            streams += [(name,shifted(values,scopes[scope],ranges,14400,direction,amplitude),prior/name/'context.parquet') for name,scope,direction,amplitude in scenario_grid(grid) if scope is not None]
            for name,v,saved_path in streams:
                print(f'Auditing {name}',flush=True);paths.append(saved_path)
                ends=np.arange(64,len(v),10);report,scores,individual=audit(checker,v,ends)
                report.insert(0,'stream',name);report.insert(1,'period','full_scored_stream');reports.append(report)
                saved=pd.read_parquet(saved_path)
                np.testing.assert_array_equal(ends,saved.end.to_numpy())
                for kind,s in scores.items():
                    np.testing.assert_array_equal(s,saved[kind].to_numpy())
                    components.append({'stream':name,'kind':kind,'windows':len(ends),'rank_one_fraction':float((s==1).mean()),'distinct_scores':len(np.unique(s))})
                if name=='clean':clean_individual=individual
                if name!='calibration_threshold_half':
                    # Pure windows whose complete support lies in the declared 4--8 hour interval.
                    selected=(ends-64>=14400)&(ends<28800)
                    raw=np.unique(np.concatenate([np.arange(e-59,e+1) for e in ends[selected]]))
                    for m,rank,residual in individual:
                        records={ 'stream':name,'period':'pure_hours_4_to_8','kind':m['kind'],
                            'channel':checker.names[m['target']],'residual_median':float(np.median(residual[raw])),
                            'residual_q95':float(np.quantile(residual[raw],.95)),
                            'fraction_above_reference_max':float((residual[raw]>m['reference'].max()).mean()),
                            'window_fraction_rank_one':float((rank[selected]==1).mean())}
                        if clean_individual is not None:
                            clean=next(x for x in clean_individual if x[0]['kind']==m['kind'] and x[0]['target']==m['target'])
                            delta=residual[raw]-clean[2][raw]
                            records.update(mean_residual_change_vs_clean=float(delta.mean()),
                                fraction_residual_increased_vs_clean=float((delta>0).mean()),
                                window_rank_change_fraction_vs_clean=float((rank[selected]!=clean[1][selected]).mean()))
                        comparisons.append(records)
            pd.concat(reports,ignore_index=True).to_csv(work/'predictor_residuals.csv',index=False)
            pd.DataFrame(comparisons).to_csv(work/'paired_residual_changes.csv',index=False)
            pd.DataFrame(components).to_csv(work/'component_saturation.csv',index=False)
            (work/'thresholds.json').write_bytes((prior/'checker_thresholds.json').read_bytes())
            (work/'audit_record.json').write_text(json.dumps({'saved_scores_reproduced_exactly':True,
                'models_refitted':False,'thresholds_changed':False,'reserved_tests_read':False,
                'input_sha256':{str(p.relative_to(root)) if p.is_relative_to(root) else str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                'interpretation':'Largest-contributor fractions include ties and may sum above one. Ratios with zero reference q95 are undefined; no diagnostic floor imposed. Predictor residual magnitudes are in saved scaled units, not physical severity. Examination of development is exploratory; do not choose a revision using one successful poison condition.'},indent=2)+'\n')
            (work/'research_status.md').write_text('WADI development is paused after fixed detector screens. SWaT is dataset two; BATADAL remains pending.\nSWaT contextual admission v1 has saturated numeric rank thresholds (all equal 1) and admitted every scored window in the supplied run. The positive-25-percent synthetic poisoning counterexample remains unmitigated.\nThis audit changes no experiment. Next: at most one fixed scoring revision specified using context/calibration evidence, then evaluate the full existing development grid and close this branch regardless of outcome. A positive research contribution and reserved-test effectiveness are not yet established.\n')
        work.rename(output)
        print('\nCALIBRATION AND CLEAN SATURATION CONTRIBUTORS (ties included)')
        table=pd.concat(reports,ignore_index=True)
        for name in ('calibration_threshold_half','clean'):
            print('\n'+name)
            print(table.loc[table.stream.eq(name)].sort_values('window_fraction_rank_one',ascending=False).head(10)[['kind','channel','window_fraction_rank_one','current_residual_q95','reference_q95','q95_ratio_to_reference']].to_string(index=False))
        print(f'\nSaved: {output}');print('Saved component scores reproduced exactly. No fitting, threshold changes, or reserved-test evaluation.')
    except Exception:
        shutil.rmtree(work,ignore_errors=True);raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path.home()/'AdaptationGovernance')
    args=parser.parse_args();run(args.root.resolve())
