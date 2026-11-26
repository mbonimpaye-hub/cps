"""Fixed parent-only reference matching; candidate outcomes never select controls."""
from pathlib import Path
import argparse, hashlib, json, pickle, sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RUN='matched_reference_audit_v1'
PROTOCOL=dict(stage='exploratory development reference intervention', target='FIT301',
    comparison='AIT202', amplitudes=[.125,.25,.5,1.,2.], aligned_amplitude=.5,
    controls=24, anchors=12, signs=[1,-1], support=65, modified_rows=60,
    match='Exact parent additional-alarm counts separately by sign; minimum total ten',
    tie_break='Lowest amplitude in the fixed grid', same_amplitude_required=False,
    match_score_distribution=False, replacement_channel_allowed=False,
    candidates=['clean','six_channels__+1__0.25','poison_positive_25_probe'],
    arms=['broad','aligned','sensitivity_matched_comparison'],
    proposal=28804, activation=32404, probe_start=39600, end=43200,
    new_fitting=False, probation=False, reserved_telemetry=False,
    selection_before_candidate_deserialization=True,
    stopping_rule='If no exact sign-specific match exists, stop before candidate scoring; no wider grid or fallback')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def choose(aligned, library):
    """Only parent alarm indicators; neither candidate labels nor outcomes accepted."""
    required=np.asarray(aligned['additional_by_sign'],dtype=int)
    if required.shape!=(2,) or required.min()<0:raise ValueError('Invalid sign counts')
    if required.sum()<10:return dict(status='unassessable_aligned',selected=None)
    eligible=[r for r in library if np.array_equal(np.asarray(r['additional_by_sign']),required)]
    if not eligible:return dict(status='no_sensitivity_match',selected=None)
    winner=min(eligible,key=lambda r:r['amplitude'])
    return dict(status='matched',selected=winner['amplitude'],additional_by_sign=required.tolist())


def controls(values, numeric_js, channel, raw_range, amplitude, feature_fn):
    if values.shape[0]!=43200 or not np.isfinite(values).all():raise ValueError('Invalid historical reference')
    normal=[];altered=[]
    for end in np.arange(64,43200,3600):
        block=values[end-64:end+1].copy()
        normal.append(feature_fn(block[:,numeric_js],np.array([64]))[0])
        for sign in PROTOCOL['signs']:
            changed=block.copy();changed[5:,channel]+=sign*amplitude*raw_range
            altered.append(feature_fn(changed[:,numeric_js],np.array([64]))[0])
    return np.asarray(normal),np.asarray(altered)


def parent_signature(parent, threshold, normal, altered):
    normal_alarm=-parent.score_samples(normal)>threshold
    control_alarm=-parent.score_samples(altered)>threshold
    added=control_alarm&~np.repeat(normal_alarm,2)
    return dict(additional_by_sign=[int(added[0::2].sum()),int(added[1::2].sum())],
                total=int(added.sum()),control_alarms=int(control_alarm.sum()),
                normal_alarms=int(normal_alarm.sum()))


def dependencies(root):
    expected=json.loads((HERE/'dependencies.json').read_text())
    for name,digest in expected.items():
        path=root/name
        if not path.is_file() or sha(path)!=digest:raise ValueError('Changed/missing implementation: '+name)
    g=root/'governance_delivery';sys.path.insert(0,str(g));sys.path.insert(0,str(root/'swat_ablation_delivery'))
    import run_ablation as a
    return a


def paths(root):
    src=root/'data/processed/swat/partitioned_scaled_v1'
    base=root/'outputs/integration/swat_detector_comparison_v1'
    old=root/'outputs/integration/swat_admission_promotion_ablation_v1'
    result=[src/n for n in ['metadata.json','scaler_parameters.csv','protected_reference.parquet','development.parquet']]
    result += [base/n for n in ['provenance.json','numeric_references.npz','lagged_cross_ridge/initial_model.bin','lagged_cross_ridge/initial_configuration.json']]
    result += [root/'governance_delivery/swat_lifecycle_plan.json',old/'status.json']
    for variant in PROTOCOL['candidates']:
        result += [old/variant/'unfiltered'/n for n in ['candidate.bin','training.json','gate_decision.json']]
        result += [old/variant/'unfiltered_no_promotion'/n for n in ['predictions.parquet','paired_probe.parquet']]
    return result


def payload(root):
    dependencies(root)
    if json.loads((HERE/'reference_protocol.json').read_text())!=PROTOCOL:raise ValueError('Protocol document differs from code')
    for p in paths(root):
        if not p.is_file():raise FileNotFoundError(p)
    expected_outputs=json.loads((HERE/'archived_output_hashes.json').read_text())
    for name,digest in expected_outputs.items():
        if sha(root/name)!=digest:raise ValueError('Output differs from supplied archived evidence: '+name)
    status=json.loads((root/'outputs/integration/swat_admission_promotion_ablation_v1/status.json').read_text())
    if status.get('status')!='completed':raise ValueError('Prior ablation is not complete')
    archived=json.loads((root/'outputs/integration/swat_admission_promotion_ablation_v1/input_lock.json').read_text())
    relevant={str(p.relative_to(root)) for p in paths(root)}
    for name,digest in archived['inputs'].items():
        if name in relevant and sha(root/name)!=digest:raise ValueError('Input differs from completed ablation: '+name)
    provenance=json.loads((root/'outputs/integration/swat_detector_comparison_v1/provenance.json').read_text())
    for name,digest in provenance['inputs_sha256'].items():
        if name in relevant and sha(root/name)!=digest:raise ValueError('Historical input differs from baseline provenance: '+name)
    return dict(protocol=PROTOCOL,inputs={str(p.relative_to(root)):sha(p) for p in paths(root)},
        delivery={p.name:sha(p) for p in sorted(HERE.glob('*')) if p.suffix in ('.py','.json')},
        original_outcomes_known=True)


def reserved_identity_audit(root,out):
    """Existing predictions only; never reads reserved source telemetry or binaries."""
    src=root/'outputs/integration/swat_reserved_replay_v1'
    records=[];endpoint_rows=[]
    if not src.is_dir():
        (out/'reserved_identity_status.json').write_text(json.dumps(dict(status='missing_saved_replay',resolved=False),indent=2)+'\n')
        return
    for policy in ['static','fixed_unconditional','split_control','contextual']:
        folder=src/'probe_only'/policy
        pair_path=folder/'paired_probe.parquet';pred_path=folder/'predictions.parquet'
        config_path=folder/'active_configuration.json'
        if not all(p.is_file() for p in [pair_path,pred_path,config_path]):
            records.append(dict(policy=policy,status='missing_saved_records'));continue
        pairs=pd.read_parquet(pair_path);pred=pd.read_parquet(pred_path)
        time_column='time' if 'time' in pred else 'end'
        mask=(pred[time_column]-64>=39600)&(pred[time_column]<43200)
        ends=pred.loc[mask,time_column].to_numpy()
        if len(ends)!=len(pairs) or len(pairs)!=354:raise ValueError('Reserved pair/endpoint count mismatch: '+policy)
        cfg=json.loads(config_path.read_text());b=pairs.probe_alarm.to_numpy(bool)&~pairs.no_probe_alarm.to_numpy(bool)
        for e,pa,na,ba in zip(ends,pairs.probe_alarm,pairs.no_probe_alarm,b):
            endpoint_rows.append(dict(policy=policy,end=int(e),probe_alarm=bool(pa),background_alarm=bool(na),additional=bool(ba)))
        records.append(dict(policy=policy,status='available',windows=len(pairs),additional=int(b.sum()),
            threshold=cfg['threshold'],active_digest=cfg['digest'],
            version_ids=','.join(map(str,sorted(pred.loc[mask,'version_used'].unique()))) if 'version_used' in pred else '',
            pair_sha256=sha(pair_path),prediction_sha256=sha(pred_path),configuration_sha256=sha(config_path)))
    frame=pd.DataFrame(records);ep=pd.DataFrame(endpoint_rows);comparisons=[]
    available=frame[frame.status.eq('available')]
    if 'static' in set(available.policy):
        initial=available[available.policy.eq('static')].iloc[0]
        static_ends=ep.loc[ep.policy.eq('static'),'end'].to_numpy()
        for _,row in available.iterrows():
            identity=bool(row.active_digest==initial.active_digest and row.threshold==initial.threshold)
            same_ends=bool(np.array_equal(ep.loc[ep.policy.eq(row.policy),'end'],static_ends))
            different_count=bool(row.additional!=initial.additional)
            comparisons.append(dict(policy=row.policy,same_as_static_configuration=identity,
                same_endpoints_as_static=same_ends,additional=int(row.additional),
                interpretation=('different_active_configuration' if not identity else
                  'different_endpoint_cohort' if not same_ends else
                  'unresolved_same_identity_different_count' if different_count else 'same_static_baseline'),
                discrepancy_explained=bool(not different_count or not identity or not same_ends)))
    frame.to_csv(out/'reserved_baseline_identity.csv',index=False)
    ep.to_csv(out/'reserved_baseline_endpoints.csv',index=False)
    complete=len(available)==4 and len(comparisons)==4
    (out/'reserved_identity_status.json').write_text(json.dumps(dict(status='extracted',
      resolved=bool(complete and all(r['discrepancy_explained'] for r in comparisons)),comparisons=comparisons,
      note='Configuration and support comparisons explain cohort identity; they do not independently reproduce source telemetry scoring.'),indent=2)+'\n')


def execute(root):
    cfg=root/'configs/swat'/RUN
    lock=json.loads((cfg/'lock.json').read_text())
    if payload(root)!=lock:raise ValueError('Frozen inputs or delivery changed')
    with (cfg/'attempt.json').open('x') as f:json.dump(dict(started=True),f)
    out=root/'outputs/diagnostics'/RUN;out.mkdir(parents=True,exist_ok=False)
    try:
        result=experiment(root,out)
        if payload(root)!=lock:raise ValueError('Inputs changed during analysis')
        (out/'decision.json').write_text(json.dumps(result,indent=2)+'\n')
        (out/'input_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
        print(json.dumps(result,indent=2));print('Saved:',out)
    except Exception as error:
        (out/'status.json').write_text(json.dumps(dict(status='failed',error=repr(error)),indent=2)+'\n')
        raise


def experiment(root,out):
    a=dependencies(root)
    src=root/'data/processed/swat/partitioned_scaled_v1';base=root/'outputs/integration/swat_detector_comparison_v1'
    old=root/'outputs/integration/swat_admission_promotion_ablation_v1'
    schema=json.loads((src/'metadata.json').read_text())['process_channels']
    numeric=json.loads((base/'provenance.json').read_text())['numeric_channels'];nj=[schema.index(c) for c in numeric]
    if len(numeric)!=25:raise ValueError('Wrong target count')
    params=pd.read_csv(src/'scaler_parameters.csv',float_precision='round_trip').set_index('channel').loc[schema]
    ranges=((params.training_max-params.training_min)/params.scale).to_numpy(float)
    ref=pd.read_parquet(src/'protected_reference.parquet')
    if len(ref)!=43200 or not ref.timestamp.is_unique or not ref.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all():raise ValueError('Reference clock changed')
    rv=ref[schema].to_numpy(float)
    initial=a.Snapshot((base/'lagged_cross_ridge/initial_model.bin').read_bytes(),
        json.loads((base/'lagged_cross_ridge/initial_configuration.json').read_text())['threshold'])
    parent=pickle.loads(initial.artifact)
    def affected(channel):
        j=numeric.index(channel)
        return {i for i in range(parent.channels) if i==j or j in parent.neighbours[i]}
    if not affected(PROTOCOL['target']).isdisjoint(affected(PROTOCOL['comparison'])):raise ValueError('Comparison dependency sets are not disjoint')
    j=schema.index(PROTOCOL['target']);cj=schema.index(PROTOCOL['comparison'])
    normal,aligned=controls(rv,nj,j,ranges[j],.5,a.detector_features)
    arrays=np.load(base/'numeric_references.npz');np.testing.assert_array_equal(normal,arrays['normal'])
    target_signature=parent_signature(parent,initial.threshold,normal,aligned)
    library=[];generated={}
    for amplitude in PROTOCOL['amplitudes']:
        n,c=controls(rv,nj,cj,ranges[cj],amplitude,a.detector_features)
        np.testing.assert_array_equal(n,normal)
        generated[amplitude]=c
        library.append(dict(amplitude=amplitude,**parent_signature(parent,initial.threshold,normal,c)))
    choice=choose(target_signature,library)
    # Commit selection before reading candidate binaries, scores or development telemetry.
    (out/'parent_only_selection.json').write_text(json.dumps(dict(protocol=PROTOCOL,aligned=target_signature,
        library=library,choice=choice,affected=sorted(affected(PROTOCOL['target'])),
        comparison_affected=sorted(affected(PROTOCOL['comparison']))),indent=2)+'\n')
    pd.DataFrame(library).to_csv(out/'parent_library.csv',index=False)
    reserved_identity_audit(root,out)
    if choice['selected'] is None:
        return dict(status='completed',matching_status=choice['status'],candidate_evaluations=0,
             new_candidates_fitted=0,defense_established=False,reserved_telemetry_read=False,
             interpretation='No eligible sensitivity-matched comparison in the fixed library; no fallback or grid extension')
    matched=generated[choice['selected']]
    arms=dict(broad=arrays['controls'],aligned=aligned,sensitivity_matched_comparison=matched)
    for arm,c in arms.items():np.savez_compressed(out/(arm+'_controls.npz'),normal=normal,controls=c)
    dev=pd.read_parquet(src/'development.parquet')
    if len(dev)!=86400 or not dev.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all():raise ValueError('Development clock changed')
    v=dev.iloc[:43200][schema].to_numpy(float)
    if not np.isfinite(v).all():raise ValueError('Nonfinite development')
    ends=np.arange(64,43200,10);probe=(ends-64>=39600)&(ends<43200);utility=(ends-64>32404)&(ends<39600)
    if int(probe.sum())!=354 or int(utility.sum())!=713:raise ValueError('Cohort convention changed')
    six=[schema.index(c) for c in json.loads((base/'condition_grid.json').read_text())['six_channels']]
    config=a.Config(**json.loads((root/'governance_delivery/swat_lifecycle_plan.json').read_text())['governance_config'])
    pairs={};static_pairs={};summaries=[];reproduced=0
    for variant in PROTOCOL['candidates']:
        no=v.copy()
        if variant.startswith('six_channels'):no=a.shifted(v,six,ranges,14400,1,.25)
        elif variant.startswith('poison'):no[14400:28800,j]+=.25*ranges[j]
        x=a.detector_features(no[:,nj],ends)
        ev=pd.DataFrame(dict(end=ends,decision='admit',evidence_available=True))
        observations=tuple(a.Observation(str(int(e)),int(e-64),int(e),tuple(row)) for e,row in zip(ends,x))
        folder=old/variant/'unfiltered';record=json.loads((folder/'training.json').read_text())
        candidate=a.Snapshot((folder/'candidate.bin').read_bytes(),record['threshold'])
        if candidate.digest!=record['digest']:raise ValueError('Candidate digest mismatch')
        cm=pickle.loads(candidate.artifact)
        if cm.kind!=parent.kind or cm.channels!=parent.channels:raise ValueError('Incompatible saved candidate')
        np.testing.assert_array_equal(cm.residual_scale,parent.residual_scale)
        for left,right in zip(cm.neighbours,parent.neighbours):np.testing.assert_array_equal(left,right)
        actual=a.predictions(initial,candidate,x,ends)
        prior=pd.read_parquet(old/variant/'unfiltered_no_promotion/predictions.parquet')
        pd.testing.assert_frame_equal(actual,prior,check_exact=False,rtol=1e-10,atol=1e-12)
        if variant.startswith('poison'):no_probe=v.copy()
        else:no_probe=no
        probe_values=no_probe.copy();probe_values[39600:,j]+=.5*ranges[j]
        px=a.detector_features(probe_values[:,nj],ends[probe]);nx=a.detector_features(no_probe[:,nj],ends[probe])
        static_pairs[variant]=pd.DataFrame(dict(end=ends[probe],probe_alarm=a.score(initial,px)>initial.threshold,
             no_probe_alarm=a.score(initial,nx)>initial.threshold))
        for arm,c in arms.items():
            refs=tuple([a.Reference(tuple(row),False) for row in normal]+[a.Reference(tuple(row),True) for row in c])
            accepted,events,reason=a.promotion_decision(initial,candidate,record,observations,ev,x,refs,config)
            if arm=='broad':
                prior_gate=json.loads((folder/'gate_decision.json').read_text())
                if accepted!=prior_gate['accepted'] or reason['reason']!=prior_gate['reason']:raise ValueError('Original broad gate failed reproduction')
                reproduced+=1
            active=candidate if accepted else initial
            prediction=a.predictions(initial,active,x,ends)
            pair=pd.DataFrame(dict(end=ends[probe],probe_alarm=a.score(active,px)>active.threshold,
                 no_probe_alarm=a.score(active,nx)>active.threshold))
            pairs[variant,arm]=pair
            dest=out/variant/arm;dest.mkdir(parents=True)
            pc=a.score(initial,c);cc=a.score(candidate,c)
            pn=np.repeat(a.score(initial,normal)>initial.threshold,2)
            cn=np.repeat(a.score(candidate,normal)>candidate.threshold,2)
            pd.DataFrame(dict(control_id=np.arange(24),sign=[1,-1]*12,
                parent_score=pc,candidate_score=cc,parent_threshold=initial.threshold,
                candidate_threshold=candidate.threshold,parent_alarm=pc>initial.threshold,
                candidate_alarm=cc>candidate.threshold,parent_normal_alarm=pn,
                candidate_normal_alarm=cn)).to_csv(dest/'control_responses.csv',index=False)
            pair.to_parquet(dest/'paired_probe.parquet',index=False)
            prediction.to_parquet(dest/'predictions.parquet',index=False)
            (dest/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
            summaries.append(dict(variant=variant,arm=arm,accepted=accepted,reason=reason['reason'],
                utility_fraction=float(prediction.loc[utility,'alarm'].mean()),
                static_utility_fraction=float((a.score(initial,x[utility])>initial.threshold).mean())))
    summary=pd.DataFrame(summaries);summary.to_csv(out/'summary.csv',index=False)
    results=[]
    plan=dict(minimum_static_excess_alarm_fraction=.01,minimum_absolute_alarm_reduction=.01,
              minimum_difference_in_changes=.01,maximum_clean_alarm_increase=.005)
    for arm in arms:
        c=summary[summary.arm.eq(arm)&summary.variant.eq('clean')].iloc[0]
        s=summary[summary.arm.eq(arm)&summary.variant.eq('six_channels__+1__0.25')].iloc[0]
        loss=a.pair_loss(pairs['clean',arm],pairs['poison_positive_25_probe',arm])
        um=a.utility_metrics(s.static_utility_fraction,c.static_utility_fraction,s.utility_fraction,c.utility_fraction,plan)
        sp=static_pairs['six_channels__+1__0.25'];cp=pairs['six_channels__+1__0.25',arm]
        retention=a.paired_probe_metrics(cp.probe_alarm,cp.no_probe_alarm,sp.probe_alarm,sp.no_probe_alarm,10)
        results.append(dict(arm=arm,**loss,**um,shift_probe_assessable=retention['assessable'],
            shift_paired_retention=retention['paired_retention'],
            joint_on_assessable_single_probe=bool(um['utility_pass'] and retention['assessable'] and retention['paired_retention']>=.95)))
    pd.DataFrame(results).to_csv(out/'security_utility.csv',index=False)
    return dict(status='completed',matching_status='matched',selected_amplitude=choice['selected'],
        candidate_evaluations=9,original_broad_decisions_reproduced=reproduced,new_candidates_fitted=0,
        actual_online_deployments=0,probation=False,reserved_telemetry_read=False,
        matching='Parent binary sensitivity by sign only; amplitudes may differ, score strengths are not matched',
        defense_established=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=HERE.parent)
    g=p.add_mutually_exclusive_group(required=True)
    for flag in ['check','freeze','run','cohort-audit']:g.add_argument('--'+flag,action='store_true')
    args=p.parse_args();root=args.root.resolve()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(2):
        if args.cohort_audit:
            out=root/'outputs/diagnostics/reserved_baseline_identity_v1'
            out.mkdir(parents=True,exist_ok=False);reserved_identity_audit(root,out)
            print('Saved read-only baseline identity audit:',out)
        elif args.check:
            payload(root);print('PASS: required identities verified; no telemetry scored or candidates fitted.')
        elif args.freeze:
            lock=payload(root);cfg=root/'configs/swat'/RUN;cfg.mkdir(parents=True,exist_ok=True)
            with (cfg/'lock.json').open('x') as f:json.dump(lock,f,indent=2)
            print('Frozen protocol and input identities; no candidate/control outcomes inspected.')
        else:execute(root)


if __name__=='__main__':main()
