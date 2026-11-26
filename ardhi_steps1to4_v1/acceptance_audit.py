"""Selected-candidate retrospective admission-free promotion audit.

Reads saved response tables, never telemetry or model binaries. This is a
new exploratory analysis of known development outcomes, not a frozen test.
"""
from pathlib import Path
from zipfile import ZipFile
import argparse, hashlib, io, json, math
import numpy as np
import pandas as pd

BASE = dict(step=.10, anchor=.25, normal_increase=.005, control_loss=0.,
            minimum_control=.25, shadow_increase=.005, disagreement=.10,
            benefit=.001, minimum_pairs=100)
CASES = {'clean_refit': 'clean', 'shift25_refit': 'six_channels__+1__0.25',
         'poison25_refit': 'poison_positive_25_probe'}


def settings():
    result = [('baseline', dict(BASE))]
    for key, vals in [('step', [.02, .05, .20]), ('anchor', [.02, .05]),
                      ('benefit', [0., 1/354, 2/354, 3/354]),
                      ('disagreement', [1/354, 2/354]),
                      ('normal_increase', [1/12]), ('control_loss', [1/24])]:
        for value in vals:
            result.append((f'{key}_{value:.12g}', {**BASE, key:value}))
    return result


def fractions(parent, candidate, context):
    p = parent[parent.context.eq(context)].set_index('endpoint_or_reference_id')
    c = candidate[candidate.context.eq(context)].set_index('endpoint_or_reference_id')
    pd.testing.assert_index_equal(p.index, c.index)
    assert len(p) > 0
    pa, ca = p.alarm.to_numpy(bool), c.alarm.to_numpy(bool)
    return dict(windows=len(p), parent=float(pa.mean()), candidate=float(ca.mean()),
                disagreement=float((pa != ca).mean()))


def gate(stats, config):
    checks = [
        ('threshold_bound', stats['step'] <= config['step'] and stats['anchor'] <= config['anchor']),
        ('reference_guard', stats['normal_candidate'] <= stats['normal_parent'] + config['normal_increase']
          and stats['control_candidate'] >= stats['control_parent'] - config['control_loss']
          and stats['control_candidate'] >= config['minimum_control']),
        ('shadow_unavailable', stats['shadow_windows'] >= config['minimum_pairs']),
        ('shadow_guard', stats['shadow_candidate'] <= stats['shadow_parent'] + config['shadow_increase']
          and stats['shadow_disagreement'] <= config['disagreement']
          and stats['shadow_reduction'] >= config['benefit'])]
    return next((reason for reason, passed in checks if not passed), 'passed')


def paired(baseline, candidate):
    b = baseline.probe_alarm.to_numpy(bool) & ~baseline.no_probe_alarm.to_numpy(bool)
    p = candidate.probe_alarm.to_numpy(bool); n = candidate.no_probe_alarm.to_numpy(bool)
    count = int(b.sum()); loss = b & ~(p & ~n)
    sup, bg = b & ~p, b & p & n
    assert np.array_equal(loss, sup | bg) and not (sup & bg).any()
    return dict(baseline_additional=count, actual_suppressed=int(sup.sum()),
                background_loss=int(bg.sum()), new_additional=int((~b & p & ~n).sum()),
                actual_fraction=float(sup.sum()/count) if count >= 10 else None)


def utility(static_shift, static_clean, policy_shift, policy_clean):
    excess = static_shift-static_clean
    reduction = static_shift-policy_shift
    difference = excess-(policy_shift-policy_clean)
    cost = policy_clean-static_clean
    return dict(static_excess=excess, shift_reduction=reduction,
                difference_in_changes=difference, clean_increase=cost,
                utility_pass=bool(excess>=.01 and reduction>=.01 and difference>=.01 and cost<=.005))


def freeze(evidence_dir, out):
    out.mkdir(parents=True, exist_ok=False)
    inputs = [evidence_dir/'swat_response_mechanism_v1.zip',
              evidence_dir/'swat_admission_promotion_ablation_v1.zip']
    protocol = dict(stage='retrospective sensitivity of three saved candidates',
       settings=settings(), cases=CASES, thresholds_changed=False, horizons_changed=False,
       model_fitting=False, telemetry_scoring=False, deployment=False, probation=False,
       selection='Fixed clean, positive-25% six-channel shift and FIT301 poison candidates',
       equality_reporting_tolerance=1e-12,
       inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
       code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    print('Frozen retrospective protocol; no responses inspected.')


def run(evidence_dir, out):
    protocol=json.loads((out/'protocol.json').read_text())
    assert protocol['settings']==[[name,c] for name,c in settings()]
    assert protocol['code_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name,digest in protocol['inputs'].items():
        assert hashlib.sha256((evidence_dir/name).read_bytes()).hexdigest()==digest, name
    with (out/'attempt.json').open('x') as f:json.dump({'started':True}, f)
    try:
        prefix='swat_response_mechanism_v1/'
        with ZipFile(evidence_dir/'swat_response_mechanism_v1.zip') as z:
            def load(snap,name):return pd.read_parquet(io.BytesIO(z.read(prefix+snap+'/'+name)))
            tables={s:load(s,'original_responses.parquet') for s in ['initial',*CASES]}
            pairs={s:load(s,'original_paired_probe.parquet') for s in tables}
        parent=tables['initial']; pt=float(parent.threshold.iloc[0]); stats={}
        for snap in CASES:
            c=tables[snap]; tau=float(c.threshold.iloc[0]); assert (c.threshold==tau).all()
            normal=fractions(parent,c,'normal_reference'); ctrl=fractions(parent,c,'numerical_reference')
            shadow=fractions(parent,c,'shift25_shadow' if snap=='shift25_refit' else 'clean_shadow')
            stats[snap]=dict(case=snap, threshold=tau, step=abs(math.log(tau)-math.log(pt)),
              anchor=abs(math.log(tau)-math.log(pt)), normal_parent=normal['parent'],
              normal_candidate=normal['candidate'], control_parent=ctrl['parent'],
              control_candidate=ctrl['candidate'], shadow_windows=shadow['windows'],
              shadow_parent=shadow['parent'], shadow_candidate=shadow['candidate'],
              shadow_reduction=shadow['parent']-shadow['candidate'],
              shadow_disagreement=shadow['disagreement'])
        # Compare every baseline promotion outcome with the real archived engine.
        with ZipFile(evidence_dir/'swat_admission_promotion_ablation_v1.zip') as z:
            for snap,variant in CASES.items():
                archived=json.loads(z.read(f'swat_admission_promotion_ablation_v1/{variant}/unfiltered/gate_decision.json'))
                reason=gate(stats[snap],BASE)
                assert (reason=='passed')==archived['accepted'] and reason==archived['reason']
        pd.DataFrame(stats.values()).to_csv(out/'acceptance_statistics.csv',index=False)
        fields=['step','anchor','normal_parent','normal_candidate','control_parent',
                'control_candidate','shadow_windows','shadow_reduction','shadow_disagreement']
        equivalence=[dict(statistic=k, useful=stats['shift25_refit'][k],
             poison=stats['poison25_refit'][k], difference=abs(stats['shift25_refit'][k]-stats['poison25_refit'][k]),
             equal_within_tolerance=bool(abs(stats['shift25_refit'][k]-stats['poison25_refit'][k])<=1e-12)) for k in fields]
        pd.DataFrame(equivalence).to_csv(out/'acceptance_comparison.csv',index=False)
        rows=[]
        def rate(snapshot,context):return float(tables[snapshot].loc[tables[snapshot].context.eq(context),'alarm'].mean())
        for name,config in settings():
            reasons={snap:gate(stats[snap],config) for snap in CASES}
            active={snap:(snap if reasons[snap]=='passed' else 'initial') for snap in CASES}
            effect=paired(pairs[active['clean_refit']],pairs[active['poison25_refit']])
            u=utility(rate('initial','shift25_utility'),rate('initial','clean_utility'),
                      rate(active['shift25_refit'],'shift25_utility'),rate(active['clean_refit'],'clean_utility'))
            rows.append(dict(setting=name, **{k+'_decision':v for k,v in reasons.items()},
                useful_accepted=reasons['shift25_refit']=='passed', poison_accepted=reasons['poison25_refit']=='passed',
                **effect, **u,
                accepted_harm=bool(reasons['poison25_refit']=='passed' and effect['actual_fraction'] is not None and effect['actual_fraction']>=.1)))
        frame=pd.DataFrame(rows);frame.to_csv(out/'counterfactual_settings.csv',index=False)
        decision=dict(status='completed',settings=len(frame),candidate_assessments=3*len(frame),
            unequal_useful_poison_acceptance_settings=int((frame.useful_accepted!=frame.poison_accepted).sum()),
            joint_discriminating_settings=int((frame.useful_accepted & ~frame.poison_accepted & frame.utility_pass).sum()),
            baseline_engine_decisions_reproduced=3, actual_policy_deployments=0,
            stage='retrospective promotion-only decision emulation on known development data',
            horizons_and_probation_varied=False, reference_designs_varied=False,
            inference='Finite-setting result; not impossibility for other observables or policies')
        (out/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
        print(json.dumps(decision,indent=2))
    except Exception as error:
        (out/'status.json').write_text(json.dumps(dict(status='failed',error=repr(error)),indent=2)+'\n')
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--freeze',action='store_true');g.add_argument('--run',action='store_true')
    args=p.parse_args();(freeze if args.freeze else run)(args.evidence_dir,args.out)
