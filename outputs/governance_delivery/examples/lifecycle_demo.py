"""Toy lifecycle only. Run from package root: python -m examples.lifecycle_demo."""
from dataclasses import replace
from pathlib import Path
from adaptation_governance import Admission, Config, Governance, Observation, Reference, Snapshot


def score(snapshot, x):
    return abs(x[0]-float(snapshot.artifact.decode()))


def run(rollback):
    config=replace(Config(),history_ticks=100,training_guard_ticks=1,
                   min_training_windows=2,max_training_windows=10,
                   shadow_ticks=4,probation_ticks=4,min_shadow_windows=3,
                   min_probation_windows=3,cooldown_ticks=0,
                   max_shadow_disagreement=1.,max_probation_disagreement=1.,
                   min_shadow_alarm_reduction=.1)
    g=Governance(Snapshot(b'0',1.),score,
                 (Reference((0.,),False),Reference((2.,),True)),config)
    for t in range(4):g.observe(Observation(str(t),t,t,(0.,)),Admission('admit'))
    # This stub replaces a fitted model with one centred at .5.
    g.propose(lambda parent,records:Snapshot(b'.5',1.))
    for t in range(4,8):g.observe(Observation(str(t),t,t,(1.2,)),Admission('admit'))
    for t in range(8,12):
        value=-.7 if rollback else 0.
        g.observe(Observation(str(t),t,t,(value,)),Admission('admit'))
    g.export(Path('demo_outputs')/('rollback' if rollback else 'probation_success'))
    transitions=[e['event'] for e in g.events if e['event'] not in
                 ('prediction','admission','training_started','initialized')]
    print(('ROLLBACK' if rollback else 'SUCCESS')+': '+' -> '.join(transitions))
    return g

if __name__=='__main__':
    run(False)
    run(True)
    print('Toy demonstrations only; no WADI or security effectiveness evaluated.')
