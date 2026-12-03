"""Apply the same frozen history controller to the documented broad mixed opponent."""
from unittest.mock import patch

from . import tt420_replication as series, tt423_state_history as learned
from .tt4_transfer_trial import _hash, _read, _write


def run():
    plan=series.seal()
    root=learned.ROOT/'mixed'
    root.mkdir(exist_ok=True,parents=True)
    actor=learned.Pupil()
    reference=series.ROOT/'base.json.gz'
    dest=root/'history.json.gz'
    if dest.exists() and any(r['tt386']['policy_sha256'] != actor.policy_hash for r in _read(dest)['rows']):
        raise ValueError('Cannot resume a changed learner')
    runner=series.original.old_study.direct_center.center.direct
    with (patch.object(series,'ROOT',root),series.assigned(plan),patch.object(series.MP,'play',runner.play(actor)),
          patch.object(series.MP,'DeepField',lambda *a,**kw:None),patch.object(series.G,'ContinuePlayer',runner.Checkpoint)):
        runner.benchmark.play(series.original.SOURCE,dest,'mixed')
    grades={}
    for tag,path in [('entry',reference),('history',dest)]:
        tape=series.L.h.finished(path,series.N)
        if tape['cards']!=plan['decks']['wide']['assessment'] or any(r['planner'] or r['searches'] or r['tt386']['candidate_rollouts'] or r['tt386']['runtime_training_only_observer'] for r in tape['rows']):
            raise ValueError('Changed opponent assignments or unexpected planner')
        grade=series.summary([series.ledger(c,r) for c,r in zip(tape['cards'],tape['rows'],strict=True)])
        grades[tag]={k:grade[k] for k in ('own','far','total','median','at_least_five')}
    _write(root/'comparison.json',dict(roles=grades,model=_hash(learned.MODEL),reference=_hash(reference),tape=_hash(dest)))
    print(grades)


if __name__=='__main__':
    run()
