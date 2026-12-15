"""CL287. Compare an inferred angle map with local and designed controls."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import action_credit_score as old, angle_relation as model
from .action_credit_score import learner,trial,edge,digest,_read,_write

ROOT = Path('artifacts/cl287_angle_relation')
SLOTS = dict(learner.SLOTS,neutral=(0,))
ROLES = ('online','freeze','original','frozen','wins','faults','wins_all','faults_all',
         'cold','global','shuffle','reset')


def report():
    start = process_time()
    path = trial.ROOT/'results.json'
    files = {path,Path(__file__),ROOT/'PROTOCOL.md'}
    files.update(Path(v.__file__) for v in (old,old.old,model,learner,trial,edge.job))
    d = _read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    states = []
    for slot in range(3):
        source = trial.ROOT/f'slot-{slot}.json'
        files.add(source)
        states.append(_read(source)['rows'])
    practice,_,y,f,_,_,ids,_,_,a,_,c = edge.load(files)
    index = {v:i for i,v in enumerate(ids)}
    records = [r for r in d['records'] if r['mode'] in trial.ORDERS[:2]]
    scores = {}
    for name,slots in SLOTS.items():
        roles = ROLES+('designed',) if 0 in slots else ROLES
        priors = {k:(learner.Wrist(practice,k) if k in ('original','frozen')
                     else model.Relation(practice,k,edge.job.STEP)) for k in roles}
        for w in priors.values():
            w.calibrate(a,f,y,slots)
        # Reset restores the post-practice belief before every query, equivalent to freezing.
        with patch.object(learner,'ROLES',roles),patch.object(learner,'SLOTS',SLOTS):
            scores[name] = old.replay(priors,name,records,states,c,index)
    transfer = []
    acquire = []
    for name,s in scores.items():
        g = s['combined']['scores']
        assert g['reset']==g['freeze']
        if name.startswith('missing'):
            transfer.append(g['online']['legal']>=g['frozen']['legal'] and
                            g['online']['agree']>g['frozen']['agree'])
        if name in ('blank','neutral'):
            acquire.append(all(p['scores']['online']['legal']>p['scores']['freeze']['legal']
                               for p in s['groups']) and g['freeze']['margin']>0)
    return dict(passed=all(transfer) and any(acquire),transfer=transfer,acquire=acquire,
                scores=scores,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['passed'],d['transfer'],d['acquire'],d['cpu'])
    for name,s in d['scores'].items():
        print(name)
        for k,v in s['combined']['scores'].items():
            print(k,[g['scores'][k]['legal'] for g in s['groups']],
                  [v[z] for z in ('legal','five','first','revisit','agree','saved','lost','margin')],
                  s['introduction']['scores'][k].get('legal',0))
