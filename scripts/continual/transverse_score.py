"""CL381. Reconstruct each branch from encoder and nominal reference history."""
from pathlib import Path
import numpy as np
from . import transverse_trials as job,local_effects_score as prior
from .transverse_trials import ROOT,GAINS,ROLES,center,skill,_read,_write,digest


def measure(rows):
    scores = {role:prior.stats(rows,i) for i,role in enumerate(ROLES)}
    baseline = scores['center']
    for v in scores.values():
        del v['short']
        v['passes'] = (v['stable']>baseline['stable'] and v['displaced']<=2 and
             all(a>b for a,b in zip(v['groups'],baseline['groups'],strict=True)))
    saved = [[r['panel'],r['id'],r['leg']] for r in rows if not r['outcomes'][0]['side']
             and any(x['stable'] for x in r['outcomes'][1:])]
    return dict(scores=scores,saved=saved,learn=len(saved)>=4 and len({r[0] for r in saved})==2)


def report():
    files = {Path(__file__),Path(prior.__file__),Path(job.__file__)}
    limits = job.job.motor.Motor(False).limits[:,:5]
    rows = []
    cpu = 0.
    checked = trials = 0
    changed = []
    for slot in range(4):
        def load(folder):
            path = folder/f'case-{slot}.json.gz'
            files.add(path)
            d = _read(path)
            assert all(digest(k)==v for k,v in d['pins'].items())
            return d
        d,b = load(ROOT),load(center.ROOT)
        cpu += d['cpu']
        for r,ref,(s,p,t,j,req,h) in zip(d['rows'],b['rows'],job.job.source.cases(slot,files),strict=True):
            assert (r['id'],r['leg'],r['sign'])==(p['card']['id'],j,req['sign'])
            assert r['outcomes'][0]==ref['outcomes'][-1]
            nominal = np.array(ref['u'][-1])
            y = np.array(r['awards'])
            assert np.array_equal(y[:,0],[bool(v['side']) for v in r['outcomes']])
            assert np.array_equal(y.all(1),[v['stable'] for v in r['outcomes']])
            order = np.r_[GAINS,GAINS[y[:,0]],GAINS[y[:,0]]]
            for k,(log,gain) in enumerate(zip(r['logs'],order,strict=True)):
                assert log['gain']==gain
                q = np.array(log['q'])
                np.testing.assert_allclose(q[0],np.array(h['q'])[:5],atol=1.e-12)
                actions = skill.replay(limits,s['ref'],nominal,q,gain)
                np.testing.assert_allclose(actions,log['u'],rtol=0.,atol=1.e-10)
                assert abs(actions).max()<=.80000000001
                if k==1:
                    changed.append(int(np.sum(np.any(abs(actions-nominal[:len(actions)])>1.e-8,axis=1))))
                checked += len(actions)
                trials += 1
            rows.append(r)
    assert len(rows)==70
    return dict(**measure(rows),cpu=cpu,checked=checked,trials=trials,changed=changed,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,v in d['scores'].items():
        print(k,v['hit'],v['legal'],v['groups'],v['stable'],v['saved'],v['displaced'],v['passes'])
    print(d['learn'],d['saved'],d['cpu'],d['trials'],d['checked'],np.median(d['changed']))
