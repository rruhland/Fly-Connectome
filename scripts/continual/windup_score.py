"""CL109. Reconstruct memory causally, then score the action it issued."""
from pathlib import Path
import numpy as np
from . import windup as job
from .windup import ROLES,ROOT,_read,_write,digest

PANELS = ('ordinary','prepared','warm')


def verify(d,memory):
    for i,x in enumerate(d['x']):
        np.testing.assert_array_equal(d['counts'][i],memory.n)
        goal = memory.predict(x,d['raw'][i],d['fold'][i],d['limits'])
        np.testing.assert_allclose(goal,d['pred'][i],rtol=0.,atol=1.e-12)
        np.testing.assert_allclose(goal[1],d['raw'][i],rtol=0.,atol=1.e-12)
        memory.observe(x,(d['truth'][i]-d['raw'][i])*d['fold'][i],d['survived'][i,:,4],False)
    for k in ('a','b','n'):
        np.testing.assert_array_equal(d[k],getattr(memory,k))


def compare(a,b):
    return dict(gained=np.flatnonzero(b&~a).tolist(),lost=np.flatnonzero(a&~b).tolist(),
                net=int(b.sum())-int(a.sum()))


def grade(d):
    all_nine = d['survived'].all(2)
    legal = d['survived'][:,:,4]
    assert not (legal&~d['touch']).any()
    metric = {}
    for i,role in enumerate(ROLES):
        e = np.mean(abs(d['pred'][:,i]-d['truth']),axis=1)
        metric[role] = dict(legal=int(legal[:,i].sum()),nine=int(all_nine[:,i].sum()),
            touch=int(d['touch'][:,i].sum()),first=int(legal[0,i]),first5=int(legal[:5,i].sum()),
            mae=None if not i else float(e.mean()),early_mae=None if not i else float(e[:5].mean()),
            changed=int(np.count_nonzero((abs(d['u'][:,i]-d['u'][:,0])>1.e-8).any((1,2)))),
            compared_to_ordinary=compare(legal[:,0],legal[:,i]),nine_vs_ordinary=compare(all_nine[:,0],all_nine[:,i]),
            nine_to_carry=compare(all_nine[:,i],all_nine[:,3]),
            different_from_carry=int(np.count_nonzero((abs(d['u'][:,i]-d['u'][:,3])>1.e-8).any((1,2)))))
    return dict(n=len(legal),metrics=metric,lead=np.percentile(d['lead'],[0,50,100]).tolist(),
                ever=int(legal.any(1).sum()),ever_nine=int(all_nine.any(1).sum()),
                calls=int(d['tested'].sum()+2*legal.size))


def report():
    import sys
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2054_live_policy as F
    cpu = 0.
    files = {Path(__file__),Path(job.__file__),F.BANK}
    panels,ids = {},[]
    with np.load(F.BANK) as f:
        bank = dict(f)
    for panel,name in enumerate(PANELS):
        rows = []
        for slot in range(4):
            path = ROOT/f'trial-{panel}-{slot}.json'
            files.add(path)
            m = _read(path)
            assert all(digest(k)==v for k,v in m['pins'].items())
            cpu += m['cpu']
            with np.load(path.with_suffix('.npz')) as f:
                d = dict(f)
            if slot==0:
                memory,prior = job.learn(F,bank,d['limits'],files)
            assert prior==m['prior'] and set(prior).isdisjoint(d['launch'])
            verify(d,memory)
            rows.append(d)
        z = {k:np.concatenate([v[k] for v in rows]) for k in rows[0] if k not in ('a','b','n','limits')}
        panels[name] = grade(z)
        ids.append(z['launch'])
    assert len(ids[0])==13 and len(ids[2])==22
    np.testing.assert_array_equal(ids[0],ids[1])
    assert set(ids[0]).isdisjoint(ids[2])
    main = [panels[k]['metrics'] for k in ('ordinary','warm')]
    def advantage(role):
        return sum(m['carry']['nine']-m[role]['nine'] for m in main)
    advance = advantage('ordinary')>=2 and all(m['carry']['legal']>=m['ordinary']['legal'] for m in main)
    update = advantage('frozen')>=2 and min(advantage('wins'),advantage('faults'))>=1
    return dict(panels=panels,advance=advance,update=update,net={k:advantage(k) for k in ROLES},
                cpu=cpu,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['net'],d['advance'],d['update'],d['cpu'])
    for name,p in d['panels'].items():
        print(name,p['n'],p['ever_nine'],p['lead'],p['calls'])
        for role,x in p['metrics'].items():
            print(role,x['touch'],x['legal'],x['nine'],x['first'],x['first5'],round(x['mae'] or 0.,5),x['nine_vs_ordinary'])
