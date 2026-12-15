"""CL199. Reconstruct public actions and count paired outcomes."""
from pathlib import Path
import sys
import numpy as np
from . import far_preparation as trial
from .far_preparation import ROOT,ROLES,guard,_read,_write,digest


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1730_approach_history as opt
    files = {Path(__file__),Path(trial.__file__),Path(opt.__file__)}
    rows = []
    cpu = 0.
    for i in range(4):
        dest = ROOT/f'trial-{i}.npz'
        meta = dest.with_suffix('.json')
        files.update([dest,meta])
        log = _read(meta)
        assert all(digest(k)==v for k,v in log['pins'].items())
        cpu += log['cpu']
        with np.load(dest) as f:
            rows.append(dict(f))
    limits = rows[0]['limits']
    assert all(np.array_equal(r['limits'],limits) for r in rows)
    order = np.argsort(np.concatenate([r['index'] for r in rows]))
    z = {k:np.concatenate([r[k] for r in rows])[order] for k in rows[0] if k!='limits'}
    np.testing.assert_array_equal(z['index'],np.arange(40))
    ids = []
    for i,(group,r,other) in enumerate(trial.cases(files)):
        assert z['roster'][i]==group and z['win'][i,0,0]==r['paid']
        p = _read(Path(r['path']))['points'][r['point']]
        k = r['k']
        out,normal = guard.detect(p['windows'][k-1]['anticipation'],p['credit'][k-1]['t'])
        assert out==r['early'] and normal==r['normal']
        start,f = out
        w = p['windows'][k]
        limit = w['t']-start
        assert z['length'][i]==limit
        x = next(x for j,x,*_ in p['windows'][k-1]['anticipation'] if j==normal)
        prep,goal = trial.prepare(z['ref'][i],limits,np.asarray(p['actions'][start:w['t']])[:,:5],
                                  normal-start,f,opt.flight(x),other)
        np.testing.assert_array_equal(goal,z['goal'][i])
        np.testing.assert_array_equal(prep,z['u'][i,:,:limit])
        np.testing.assert_allclose(z['state'][i,0,:5],w['ticks'][0]['q'][:5],atol=1.e-9,rtol=0.)
        g = opt.flight(w['ticks'][0]['x'])
        x6 = w['ticks'][6]['x']
        update = opt.flight(x6) if x6 is not None and x6[4]<-.85 else None
        for j in range(1,4):
            expected = trial.swing(g,update,z['state'][i,j,5:],limits)
            np.testing.assert_array_equal(expected,z['u'][i,j,limit:limit+32])
        ids.append([r['launch'],r['k']])
    panels = []
    meta = _read(guard.ROOT/'results.json')
    for i,group in enumerate(meta['results'][:2]):
        take = z['roster']==i
        ids_here = np.array(ids)[take]
        wins = z['win'][take]
        contacts = z['approach'][take,:,18]==1
        error = np.max(abs(z['state'][take,:,:5]-z['goal'][take,None]),axis=-1)
        n = wins[:,:,0]
        stable = wins.all(2)
        def compare(v,b):
            return dict(total=int(v.sum()),gain=ids_here[v&~b].tolist(),loss=ids_here[~v&b].tolist())
        scores = {}
        for j,k in enumerate(ROLES):
            a = n[:,j]
            scores[k] = dict(hit=int(contacts[:,j].sum()),nominal=compare(a,n[:,0]),
                         stable=compare(stable[:,j],stable[:,0]),vs_late=compare(a,n[:,1]),
                         error=float(np.median(error[:,j])),all_earned=int(group['all']['win']+a.sum()-n[:,0].sum()))
        passed = (n[:,2].sum()>=n[:,1].sum()+2 and n[:,2].sum()>n[:,3].sum() and
                  stable[:,2].sum()>=stable[:,1].sum() and n[:,2].sum()>n[:,0].sum() and
                  len(scores['early']['nominal']['loss'])<=1)
        panels.append(dict(passed=bool(passed),earned=group['all']['n'],tested=int(take.sum()),scores=scores))
    return dict(passed=all(p['passed'] for p in panels),panels=panels,cpu=cpu,calls=int(z['win'].size),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['passed'],r['calls'])
    for p in r['panels']:
        for k,v in p['scores'].items():
            print(k,v['hit'],v['nominal'],v['stable']['total'],round(v['error'],3))
