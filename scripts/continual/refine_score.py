"""CL120. Reconstruct sample selection without using withheld heights."""
from pathlib import Path
import numpy as np
from .refine import ROOT,rank,_read,_write,digest


def load():
    files = {Path(__file__)}
    cpu = 0.
    batches = []
    for slot in range(4):
        path = ROOT/f'trial-{slot}.json'
        files.add(path)
        info = _read(path)
        assert all(digest(p)==h for p,h in info['pins'].items())
        cpu += info['cpu']
        with np.load(path.with_suffix('.npz')) as f:
            batches.append(dict(f))
    data = {k:np.concatenate([b[k] for b in batches]) for k in batches[0]}
    order = np.argsort(data['index'])
    assert len(set(data['index']))==18
    return {k:v[order] for k,v in data.items()},cpu,files


def compare(outcome,ids,k):
    a,b = outcome[:,k],outcome[:,1]
    return dict(gain=ids[b&~a].tolist(),loss=ids[a&~b].tolist(),kept=int((a&b).sum()))


def report():
    d,cpu,files = load()
    test,ids = d['test'],d['index']
    y = d['paid']
    np.testing.assert_array_equal(y[:,0,:13],y[:,1,:13])
    np.testing.assert_array_equal(d['z'][:,0,:13],d['z'][:,1,:13])
    for i,cases in enumerate(d['cost']):
        for role,cost in enumerate(cases):
            for r,k in enumerate(d['best'][i,role]):
                n = (r+1)*13
                assert k==rank(y[i,role,:n],cost[:n])[0]
            np.testing.assert_array_equal(test[i,role+1,[4,0,8]],y[i,role,k])
    selected = y[np.arange(len(ids))[:,None,None],np.arange(2)[None,:,None],d['best']]
    checks = dict(nominal=test[:,:,4],endpoints=test[:,:,[0,4,8]].all(2),reliable=test.all(2))
    panels = {}
    for name,m in [('all',ids>=0),('cl048',d['panel']==0),('cl064',d['panel']==1)]:
        panels[name] = {k:dict(counts=v[m].sum(0).tolist(),base=compare(v[m],ids[m],0),
                               random=compare(v[m],ids[m],2)) for k,v in checks.items()}
        panels[name].update(held=test[m][:,:,[1,2,3,5,6,7]].sum((0,2)).tolist(),
                            grid=test[m].sum((0,2)).tolist())
    def change(panel):
        n = panels[panel]['reliable']['counts']
        return n[1]-n[0]
    n = panels['all']['nominal']
    ok = change('all')>=4 and min(change('cl048'),change('cl064'))>0 and len(n['base']['gain'])>=2
    ok = ok and n['counts'][1]>=n['counts'][0]
    robust = panels['all']['reliable']['counts']
    return dict(advance=ok,adapted=robust[1]>=robust[2]+2,panels=panels,
                curve=dict(legal=selected[:,:,:,0].sum(0).tolist(),endpoints=selected.all(3).sum(0).tolist()),
                distinct=int(d['distinct'].sum()),calls=int(3*d['distinct'].sum()+test.shape[0]*18),
                cpu=cpu,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print({k:v for k,v in r.items() if k not in ('panels','pins')})
    for name,s in r['panels'].items():
        print(name,s)
