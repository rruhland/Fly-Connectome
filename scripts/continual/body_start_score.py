"""CL228. Compare alternative starting states at the same arrivals."""
from pathlib import Path
from time import process_time
import numpy as np
from . import body_start as job
from .body_start import ROOT,ROLES,digest,_read,_write


def load(files):
    parts,cpu = [],0.
    for slot in range(4):
        f = ROOT/f'trial-{slot}.npz'
        meta = f.with_suffix('.json')
        files.update([f,meta])
        log = _read(meta)
        assert all(digest(k)==v for k,v in log['pins'].items())
        with np.load(f) as z:
            parts.append(dict(z))
        cpu += log['cpu']
    z = {k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
    order = np.lexsort(z['index'].T[::-1])
    z = {k:v[order] for k,v in z.items()}
    base,_ = job.prior.load(files)
    mask = base['index'][:,2]>1
    np.testing.assert_array_equal(z['index'],base['index'][mask])
    np.testing.assert_array_equal(z['outcome'][:,0],base['outcome'][mask,:4])
    np.testing.assert_array_equal(z['approach'][:,0],base['approach'][mask,:4])
    assert np.all(z['ids'][:,1]!=z['ids'][:,2]) and len(np.unique(z['ids'][:,3]))==1
    return z,cpu


def score(y,hit):
    base = y[:,0,:,0]
    def compare(mask,support):
        return dict(count=int(mask.sum()),add=int((mask&~support).sum()),loss=int((~mask&support).sum()))
    def stats(a,h):
        return dict(first=compare(a[:,0,0],base[:,0]),
            legal=compare(a[:,:,0].any(1),base.any(1)),hit=int(h.any(1).sum()),
            stable=compare(a.all(2).any(1),y[:,0].all(2).any(1)),successes=int(a[:,:,0].sum()))
    result = {k:stats(y[:,j],hit[:,j]) for j,k in enumerate(ROLES)}
    result['oracle'] = stats(y.reshape(len(y),-1,3),hit.reshape(len(y),-1))
    return result


def report():
    start = process_time()
    files = {Path(__file__),Path(job.__file__),ROOT/'PROTOCOL.md'}
    z,cpu = load(files)
    results = []
    for panel in (0,1):
        ids = z['index'][:,0]//16==panel
        y = z['outcome'][ids]
        groups = score(y,z['approach'][ids,...,18]==1)
        results.append(dict(n=len(y),roles=groups,invalid=int((~z['valid'][ids]).sum())))
    def passes(g):
        return (g['source']['legal']['count']>=g['original']['legal']['count']+2 and
                all(g['source']['legal']['count']>g[k]['legal']['count'] for k in ('unrelated','medoid')))
    gains = sum(p['roles']['source']['stable']['count']-p['roles']['original']['stable']['count'] for p in results)
    n = len(z['index'])
    branches = n*6+2*z['outcome'][:,0,1:,0].sum()+3*z['valid'][:,1:].sum()
    return dict(panels=results,passed=gains>0 and all(passes(p['roles']) for p in results),
        branches=int(branches),cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    output = report()
    _write(ROOT/'results.json',output)
    print(output['branches'],output['cpu'],output['passed'])
    for p in output['panels']:
        print(p['n'],p['invalid'])
        for k,v in p['roles'].items():
            print(k,v['hit'],v['successes'],[list(v[s].values()) for s in ('first','legal','stable')])
