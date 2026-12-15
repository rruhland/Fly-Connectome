"""CL154. Separate opportunity from the ability to select from a camera cue."""
from pathlib import Path
import numpy as np
from . import stroke_choices as job
from .stroke_choices import ROOT,OPTIONS,_read,_write,digest


def load():
    files = {Path(__file__),Path(job.__file__)}
    cpu,rows = 0.,[]
    for slot in range(4):
        path = ROOT/f'trial-{slot}.npz'
        meta = path.with_suffix('.json')
        files.update([path,meta])
        z = _read(meta)
        assert all(digest(k)==v for k,v in z['pins'].items())
        with np.load(path) as f:
            rows.append(dict(f))
        cpu += z['cpu']
    d = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    order = np.argsort(d['index'])
    d = {k:v[order] for k,v in d.items()}
    assert len(np.unique(d['index']))==103
    assert set(d['launch'][d['group']==0]).isdisjoint(d['launch'][d['group']==1])
    with np.load(job.arc.ROOT/'motions.npz') as prior:
        np.testing.assert_array_equal(d['index'],prior['index'])
        for k in ('outcome','approach'):
            np.testing.assert_array_equal(d[k][:,0],prior[k][:,0])
            np.testing.assert_array_equal(d[k][np.arange(103),d['fixed']],prior[k][:,4])
    return d,cpu,files


def compare(y,fixed,ids):
    n = len(y)
    i = np.arange(n)
    b = y[:,0]
    ref = y[i,fixed]
    matrix = y.reshape(n,3,3)
    together = matrix[:,np.arange(3),np.arange(3)].any(1)
    later = matrix[i,fixed//3].any(1)
    up = y.any(1)
    def gains(r):
        return dict(gained=(y&~r[:,None]).sum(0).tolist(),lost=(~y&r[:,None]).sum(0).tolist())
    vs = gains(ref)
    return dict(stock=int(b.sum()),fixed=int(ref.sum()),paired=int(together.sum()),later=int(later.sum()),
                full=int(up.sum()),extra=ids[up&~ref].tolist(),actions=y.sum(0).tolist(),
                by_preparation=matrix.any(2).sum(0).tolist(),vs_stock=gains(b),vs_fixed=vs,
                conflicts=all(g==0 or l>0 for g,l in zip(vs['gained'],vs['lost'])))


def group(d,ix):
    y = d['outcome'][ix]
    hit = d['approach'][ix,:,18]==1.
    args = (d['fixed'][ix],d['index'][ix])
    return dict(n=len(hit),launches=len(set(d['launch'][ix].tolist())),
                contact=compare(hit,*args),legal=compare(y[:,:,0],*args),stable=compare(y.all(2),*args))


def report():
    d,cpu,files = load()
    panels = []
    for k in (0,1):
        ix = d['group']==k
        first = d['leg']==1
        miss = d['approach'][:,0,18]==0
        panel = {name:group(d,v) for name,v in dict(all=ix,first=ix&first,later=ix&~first,
                       miss=ix&miss,touch=ix&~miss).items()}
        a = panel['all']
        panel['passed'] = len(a['legal']['extra'])>=3 and len(a['stable']['extra'])>=2 and a['legal']['conflicts']
        panels.append(panel)
    return dict(cpu=cpu,panels=panels,passed=all(p['passed'] for p in panels),options=list(OPTIONS),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['cpu'],out['passed'])
    for p in out['panels']:
        print('roster',p['all']['launches'],p['passed'])
        for k in ('contact','legal','stable'):
            print(k,p['all'][k])
