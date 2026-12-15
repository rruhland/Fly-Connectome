"""CL083. Compare practice labels without using the six inner shifts to choose."""
from pathlib import Path
import numpy as np
from .margin import W,FILES,SOURCES,ROOT,band,_read,_write,digest

ROLES = ('first','central','paired','paired_central')
HELD = [1,2,3,5,6,7]


def radius(a):
    return np.linalg.norm(np.cross(a[...,1:4]-a[...,4:7],a[...,7:10]),axis=-1)


def choose(index,rad,endpoint):
    out = []
    for i in np.unique(index):
        ix = np.flatnonzero(index==i)
        subset = ix[endpoint[ix]]
        if not len(subset):
            subset = ix
        out.append([ix[0],ix[rad[ix].argmin()],subset[0],subset[rad[subset].argmin()]])
    return np.array(out)


def evaluate(win,hit,fwd,rad,ix):
    paid = win[ix]
    fault = ~paid
    return dict(all_nine=int(paid.all(1).sum()),inner=int(paid[:,HELD].sum()),
                six=int(paid[:,HELD].all(1).sum()),nominal=len(ix),endpoint=int(paid[:,[0,8]].all(1).sum()),
                median_mm=float(1000*np.median(rad[ix])),miss=int((~hit[ix]).sum()),
                nonforward=int((hit[ix]&~fwd[ix]).sum()),forward_fault=int((fault&fwd[ix]).sum()))


def group(k):
    meta = _read(FILES[k].with_suffix('.json'))
    assert all(digest(p)==h for p,h in meta['pins'].items())
    with np.load(FILES[k]) as f,np.load(SOURCES[k]) as g:
        d = dict(f)
        np.testing.assert_array_equal(d['row'],np.flatnonzero(g['win']))
        np.testing.assert_array_equal(d['index'],g['index'][d['row']])
        np.testing.assert_array_equal(d['win'][:,[0,8]],g['stress'][d['row']])
        np.testing.assert_allclose(d['approach'][:,4],g['approach'][d['row']],atol=1.e-10,rtol=0.)
    win = d['win']
    hit = d['approach'][:,:,18]>0
    fwd = hit&(d['departure'][:,:,3]>0)
    assert win[:,4].all() and not (win&~fwd).any()
    rad = radius(d['approach'][:,4])
    choices = choose(d['index'],rad,win[:,[0,8]].all(1))
    scores = {name:evaluate(win,hit,fwd,rad,ids) for name,ids in zip(ROLES,choices.T,strict=True)}
    panels = _read(W.base.ROOT/'cases.json')['rows']
    n = sum(not r['low'] and (i>=61)==bool(k) for i,r in enumerate(panels))
    robust = win.all(1)
    rows = np.unique(d['index'])
    return dict(n=n,eligible=len(choices),winners=len(win),robust=int(robust.sum()),
                possible=len(np.unique(d['index'][robust])),scores=scores,ids=rows.tolist(),
                chosen=d['row'][choices].tolist(),cpu=meta['cpu'],trials=int(win.size))


def report():
    a,b = group(0),group(1)
    def diff(z,left,right,key='all_nine'):
        s = z['scores']
        return s[left][key]-s[right][key]
    primary = (diff(b,'central','first')>=4 and diff(a,'central','first')>=0
               and diff(b,'central','first','inner')>0)
    gains = [diff(z,'paired_central','paired') for z in (a,b)]
    paths = [p.with_suffix('.json') for p in FILES]+[Path(__file__)]
    return dict(roles=list(ROLES),cl034=a,cl035=b,central=primary,combined=min(gains)>=0 and sum(gains)>=3,
                cpu=a['cpu']+b['cpu'],trials=a['trials']+b['trials'],
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in paths})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['trials'],d['central'],d['combined'])
    for k in ('cl034','cl035'):
        print(k,{a:b for a,b in d[k].items() if a not in ('ids','chosen')})
