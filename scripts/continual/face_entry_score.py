"""CL084. Independent native grading of the public estimates."""
from pathlib import Path
import numpy as np
from . import margin_score
from .face_entry import b,ROOT,ROLES,DATA,_read,_write,digest


def errors(x):
    if not len(x):
        return None
    return dict(median=float(np.median(np.abs(x))),p90=float(np.percentile(np.abs(x),90)),
                signed=float(np.median(x)))


def report():
    meta = _read(ROOT/'checks.json')
    assert all(digest(k)==h for k,h in meta['pins'].items())
    src = b.ROOT/'checks.json'
    assert all(digest(k)==h for k,h in _read(src)['pins'].items())
    with np.load(DATA) as f,np.load(b.DATA) as g:
        np.testing.assert_array_equal(f['index'],g['index'])
        panel = f['index'][:,0]
        values = f['readout']
        approach,exit,win = g['approach'][:,0],g['departure'][:,0],g['win'][:,0]
    hit = approach[:,18]>0
    native = margin_score.radius(approach)
    seen = np.isfinite(values).all(2)
    groups = {}
    for label,mask in [('all',panel>=0),('cl048',panel==0),('cl064',panel==1),('legal',win),('fault',~win)]:
        rows = {}
        for j,name in enumerate(ROLES):
            valid = mask&hit&seen[:,j]
            actual = valid&(exit[:,1]>0)
            common = valid&seen[:,2]
            dt = values[:,j,0]-60*approach[:,0]
            gap = 1000*(values[:,j,1]-native)
            rows[name] = dict(n=int(valid.sum()),false=int((mask&~hit&seen[:,j]).sum()),
                              physical_n=int(actual.sum()),projected=errors(gap[valid]),ticks=errors(dt[valid]),
                              physical=errors(1000*(values[actual,j,1]-exit[actual,8])),
                              common=errors(gap[common]))
        groups[label] = dict(hits=int((mask&hit).sum()),misses=int((mask&~hit).sum()),methods=rows)
    def pass_archive(g):
        r = g['methods']
        e = r['entry']
        return e['n']>=.8*g['hits'] and e['projected']['median']<min(12.,r['closest']['common']['median'])
    advance = (all(pass_archive(groups[key]) for key in ('cl048','cl064'))
               and groups['all']['methods']['entry']['false']<=2)
    files = (ROOT/'checks.json',Path(__file__),src,b.DATA,Path(margin_score.__file__))
    return dict(groups=groups,advance=advance,cpu=meta['cpu'],
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['advance'],d['cpu'])
    for name,g in d['groups'].items():
        print(name,g['hits'],g['misses'])
        for role,r in g['methods'].items():
            print(role,r['n'],r['false'],*[round(r[k]['median'],2) if r[k] else '-' for k in
                                         ('projected','common','physical','ticks')])
