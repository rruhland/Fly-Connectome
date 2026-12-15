"""CL079. Contrast prediction error, contact and net wins on held-apart games."""
from pathlib import Path
import numpy as np
from .face_trials import b,ROOT,ROLES,DATA,_read,_write,digest


def paired(mask,x):
    return dict(count=x[mask].sum(0).tolist(),
                gained=[np.flatnonzero(mask&y&~x[:,0]).tolist() for y in x.T],
                lost=[np.flatnonzero(mask&~y&x[:,0]).tolist() for y in x.T])


def report():
    meta = _read(ROOT/'checks.json')
    assert all(digest(k)==v for k,v in meta['pins'].items())
    with np.load(DATA) as f,np.load(b.DATA) as g:
        d,old = dict(f),dict(g)
    h = d['active']
    assert len(h)==41 and h.sum()==18
    np.testing.assert_array_equal(h,old['forecast'][:,1]>1.04)
    assert set(d['launch']).isdisjoint(old['launch'])
    legal = d['win']
    stable = d['stress'].all(2)
    approach = d['approach']
    hit = approach[:,:,18]>0
    forward = hit&(d['exit'][:,:,3]>0)
    assert not (stable&~legal).any() and not (legal&~forward).any()
    np.testing.assert_array_equal(old['win'][:,0],legal[:,0])
    np.testing.assert_array_equal(old['stress'][:,0],d['stress'][:,0])
    for y in (hit,forward,legal,stable):
        assert (y[~h]==y[~h,:1]).all()
    panel = old['index'][:,0]
    offset = abs(approach[:,:,1:4]-approach[:,:,4:7])*1000
    masks = dict(all=panel>=0,higher=h,cl048=h&(panel==0),cl064=h&(panel==1),
                 shallow=-old['bounce'][:,1]<1.10)
    groups = {k:dict(n=int(m.sum()),contact=paired(m,hit),forward=paired(m,forward),
                     legal=paired(m,legal),stable=paired(m,stable),
                     lateral_mm=np.nanmedian(offset[m,:,0],axis=0).tolist(),
                     height_mm=np.nanmedian(offset[m,:,2],axis=0).tolist()) for k,m in masks.items()}
    r = groups['all']
    s = r['stable']
    advance = bool(s['count'][2]>=max(s['count'][0]+3,s['count'][1]+2)
                   and len(s['lost'][2])<=1 and len(r['legal']['lost'][2])<=1
                   and all(groups[k]['stable']['gained'][2] for k in ('cl048','cl064')))
    trials = int(legal[h].size+2*legal[h].sum()+(~h).sum()+2*legal[~h,0].sum())
    return dict(roles=list(ROLES),practice=len(d['launch']),launches=len(set(d['launch'])),
                median_errors=np.median(d['errors'],axis=0).tolist(),groups=groups,advance=advance,
                trials=trials,cpu=meta['cpu'],
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in (ROOT/'checks.json',Path(__file__))})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['roles'],d['practice'],d['launches'],d['median_errors'],d['trials'],d['cpu'],d['advance'])
    for k,r in d['groups'].items():
        print(k,r['n'],*[r[z]['count'] for z in ('contact','forward','legal','stable')])
    print(d['groups']['higher'])
