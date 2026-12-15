"""CL065. Count paired gains and losses without conflating trajectory groups."""
from pathlib import Path
import numpy as np
from . import support as b
from .live_score import _read,_write,digest


def decision(panel):
    eligible = []
    for j,name in enumerate(b.ROLES[1:],1):
        if all(p['all']['stable'][j]>=p['all']['stable'][0]+2 and
               p['all']['win'][j]>=p['all']['win'][0] and
               len(p['deep']['lost'][j])<=.20*p['deep']['stable'][0] for p in panel.values()):
            eligible.append(name)
    return eligible


def report():
    meta = _read(b.ROOT/'checks.json')
    assert all(digest(k)==v for k,v in meta['pins'].items())
    with np.load(b.DATA) as f:
        d = dict(f)
    idx = d['index'][:,0]
    assert len(idx)+len(meta['violations'])==41
    np.testing.assert_allclose(meta['shifts'],b.SHIFTS)
    deep = -d['bounce'][:,1]>=1.10
    x,h,_,_,speed,_ = d['forecast'].T
    high,wide = h>1.04,abs(x)>.18
    stable = d['stress'].all(-1)
    win = d['win']
    hit = d['approach'][:,:,18]>0
    forward = hit&(d['departure'][:,:,3]>0)
    assert not (stable&~win).any() and not (win&~forward).any()
    post = d['approach'][:,:,0]-d['relative'][:,None]
    def stats(mask):
        def quant(z):
            return np.round(np.nanpercentile(z[mask],[10,50,90],axis=0),4).tolist() if mask.any() else []
        return dict(n=int(mask.sum()),missing=(~np.isfinite(post[mask])).sum(0).tolist(),height=quant(h),pace=quant(-speed),after_bounce_ms=quant(1000*post),
            wide=int((mask&wide).sum()),high=int((mask&high).sum()),
            **{k:v[mask].sum(0).tolist() for k,v in zip(('hit','forward','win','stable'),
                (hit,forward,win,stable),strict=True)},
            gained=[np.flatnonzero(mask&v&~stable[:,0]).tolist() for v in stable.T],
            lost=[np.flatnonzero(mask&~v&stable[:,0]).tolist() for v in stable.T],
            legal_gained=[np.flatnonzero(mask&v&~win[:,0]).tolist() for v in win.T],
            legal_lost=[np.flatnonzero(mask&~v&win[:,0]).tolist() for v in win.T])
    by_panel = {name:dict(all=stats(idx==i),deep=stats((idx==i)&deep),
                    shallow=stats((idx==i)&~deep)) for i,name in enumerate(('cl048','cl064'))}
    groups = {k:stats(v) for k,v in dict(all=idx>=0,deep=deep,shallow=~deep,
              deep_high=deep&high,deep_low=deep&~high,shallow_high=~deep&high,
              shallow_low=~deep&~high,wide_high=wide&high,center_high=~wide&high).items()}
    return dict(roles=list(b.ROLES),panels=by_panel,eligible=decision(by_panel),groups=groups,
            trials=int(win.size+2*win.sum()),cpu=meta['cpu'],violations=meta['violations'],
            cuts=_read(b.ROOT/'cuts.json')['cpu'],
            pins={str(f):digest(f) for f in (b.ROOT/'checks.json',Path(__file__).resolve().relative_to(Path.cwd()))})


if __name__=='__main__':
    r = report()
    _write(b.ROOT/'results.json',r)
    print(r['eligible'],r['trials'],r['cpu'])
    for name,g in list(r['panels'].items())+[('both',r['groups'])]:
        for group,v in g.items():
            print(name,group,v['n'],v['hit'],v['forward'],v['win'],v['stable'],v['high'],v['pace'])
