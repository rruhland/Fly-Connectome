"""CL080. Swap subsets of five joint angles between practice demonstrations."""
from pathlib import Path
from time import process_time
import os
import sys
import numpy as np
from . import face_map as policy,stand
from .face_map import w
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl080_steering')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'swaps.npz'
ROLES = ('demonstration','all','borrow','steer','bend','pan','roll')


def swaps(own,donor):
    v = np.tile(donor,(len(ROLES),1))
    v[:,10] = 0.
    v[0] = own
    v[1,:5] = own[:5]
    v[3,[0,4]] = own[[0,4]]
    v[4,1:4] = own[1:4]
    v[5,0] = own[0]
    v[6,4] = own[4]
    return v


def run():
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt2310_rapid_practice as s,tt2052_policy_transfer as group
    from scripts.experimental import tt1065_rotary_transfer as body,tt1730_approach_history as opt
    paths = [w.transfer.memory.DATA,w.transfer.DATA]
    files = {Path(o.__file__) for o in (policy,w,stand,w.transfer.t,s.D,s.A,body,opt,group)}
    files.update([PLAN,Path(__file__),DATA,body.MODEL])
    for path in paths+[w.base.DATA]:
        meta = path.parent/'cases.json'
        assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
        files.update([path,meta])
    with np.load(w.base.DATA) as f:
        forecasts = np.stack([opt.flight(x) for x in f['onset']])
    source = _read(w.base.ROOT/'cases.json')['rows']
    assert set(r['launch'] for r in source[:61]).isdisjoint(r['launch'] for r in source[61:])
    center = float(np.pi/2-np.arctan2(*body.Arm().coef[-2:,1][::-1]))
    bank = w.medoids(paths,forecasts,center)
    ids = np.array([k for k in sorted(bank) if k<61])
    keys = np.stack([w.key(forecasts[j]) for j in ids])
    assert len(ids)==15 and len(bank)==71
    affinity = os.sched_getaffinity(0)
    a,m,sim,stock = stand.setup(s)
    os.sched_setaffinity(0,affinity)
    rows = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for i,(r,p,window,c,latch) in enumerate(group.samples(m),61):
            assert r['prefix']==source[i]['prefix']
            if i not in bank:
                continue
            tick = window['ticks'][0]
            f = opt.flight(tick['x'])
            np.testing.assert_array_equal(f,forecasts[i])
            j = ids[np.linalg.norm(keys-w.key(f),axis=1).argmin()]
            v = w.reflect(swaps(bank[i],bank[j]),f,center)
            v[:,10] = np.clip(v[:,10]+60*f[2],3.,32.)
            u = policy.motion(tick['ref'],m.limits,v)
            cut = stand.relocate(a,c)
            stand.verify(a,stock,c,cut)
            out = s.D.score(a,sim,cut,latch,u)
            win = out['legal'].astype(bool)
            stress = np.zeros((len(win),2),bool)
            for k,dz in enumerate((-.001,.001)):
                alt = s.A.shifted(a,cut,dz)
                stress[win,k] = s.D.score(a,sim,alt,latch,u[win])['legal']
            assert win[0] and stress[0].all()
            rows.append(dict(index=i,donor=j,values=v,win=win,stress=stress,
                             approach=out['approach'],departure=out['exit']))
    assert len(rows)==56
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()


if __name__=='__main__':
    run()
