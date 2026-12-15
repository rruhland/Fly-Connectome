"""CL035. Same physical rehearsal and posture alternatives on disjoint arrivals."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import redundancy as old
from .redundancy import t,setup,DELTA,verify,relocate,read,digest

ROOT = Path('artifacts/cl035_posture_transfer')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'practice.npz'


def measure(s,a,sim,m,d,latch,arm,tick,opts):
    rates = np.stack([t.drive(arm,o) for o in opts])
    tapes = np.vstack([t.motion(tick['ref'],m.limits,o[7:12],o[0]*60,v,np.zeros((1,5)))
                       for o,v in zip(opts,rates,strict=True)])
    trace = np.full((len(opts),120,17),np.nan)
    native = sim.trajectories
    def traced(*args,**kwargs):
        return native(*args,traces=trace,**kwargs)
    with patch.object(sim,'trajectories',traced):
        obs = s.D.score(a,sim,d,latch,tapes)
    k = np.floor(opts[:,0]*60-1).astype(int)
    assert min(k)>0 and max(k)<32
    encoder = trace[np.arange(len(opts)),k,6:11]
    error = opts[:,7:12]+(k-opts[:,0]*60)[:,None]*rates-encoder
    win = obs['legal'].astype(bool)
    stress = np.zeros((len(win),2),bool)
    if win.any():
        for h,dz in enumerate((-.001,.001)):
            shifted = s.A.shifted(a,d,dz)
            stress[win,h] = s.D.score(a,sim,shifted,latch,tapes[win])['legal']
    return dict(initial=np.tile(tick['q'][:5],(len(opts),1)),target=opts,rate=rates,
                error=error,encoder=encoder,win=win,stress=stress,approach=obs['approach'])


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as s, tt2362_face_access as g
    from scripts.experimental import tt2052_policy_transfer as other
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    assert all(digest(k)==v for k,v in read(old.ROOT/'cases.json')['pins'].items())
    with np.load(t.u.phase.DATA) as f:
        anchors = f['approach'][:,1,0,0]
    rows = read(t.u.phase.base.ROOT/'cases.json')['rows']
    assert not {r['launch'] for r in rows[:61]}&{r['launch'] for r in rows[61:]}
    a,m,sim,stock = setup(s)
    guard = ArmClearance(a.model)
    assert a.model.geom('cl026_support').id in sim.second
    l = g.L
    flight = l.B.H.native.NativeBallFlight(a)
    arm = l.S.body.Arm()
    arm.coef[:3,0] += DELTA
    bank = l.S.sample(arm,*m.limits[1:,:5])
    tree = l.cKDTree(bank[1])
    groups = list(other.samples(m))
    assert len(groups)==142
    records,absent = [],[]
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for index,(r,p,w,c,latch) in enumerate(groups,61):
            assert r['prefix']==rows[index]['prefix']
            if rows[index]['low']:
                continue
            d = relocate(a,c)
            verify(a,stock,c,d)
            tick = w['ticks'][0]
            q = np.array(tick['q'][:5])
            try:
                path = g.path(flight,r,p,w)
            except (KeyError,TypeError,StopIteration,IndexError) as exc:
                absent.append([index,'missing separation '+repr(exc)])
                continue
            if not np.isfinite(anchors[index]):
                absent.append([index,'no anchor'])
                continue
            try:
                hits = l.positions(path,bank,tree,arm,np.r_[np.zeros(6),q][None],m.limits)
            except ValueError as exc:
                if 'need at least one array to concatenate' not in str(exc):
                    raise
                absent.append([index,'no interior hit'])
                continue
            pool = old.candidates(hits[hits[:,0]<=anchors[index]-1/60],q,m.limits,arm,l)
            if not len(pool):
                absent.append([index,'no drive'])
                continue
            def valid(row):
                return t.u.static(a,guard,row[7:12],row[12:15],row[15:18])[0]>=-.003
            if not valid(pool[pool[:,0].argmax()]):
                absent.append([index,'latest failed clearance'])
                continue
            opts = old.options(pool,m.limits[1],valid)
            info = measure(s,a,sim,m,d,latch,arm,tick,opts)
            records.append(dict(index=np.full(len(opts),index),**info))
            print(index,len(opts),len(absent),round(process_time()-start,2),flush=True)
    assert len(records)+len(absent)==83
    np.savez_compressed(DATA,**{k:np.concatenate([d[k] for d in records]) for k in records[0]})
    files = [PLAN,DATA,Path(__file__),old.DATA,Path(old.__file__),t.u.phase.DATA,
             t.u.phase.base.ROOT/'cases.json',Path(t.__file__),Path(l.__file__),Path(g.__file__)]
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,cpu=process_time()-start,absent=absent),
                                               indent=2,allow_nan=False)+'\n')
    a.close()


if __name__=='__main__':
    run()
