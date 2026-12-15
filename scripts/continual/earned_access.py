"""CL076. Find possible native returns at times on either side of the original approach."""
import os
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import posture_trials as practice, support as b
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl076_earned_access')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'motions.npz'
WINDOWS = ('earlier','near','later')


def window(delta):
    return np.where(delta<=-1.,0,np.where(delta>=1.,2,1))


def choose(rows,lo,valid):
    used,indices = set(),[]
    for i in np.argsort(practice.old.cost(rows),kind='stable'):
        key = tuple(np.floor((rows[i,8:10]-lo[1:3])/.18))
        if key in used or not valid(rows[i]):
            continue
        used.add(key)
        indices.append(int(i))
        if len(indices)==16:
            break
    return rows[indices]


def run():
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt2310_rapid_practice as s,tt2362_face_access as g,tt1432_long_cut as long
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    checks = b.ROOT/'checks.json'
    assert all(digest(k)==h for k,h in _read(checks)['pins'].items())
    with np.load(b.DATA) as f:
        data = dict(f)
    affinity = os.sched_getaffinity(0)
    a,m,sim,stock = b.stand.setup(s)
    os.sched_setaffinity(0,affinity)
    guard = ArmClearance(a.model)
    assert a.model.geom('cl026_support').id in sim.second
    l = g.L
    flight = l.B.H.native.NativeBallFlight(a)
    arm = l.S.body.Arm()
    arm.coef[:3,0] += b.stand.DELTA
    bank = l.S.sample(arm,*m.limits[1:,:5])
    tree = l.cKDTree(bank[1])
    files = {PLAN,checks,b.DATA,DATA,Path(__file__),l.S.body.MODEL}
    files.update(Path(o.__file__) for o in (b,b.stand,s.D,s.A,long,practice,practice.old,
                 practice.t,practice.t.u,g,l,l.S,l.B.H.native))
    entries,counts = [],[]
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for i,(key,p,w,c,latch,_) in enumerate(b.records(m,long,files)):
            np.testing.assert_array_equal(key,data['index'][i])
            tick = w['ticks'][0]
            q = np.array(tick['q'][:5])
            path = g.path(flight,dict(leg=key[-1]),p,w)
            anchor = data['approach'][i,0,0]
            assert np.isfinite(anchor)
            try:
                hits = l.positions(path,bank,tree,arm,np.r_[np.zeros(6),q][None],m.limits)
            except ValueError as exc:
                if 'need at least one array to concatenate' not in str(exc):
                    raise
                hits = np.zeros((0,19))
            eligible = hits[(hits[:,0]*60>=3)&(hits[:,0]*60<=32)]
            pool = practice.old.candidates(eligible,q,m.limits,arm,l)
            c.restore(a)
            def valid(r):
                return practice.t.u.static(a,guard,r[7:12],r[12:15],r[15:18])[0]>=-.003
            labels = window(60*(pool[:,0]-anchor))
            groups = [choose(pool[labels==k],m.limits[1],valid) for k in range(3)]
            counts.append([len(hits),len(eligible),len(pool),*map(len,groups)])
            opts = np.vstack(groups)
            if len(opts):
                c.restore(a)
                info = practice.measure(s,a,sim,m,c,latch,arm,tick,opts)
                entries.append(dict(index=np.full(len(opts),i),window=window(60*(opts[:,0]-anchor)),**info))
            print(i,counts[-1],round(process_time()-start,2),flush=True)
    assert len(counts)==41
    np.savez_compressed(DATA,counts=counts,**{k:np.concatenate([d[k] for d in entries]) for k in entries[0]})
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()


if __name__=='__main__':
    run()
