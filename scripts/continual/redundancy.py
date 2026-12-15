"""CL034. Alternatives for the same high-shot teacher goal."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import tracking as t
from .stand import setup, DELTA, relocate, verify, digest, read

ROOT = Path('artifacts/cl034_redundancy')
DATA = ROOT/'practice.npz'
PLAN = ROOT/'PROTOCOL.md'


def candidates(rows,initial,limits,arm,l):
    """Retain every TT2242 speed witness instead of just the latest."""
    if not len(rows):
        return np.empty((0,21))
    x,v,q,n = [rows[:,a:b] for a,b in ((1,4),(4,7),(7,12),(15,18))]
    _,lo,hi = limits[:,:5]
    lever = np.empty_like(q)
    for k in range(5):
        h = arm.pose(q+np.eye(5)[k]*1.e-5)
        direction = h[:,3:]*np.sign(h[:,4:5])
        lever[:,k] = (.026-l.S.dot(x-h[:,:3],direction))*1.e5
    cap = l.S.dot(abs(lever),np.minimum([4.,2.,2.,4.,4.],60*np.where(lever>0,q-lo,hi-q)))
    travel = np.max(abs(q-initial),axis=1)<=l.S.SPEED*(rows[:,0]*60)/60
    need = np.full(len(rows),np.inf)
    for speed in np.arange(5,43)*.05:
        o = v+(1.935*(speed-l.S.dot(v,n)))[:,None]*n+[0.,.25,-.27]
        dt = (o[:,2]+np.sqrt(o[:,2]**2+19.62*(x[:,2]-.78)))/9.81
        land = x[:,:2]+o[:,:2]*(dt/(1+.09*dt*l.S.norm(o)))[:,None]
        net = -x[:,1]/np.maximum(.01,o[:,1]-.10)
        ok = ((land[:,1]>.12)&(land[:,1]<1.23)&(abs(land[:,0])<.64)&
              (x[:,2]+net*(o[:,2]-4.905*net)>.96))
        need[ok] = np.minimum(need[ok],speed)
    return np.column_stack([rows,need,cap])[travel&(need<=cap)]


def cost(targets):
    return (targets[:,18]/.065)**2+.15*targets[:,19]**2


def options(pool,lo,valid):
    idx = int(pool[:,0].argmax())
    assert valid(pool[idx])
    options = [idx]
    seen = set()
    for j in np.argsort(cost(pool),kind='stable'):
        key = tuple(np.floor((pool[j,8:10]-lo[1:3])/.18))
        if key in seen or j==idx or not valid(pool[j]):
            continue
        options.append(int(j))
        seen.add(key)
        if len(options)==16:
            break
    return pool[options]


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as s, tt2362_face_access as g
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    assert all(digest(k)==v for k,v in read(t.ROOT/'cases.json')['pins'].items())
    with np.load(t.DATA) as f,np.load(t.u.DATA) as u:
        old = dict(f)
        anchors = u['anchor'][u['check'][:,1,0]>=-.003]
        targets = u['windows'][u['check'][:,1,0]>=-.003,1,3]
    a,m,sim,stock = setup(s)
    guard = ArmClearance(a.model)
    assert a.model.geom('cl026_support').id in sim.second
    l = g.L
    flight = l.B.H.native.NativeBallFlight(a)
    arm = l.S.body.Arm()
    arm.coef[:3,0] += DELTA
    bank = l.S.sample(arm,*m.limits[1:,:5])
    tree = l.cKDTree(bank[1])
    with s.P.B.study():
        groups = list(s.D.load(m,0))
    with s.X.study():
        groups += list(s.D.load(m,0))
    records = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for j,index in enumerate(old['index']):
            r,p,w,c,latch = groups[index]
            d = relocate(a,c)
            verify(a,stock,c,d)
            tick = w['ticks'][0]
            q = np.array(tick['q'][:5])
            path = g.path(flight,r,p,w)
            hits = l.positions(path,bank,tree,arm,np.r_[np.zeros(6),q][None],m.limits)
            pool = candidates(hits[hits[:,0]<=anchors[j,0]-1/60],q,m.limits,arm,l)
            def valid(row):
                return t.u.static(a,guard,row[7:12],row[12:15],row[15:18])[0]>=-.003
            opts = options(pool,m.limits[1],valid)
            np.testing.assert_allclose(opts[0],targets[j],rtol=0,atol=1e-10)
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
            record = dict(index=np.full(len(opts),index),initial=np.tile(q,(len(opts),1)),
                          target=opts,rate=rates,error=error,encoder=encoder,win=win,stress=stress,
                          approach=obs['approach'])
            for name in ('encoder','error','win','stress','approach'):
                np.testing.assert_allclose(record[name][0],old[name][j,t.ROLES.index('plain')],atol=1e-10,rtol=0)
            records.append(record)
            print(index,len(pool),len(opts),sum(win),sum(stress.all(1)),round(process_time()-start,2),flush=True)
    np.savez_compressed(DATA,**{k:np.concatenate([d[k] for d in records]) for k in records[0]})
    files = [PLAN,DATA,Path(__file__),t.DATA,t.u.DATA,t.u.phase.DATA,Path(t.__file__),Path(l.__file__)]
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,cpu=process_time()-start),
                                               indent=2,allow_nan=False)+'\n')
    a.close()


if __name__=='__main__':
    run()
