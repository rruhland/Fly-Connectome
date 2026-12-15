"""CL077. Try whole early strokes on the opposite game archive."""
import os
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import earned_access as a, wing_drive as w
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl077_cross_drive')
DATA = ROOT/'cross.npz'
PLAN = ROOT/'PROTOCOL.md'


def medoids(d,forecast,center):
    ok = (d['window']==0)&d['stress'].all(1)
    scale = np.r_[np.full(5,.25),np.full(5,.015),2.]
    samples = {}
    for idx in np.unique(d['index'][ok]):
        chosen = np.flatnonzero(ok&(d['index']==idx))
        g = d['target'][chosen]
        f = forecast[idx]
        v = w.reflect(np.c_[g[:,7:12],d['rate'][chosen],60*(g[:,0]-f[2])],f,center)
        j = np.linalg.norm((v[:,None]-v[None])/scale,axis=-1).sum(1).argmin()
        samples[idx] = (v[j],chosen[j])
    return samples


def adjust(arm,q,source,query):
    sign = -1 if query[0]<0 else 1
    delta = np.array([query[0]-sign*abs(source[0]),0.,query[1]-source[1],0.,0.,0.])
    jac = arm.tangent(q)
    jac[3:] *= .25
    step = np.linalg.solve(jac.T@jac+.02**2*np.eye(5),jac.T@delta)
    return q+np.clip(step,-.25,.25)


def moves(arm,ref,limits,center,v,source,query):
    z = w.reflect(v,query,center)
    ticks = np.clip(z[10]+60*query[2],3.,32.)
    poses = (z[:5],adjust(arm,z[:5],source,query))
    return np.vstack([a.practice.t.motion(ref,limits,q,ticks,z[5:10],np.zeros((1,5))) for q in poses])


def run():
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body,tt1730_approach_history as opt
    files = {Path(o.__file__) for o in (a,a.b,a.b.stand,w,a.practice.t,s.D,s.A,body,opt,long)}
    files.update([PLAN,Path(__file__),DATA,a.b.DATA,a.DATA,body.MODEL])
    for path in (a.ROOT/'checks.json',a.b.ROOT/'checks.json'):
        files.add(path)
        assert all(digest(k)==v for k,v in _read(path)['pins'].items())
    with np.load(a.b.DATA) as old,np.load(a.DATA) as f:
        data,d = dict(old),dict(f)
    panel = data['index'][:,0]
    assert set(data['launch'][panel==0]).isdisjoint(data['launch'][panel==1])
    affinity = os.sched_getaffinity(0)
    world,m,sim,_ = a.b.stand.setup(s)
    os.sched_setaffinity(0,affinity)
    arm = body.Arm()
    center = float(np.pi/2-np.arctan2(*arm.coef[-2:,1][::-1]))
    arm.coef[:3,0] += a.b.stand.DELTA
    forecast = data['forecast']
    bank = medoids(d,forecast,center)
    assert len(bank)==24
    rows = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(world):
        for i,(key,p,window,c,latch,_) in enumerate(a.b.records(m,long,files)):
            np.testing.assert_array_equal(key,data['index'][i])
            tick = window['ticks'][0]
            query = opt.flight(tick['x'])
            np.testing.assert_array_equal(query,forecast[i])
            ids = [j for j in bank if panel[i]!=panel[j] or i==j]
            u = np.vstack([moves(arm,tick['ref'],m.limits,center,bank[j][0],forecast[j],query) for j in ids])
            assert u.shape==(len(ids)*2,32,5) and abs(u).max()<=.8
            obs = s.D.score(world,sim,c,latch,u)
            win = obs['legal'].astype(bool)
            stress = np.zeros((len(win),2),bool)
            if win.any():
                for k,dz in enumerate((-.001,.001)):
                    alt = s.A.shifted(world,c,dz)
                    stress[win,k] = s.D.score(world,sim,alt,latch,u[win])['legal']
            for h,j in enumerate(ids):
                r = slice(2*h,2*h+2)
                if i==j:
                    assert stress[r].all()
                    np.testing.assert_array_equal(u[2*h],u[2*h+1])
                rows.append(dict(index=i,donor=j,sample=bank[j][1],win=win[r],stress=stress[r],
                                 approach=obs['approach'][r],distance=np.linalg.norm(w.key(query)-w.key(forecast[j]))))
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    world.close()


if __name__=='__main__':
    run()
