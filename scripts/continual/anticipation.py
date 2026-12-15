"""CL044. Prepare two proximal joints from an earlier public cue."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import early_recovery as early, body_transfer as base
from .stand import setup, verify, relocate, digest, read

ROOT = Path('artifacts/cl044_anticipation')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'measure.npz'
ROLES = ('ordinary','immediate','carry','frozen','reset','wins','faults')
N = 25


def features(flight,tick,forecast):
    x,h,t,vx,vy,vz = flight
    q = np.array(tick['q'][1:3])
    return np.r_[1.,abs(x)/.3,(h-1.1)/.20,(t-.4)/.15,abs(vx), (vy+4)/1.5,vz/2.,
                 (q+1.5)/.3,(np.array(tick['ref'][1:3])-q)/.2,(forecast+1.45)/.35]


class Memory:
    def __init__(self,width=13):
        self.a = np.tile(np.eye(width),(len(ROLES),1,1))
        self.b = np.zeros((len(ROLES),width,2))

    def predict(self,x,raw):
        return raw+x@np.linalg.solve(self.a,self.b)

    def update(self,x,raw,actual,win,i):
        for j,role in enumerate(ROLES):
            if role in ('ordinary','immediate') or role=='frozen' and i>=N:
                continue
            if role=='wins' and not win[j] or role=='faults' and win[j]:
                continue
            self.a[j] += np.outer(x,x)
            self.b[j] += np.outer(x,actual[j]-raw)
            if i==N-1 and role=='reset':
                self.a[j] = np.eye(len(x))
                self.b[j] = 0.


def prefix(existing,ref,goal,limits):
    step,lo,hi = limits[:,1:3]
    u = np.tile(existing,(len(goal),1,1))
    now = np.broadcast_to(ref[1:3],goal.shape).copy()
    for j in range(len(existing)):
        u[1:,j,1:3] = np.clip((np.clip(goal[1:],lo,hi)-now[1:])/step,-.8,.8)
        now = np.clip(now+step*u[:,j,1:3],lo,hi)
    return u


def windup(q,z,limits):
    center = q[1:3]+z[1:3]*.055+.065
    slope = np.clip(.059+.034*z[6:8],-.069,.069)
    return np.clip(center-5*slope,*limits[1:,1:3])


def measure(long,a,sim,cut,latch,tapes):
    trace = np.full((len(tapes),120,17),np.nan)
    native = sim.trajectories
    def traced(*args,**kwargs):
        return native(*args,traces=trace,**kwargs)
    with patch.object(sim,'trajectories',traced):
        obs = long.measure(a,sim,cut,latch,tapes)
    return obs,trace[:,:,6:16]


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt2052_policy_transfer as s, tt1065_rotary_transfer as vision
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    rows = early.load()[0]
    prior = read(base.ROOT/'cases.json')
    with np.load(base.DATA) as f:
        refwin = f['win'][:61,1,-1]
    assert all(r['prefix']==p['prefix'] for r,p in zip(rows,prior['rows']))
    assert not {r['launch'] for r in rows[:N]}&{r['launch'] for r in rows[N:]}
    with np.load(early.ROOT/'records.npz') as f:
        bank = dict(f)
    a,m,sim,stock = setup(t)
    guard = ArmClearance(a.model)
    arm = vision.Arm()
    assert a.model.geom('cl026_support').id in sim.second
    model,_ = s.models()
    _,_,optics,_ = s.F.E.bank()

    def motor(tick):
        pose,eta = s.K.predict(tick['x'],optics)
        z = s.L.infer(s.W.key([tick],None,0),model)[0]
        return windup(pose,z,m.limits),pose,eta,z

    def probe(i,memory):
        r = rows[i]
        pt = t.D.read(Path(r['file']))['points'][r['point']]
        w = pt['windows'][r['leg']]
        first = w['ticks'][0]
        c = long.P.cache._Cut(bank['state'][i],bool(bank['received'][i]),t.D.args(w,m,-8))
        d = relocate(a,c)
        verify(a,stock,c,d)
        assert not guard.violations(a.data,update=False)
        latch = bool(bank['latch'][i])
        lead = early.cue(w['pre'])
        assert lead==r['cue_lead']
        cue = w['pre'][-lead]
        raw = motor(cue)[0]
        x = features(t.W.V.flight(cue['x']),cue,raw)
        goal = memory.predict(x,raw)
        tapes = np.zeros((len(ROLES),40,5))
        u = np.array(pt['actions'][w['t']-8:w['t']])[:,:5]
        tapes[:,:8] = u
        tapes[:,8-lead:8] = prefix(u[-lead:],cue['ref'],goal,m.limits)
        _,trace = measure(long,a,sim,d,latch,tapes)
        q,ref = trace[:,8,:5],trace[:,7,5:]
        assert np.isfinite(q).all() and np.isfinite(ref).all()
        np.testing.assert_allclose(q[0],first['q'][:5],atol=1.e-8)
        np.testing.assert_allclose(ref[0],first['ref'][:5],atol=1.e-8)
        actual = []
        for j in range(len(ROLES)):
            tick = dict(x=first['x'],q=np.r_[q[j],first['q'][5]],ref=ref[j])
            target,pose,eta,z = motor(tick)
            tapes[j,8:] = s.T.motion(ref[j],m.limits,pose,eta,z)[0]
            actual.append(target)
        assert abs(tapes).max()<=.800000001
        obs,log = measure(long,a,sim,d,latch,tapes)
        np.testing.assert_array_equal(log[:,:8],trace[:,:8])
        np.testing.assert_array_equal(log[:,8,:5],q)
        win = obs['legal'].astype(bool)
        assert win[0]==refwin[i],(i,win[0],refwin[i])
        stress = np.zeros((len(win),2),bool)
        if win.any():
            for k,dz in enumerate((-.001,.001)):
                shifted = t.A.shifted(a,d,dz)
                stress[win,k] = long.measure(a,sim,shifted,latch,tapes[win])['legal']
        check = min(30,int(np.floor(eta))-2)+8
        app = obs['approach']
        height = arm.pose(log[:,check,:5])[:,2]
        height[(app[:,18]>0)&(app[:,0]*60<=check+1.e-8)] = np.nan
        return dict(index=i,x=x,raw=raw,goal=goal,actual=actual,win=win,stress=stress,
                    commit=q,ref=ref,tapes=tapes,height=height,check=check,approach=app)

    memory = Memory()
    runs = []
    with t.L.P.T.course(a), t.L.P.S.C.NEAR.local.partner.enabled([]):
        for label,indices in [('practice',range(N)),('before',range(N)),('test',range(N,61)),('after',range(N))]:
            for i in indices:
                rec = probe(i,memory)
                if label in ('practice','test'):
                    memory.update(rec['x'],rec['raw'],np.array(rec['actual']),rec['win'],i)
                runs.append(rec)
            print(label,round(process_time()-start,2),flush=True)
    np.savez_compressed(DATA,**{k:np.stack([d[k] for d in runs]) for k in runs[0]})
    files = [PLAN,DATA,Path(__file__),Path(early.__file__),early.ROOT/'cases.json',
             early.ROOT/'records.npz',base.DATA,base.ROOT/'cases.json',Path(s.T.__file__),
             Path(long.__file__),Path(s.L.__file__),s.L.DATA,vision.MODEL,Path(vision.__file__)]
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,cpu=process_time()-start),
                                               indent=2,allow_nan=False)+'\n')
    a.close()


if __name__=='__main__':
    run()
