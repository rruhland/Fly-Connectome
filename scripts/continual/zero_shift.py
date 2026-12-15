"""CL036. Unannounced calibration change behind a bounded reference interface."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import body_transfer as base
from .stand import digest,read

ROOT = Path('artifacts/cl036_zero_shift')
DATA = ROOT/'responses.npz'
PLAN = ROOT/'PROTOCOL.md'
LEVELS = np.array([0.,.06,-.06])
AXIS = 3
START = 8


def correct(tape,ref,limits,bias,after=0):
    """Drive the nominal wrist trajectory minus the estimated calibration bias."""
    step,lo,hi = limits[:,AXIS]
    intent = actual = float(ref[AXIS])
    u = tape.copy()
    if bias==0:
        return u
    for k,x in enumerate(tape[:,AXIS]):
        intent = np.clip(intent+x*step,lo,hi)
        if k>=after:
            u[k,AXIS] = np.clip((np.clip(intent-bias,lo,hi)-actual)/step,-.8,.8)
        actual = np.clip(actual+step*u[k,AXIS],lo,hi)
    return u


def infer(observed):
    """Rows pair q at tick k with the actual reference from command k-1."""
    resolution = 2*np.pi/4096
    q = np.rint(observed[:,0]/resolution)*resolution
    error = q[1:]-observed[1:,1]+np.diff(q)
    if not np.isfinite(error).all():
        return 0
    return int(np.argmin(abs(LEVELS-np.median(error))))


def measure(s,a,sim,c,latch,tapes):
    trace = np.full((len(tapes),120,17),np.nan)
    native = sim.trajectories
    def log(*args,**kwargs):
        return native(*args,traces=trace,**kwargs)
    with patch.object(sim,'trajectories',log):
        obs = s.D.score(a,sim,c,latch,tapes)
    np.testing.assert_allclose(obs['rates'][:,:START],tapes[:,:START],atol=1e-10)
    enc = trace[:,4:9,6+AXIS]
    ref = trace[:,3:8,11+AXIS]
    return obs,np.stack((enc,ref),axis=-1)


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t, tt2052_policy_transfer as s
    prior = read(base.ROOT/'cases.json')
    assert all(digest(k)==v for k,v in prior['pins'].items())
    with np.load(base.DATA) as f:
        old = dict(f)
    _,_,optics,_ = s.F.E.bank()
    a,m,sim = t.L.setup(0)
    with t.P.B.study():
        groups = list(t.D.load(m,0))
    with t.X.study():
        groups += list(t.D.load(m,0))
    groups += list(s.samples(m))
    model = sim.model
    idx = int(sim.axes[AXIS])
    assert model.actuator(idx).name=='learner_wrist_flex' and model is not a.model
    gain = float(model.actuator_gainprm[idx,0])
    assert model.actuator_biasprm[idx,1]==-gain
    bias = float(model.actuator_biasprm[idx,0])
    records = []
    with s.L.P.T.course(a),t.L.P.S.C.NEAR.local.partner.enabled([]):
        for i,((r,p,w,c,latch),row) in enumerate(zip(groups,prior['rows'],strict=True)):
            assert r['prefix']==row['prefix']
            tick = w['ticks'][0]
            np.testing.assert_array_equal(tick['x'],old['onset'][i])
            q,eta = s.K.predict(tick['x'],optics)
            u = s.T.motion(tick['ref'],m.limits,q,eta,old['z'][i,-1])[0]
            tapes = np.stack([correct(u,tick['ref'],m.limits,delta) for delta in LEVELS])
            assert abs(tapes).max()<=.8
            attempts = []
            for level in LEVELS:
                model.actuator_biasprm[idx,0] = bias+gain*level
                try:
                    obs,readings = measure(s,a,sim,c,latch,tapes)
                    if level==0:
                        assert bool(obs['legal'][0])==old['win'][i,0,-1]
                    estimates = [infer(x) for x in readings]
                    action = correct(u,tick['ref'],m.limits,LEVELS[estimates[0]],START)
                    if not np.array_equal(action,u):
                        check,initial = measure(s,a,sim,c,latch,action[None])
                        np.testing.assert_array_equal(initial[0],readings[0])
                        reactive = bool(check['legal'][0])
                        extra = True
                    else:
                        reactive,extra = bool(obs['legal'][0]),False
                    attempts.append(dict(win=obs['legal'].astype(bool),readings=readings,
                                estimate=estimates,reactive=reactive,extra=extra,
                                time=obs['approach'][:,0],hit=obs['approach'][:,18]>0))
                finally:
                    model.actuator_biasprm[idx,0] = bias
            records.append(dict(**{k:np.stack([d[k] for d in attempts]) for k in attempts[0]},
                                u=u,ref=tick['ref']))
            if i%40==0:
                print(i,round(process_time()-start,2),flush=True)
    assert model.actuator_biasprm[idx,0]==a.model.actuator_biasprm[idx,0]==bias
    np.savez_compressed(DATA,**{k:np.stack([d[k] for d in records]) for k in records[0]},limits=m.limits)
    files = [PLAN,DATA,Path(__file__),base.DATA,base.ROOT/'cases.json',Path(s.T.__file__),Path(s.K.__file__)]
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,cpu=process_time()-start,gain=gain),
                                               indent=2,allow_nan=False)+'\n')
    a.close()


if __name__=='__main__':
    run()
