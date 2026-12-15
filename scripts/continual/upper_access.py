"""CL032. High rapid access from the fixed stand, with static CAD checks."""
import json
import sys
from pathlib import Path
from time import process_time

import numpy as np

from . import contact_phase as phase
from .stand import setup, DELTA, read, digest

ROOT = Path('artifacts/cl032_upper_access')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'access.npz'


def static(a,guard,q,c,n):
    from scripts.experimental.tt19_so101 import AXES,GRIP_BODY,BLADE
    import mujoco
    model,data = a.model,a.data
    for name,u in zip(AXES[:5],q,strict=True):
        data.joint('learner_'+name).qpos[0] = u
    mujoco.mj_forward(model,data)
    grip = data.body(GRIP_BODY)
    assert a.paddle_grip=='straight'
    paddle = data.joint('learner_paddle_free').qpos
    paddle[:3] = grip.xpos+grip.xmat.reshape(3,3)@a._grasp[:3]
    paddle[3:] = grip.xquat
    mujoco.mj_forward(model,data)
    blade = data.geom(BLADE)
    real = blade.xmat.reshape(3,3)[:,2]
    degrees = np.rad2deg(np.arccos(np.clip(abs(real@n),0.,1.)))
    clearance = min([.01]+[r[-1] for r in guard.distances(data,update=False)])
    return [clearance,float(np.linalg.norm(c-blade.xpos)),degrees]


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t, tt2362_face_access as g
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    l = g.L
    a,m,sim,stock = setup(t)
    guard = ArmClearance(a.model)
    assert a.model.geom('cl026_support').id in guard.second
    prior = read(phase.base.ROOT/'cases.json')['rows'][:61]
    with np.load(phase.DATA) as f:
        anchor = f['approach'][:61,1,0]
    flight = l.B.H.native.NativeBallFlight(a)
    arm = l.S.body.Arm()
    arm.coef[:3,0] += DELTA
    bank = l.S.sample(arm,*m.limits[1:,:5])
    tree = l.cKDTree(bank[1])
    with t.P.B.study():
        groups = list(t.D.load(m,0))
    with t.X.study():
        groups += list(t.D.load(m,0))
    records = []
    files = {PLAN,DATA,Path(__file__),phase.DATA,phase.base.ROOT/'cases.json',l.S.body.MODEL,
             Path(l.__file__),Path(l.S.__file__),Path(g.__file__),Path(l.B.H.native.__file__)}
    for i,((r,p,w,c,latch),row) in enumerate(zip(groups,prior,strict=True)):
        assert r['prefix']==row['prefix']
        if row['low']:
            continue
        files.add(Path(r['f']))
        trace = np.r_[np.zeros(6),w['ticks'][0]['q'][:5]][None]
        path = g.path(flight,r,p,w)
        assert len(path)>1 and np.isfinite(anchor[i,0])
        try:
            hits = l.positions(path,bank,tree,arm,trace,m.limits)
        except ValueError as exc:
            if 'need at least one array to concatenate' not in str(exc):
                raise
            hits = np.zeros((0,19))
        result = np.full((2,5,21),np.nan)
        check = np.full((2,3),np.nan)
        c.restore(a)
        for k,subset in enumerate((hits,hits[hits[:,0]<=anchor[i,0]-1/60])):
            if len(subset):
                result[k] = l.screen(subset,trace,m.limits,arm)
                wtn = result[k,3]
                if np.isfinite(wtn[0]):
                    check[k] = static(a,guard,wtn[7:12],wtn[12:15],wtn[15:18])
        records.append(dict(index=i,anchor=anchor[i],windows=result,check=check,
                            n=len(hits),joints=trace[0,6:]))
        print(i,len(hits),np.isfinite(result[:,3,0]),round(process_time()-start,2),flush=True)
    np.savez_compressed(DATA,**{k:np.stack([d[k] for d in records]) for k in records[0]})
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in sorted(files)}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,cpu=process_time()-start),
                                               indent=2,allow_nan=False)+'\n')
    a.close()


if __name__=='__main__':
    run()
