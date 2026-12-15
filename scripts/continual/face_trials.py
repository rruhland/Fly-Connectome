"""CL079. Fit on past practice, replay native stand trajectories once per choice."""
import os
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import face_map as policy,support as b
from .face_map import w,ROOT,PLAN,DATA,ROLES
from .live_score import _read,_write,digest


def training(opt,files,excluded,center):
    paths = [w.transfer.memory.DATA,w.transfer.DATA]
    for path in paths+[w.base.DATA]:
        meta = path.parent/'cases.json'
        assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
        files.update([path,meta])
    rows = _read(w.base.ROOT/'cases.json')['rows']
    with np.load(w.base.DATA) as f:
        forecasts = np.stack([opt.flight(x) for x in f['onset']])
    bank = w.medoids(paths,forecasts,center)
    ids = [j for j in sorted(bank) if rows[j]['launch'] not in excluded]
    launch = np.array([rows[j]['launch'] for j in ids])
    keys = np.stack([w.key(forecasts[j]) for j in ids])
    assert len(ids)==61 and np.all(keys[:,1]*w.SCALE[1]>1.04)
    return launch,keys,np.stack([bank[j] for j in ids])


def run():
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body,tt1730_approach_history as opt
    files = {Path(o.__file__) for o in (policy,b,b.stand,w,w.transfer.t,s.D,s.A,body,opt,long)}
    checks = b.ROOT/'checks.json'
    files.update([PLAN,Path(__file__),DATA,b.DATA,checks,body.MODEL])
    assert all(digest(k)==v for k,v in _read(checks)['pins'].items())
    with np.load(b.DATA) as f:
        old = dict(f)
    arm = body.Arm()
    center = float(np.pi/2-np.arctan2(*arm.coef[-2:,1][::-1]))
    arm.coef[:3,0] += b.stand.DELTA
    launch,keys,strokes = training(opt,files,set(old['launch']),center)
    memory = policy.encode(arm,keys,strokes)
    errors = policy.practice_errors(keys,memory['poses'],launch)
    affinity = os.sched_getaffinity(0)
    world,m,sim,_ = b.stand.setup(s)
    os.sched_setaffinity(0,affinity)
    rows = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(world):
        for i,(key,p,window,cut,latch,_) in enumerate(b.records(m,long,files)):
            np.testing.assert_array_equal(key,old['index'][i])
            tick = window['ticks'][0]
            f = opt.flight(tick['x'])
            np.testing.assert_array_equal(f,old['forecast'][i])
            v,j,target = policy.actions(memory,f,center,m.limits)
            u = old['u'][i:i+1]
            active = f[1]>1.04
            if active:
                u = np.concatenate([u,policy.motion(tick['ref'],m.limits,v)])
            assert abs(u).max()<=.8
            obs = s.D.score(world,sim,cut,latch,u)
            win = obs['legal'].astype(bool)
            stress = np.zeros((len(win),2),bool)
            if win.any():
                for k,dz in enumerate((-.001,.001)):
                    alt = s.A.shifted(world,cut,dz)
                    stress[win,k] = s.D.score(world,sim,alt,latch,u[win])['legal']
            assert win[0]==old['win'][i,0]
            np.testing.assert_array_equal(stress[0],old['stress'][i,0])
            idx = np.arange(len(ROLES)) if active else np.zeros(len(ROLES),int)
            rows.append(dict(active=active,values=v,donor=j,target=target,win=win[idx],stress=stress[idx],
                        approach=obs['approach'][idx],exit=obs['exit'][idx],landing=obs['landing'][idx]))
    np.savez_compressed(DATA,launch=launch,keys=keys,strokes=strokes,errors=errors,
                        **{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    world.close()


if __name__=='__main__':
    run()
