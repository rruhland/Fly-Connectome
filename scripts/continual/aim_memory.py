"""CL116. Compare the original and elevated stroke on the next two grip panels."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import blade_prediction as old, vertical_drive as prior
from .blade_prediction import trial,policy,w,b,_read,_write,digest

ROOT = Path('artifacts/cl116_aim_memory')
PLAN = ROOT/'PROTOCOL.md'


def actions(memory,f,center,limits,amount):
    key = w.key(f)
    j = np.linalg.norm(memory['keys']-key,axis=1).argmin()
    pose = memory['poses'][j]
    delta = policy.predict(memory['model'],key,pose[1])-pose
    def action(h):
        v = memory['strokes'][j].copy()
        v[:5] += np.clip(memory['maps'][j]@(delta+[0.,0.,h,0.,0.,0.]),-.32,.32)
        v = w.reflect(v,f,center)
        v[4] -= amount
        v[:5] = np.clip(v[:5],*limits[1:,:5])
        v[10] = np.clip(60*f[2]+v[10],3.,32.)
        return v
    return np.stack([action(0.),action(.04)])


def run(panel,slot,core):
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body,tt1730_approach_history as opt
    start = process_time()
    src = old.ROOT/f'shots-{panel}-{slot}.json'
    files = {PLAN,Path(__file__),policy.DATA,body.MODEL,src,prior.DATA,b.DATA}
    files.update(Path(o.__file__) for o in (old,prior,trial,trial.cap,b,b.stand,policy,
                                           w,w.transfer.t,opt,long,s.D,s.A,s.C))
    assert all(digest(k)==h for k,h in _read(src)['pins'].items())
    arm = body.Arm()
    center = float(np.pi/2-np.arctan2(*arm.coef[-2:,1][::-1]))
    arm.coef[:3,0] += b.stand.DELTA
    with np.load(policy.DATA) as f,np.load(src.with_suffix('.npz')) as v:
        mem = policy.encode(arm,f['keys'],f['strokes'])
        ref = dict(v)
    setup = s.L.setup
    with trial.cap.scene(panel,slot),patch.object(s.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = b.stand.setup(s)
    saved = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for i,(idx,p,window,c,latch,amount) in enumerate(trial.records(panel,slot,m,long,files)):
            tick = {k:np.asarray(v) for k,v in window['ticks'][0].items()}
            np.testing.assert_array_equal(idx,ref['index'][i])
            forecast = opt.flight(tick['x'])
            np.testing.assert_array_equal(forecast,ref['forecast'][i])
            if forecast[1]<=1.04:
                continue
            z = actions(mem,forecast,center,m.limits,amount)
            np.testing.assert_array_equal(z[0],ref['values'][i,0])
            u = policy.motion(tick['ref'],m.limits,z)
            obs = trial.measure(s,a,sim,c,latch,u)
            np.testing.assert_array_equal(obs['survived'][0],ref['survived'][i,1])
            saved.append(dict(n=ref['n'][i],launch=p['card']['id'],index=idx,forecast=forecast,
                              amount=amount,values=z,**obs))
    path = ROOT/f'shots-{panel}-{slot}.npz'
    np.savez_compressed(path,**({k:np.stack([r[k] for r in saved]) for k in saved[0]} if saved else {}))
    files.add(path)
    _write(path.with_suffix('.json'),dict(cpu=process_time()-start,n=len(saved),
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()
    stock.close()


def batch():
    import multiprocessing as mp
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice,tt2054_live_policy,tt1432_long_cut
    assert len(os.listdir('/proc/self/task'))==1
    cores = sorted(os.sched_getaffinity(0))[:4]
    jobs = [(p,k) for p in range(2) for k in range(4)]
    todo = [(p,k,cores[i%len(cores)]) for i,(p,k) in enumerate(jobs)
            if not (ROOT/f'shots-{p}-{k}.json').exists()]
    if todo:
        with mp.get_context('fork').Pool(len(cores),maxtasksperchild=1) as pool:
            pool.starmap(run,todo,chunksize=1)


if __name__=='__main__':
    batch()
