"""CL096. Learn where an ordinary action puts the blade. Switch if likely too low."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import vertical_gap as g,blade_router as router
from .drive_recall import trial,policy,w,b,_read,_write,digest

ROOT = Path('artifacts/cl096_blade_prediction')
PLAN = ROOT/'PROTOCOL.md'
FLIGHTS = router.ROLES[1:]


def high(memory,forecast,center,limits,amount):
    # CL090 nearest with the grip offset applied before clipping.
    key = w.key(forecast)
    j = np.linalg.norm(memory['keys']-key,axis=1).argmin()
    face = memory['poses'][j]
    delta = policy.predict(memory['model'],key,face[1])-face
    v = memory['strokes'][j].copy()
    v[:5] += np.clip(memory['maps'][j]@delta,-.32,.32)
    v = w.reflect(v,forecast,center)
    v[4] -= amount
    v[:5] = np.clip(v[:5],*limits[1:,:5])
    v[10] = np.clip(60*forecast[2]+v[10],3.,32.)
    return v


def run(panel,slot,core):
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body,tt1730_approach_history as opt
    from scripts.experimental import tt2054_live_policy as player
    start = process_time()
    src = router.DATA
    files = {PLAN,Path(__file__),policy.DATA,policy.ROOT/'checks.json',player.BANK,body.MODEL,
             b.DATA,trial.ROOT/'results.json',src}
    files.update(Path(o.__file__) for o in (g,g.m,trial,trial.cap,trial.cap.fixed.base,b,b.stand,policy,
                                           w,w.transfer.t,player,opt,long,s.D,s.A,s.C))
    data = _read(src)
    assert all(digest(k)==h for k,h in data['pins'].items())
    assert all(digest(k)==h for k,h in _read(policy.ROOT/'checks.json')['pins'].items())
    cases = _read(trial.ROOT/'results.json')['cases']
    rows = _read(g.ROOT/'results.json')['rows'][41:]
    lookup = {tuple(cases[r['n']]['index']):(r,i) for i,r in enumerate(rows)}
    arm = body.Arm()
    center = float(np.pi/2-np.arctan2(*arm.coef[-2:,1][::-1]))
    arm.coef[:3,0] += b.stand.DELTA
    with np.load(policy.DATA) as f,np.load(player.BANK) as v:
        mem = policy.encode(arm,f['keys'],f['strokes'])
        bank = dict(v)
    setup = s.L.setup
    with trial.cap.scene(panel,slot),patch.object(s.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = b.stand.setup(s)
    for model in (a.model,sim.model):
        trial.cap.fixed.base.old.base.check(model,trial.cap.PANEL[panel].ANGLES[slot]/.06)
    saved = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for idx,p,window,c,latch,amount in trial.records(panel,slot,m,long,files):
            tick = {k:np.asarray(v) for k,v in window['ticks'][0].items()}
            r,i = lookup[tuple(idx)]
            forecast = opt.flight(tick['x'])
            np.testing.assert_allclose(forecast[:3],np.array(r['single'])/[1,1,4])
            values = []
            for name in FLIGHTS:
                f = forecast.copy()
                f[1:3] = np.asarray(data['decisions'][name][i]['ball'][1:3])/[1,4]
                values.append(high(mem,f,center,m.limits,amount))
            original = trial.cap.fixed.base.motion(player,tick,m.limits,bank,amount)
            u = np.vstack((original[None],policy.motion(tick['ref'],m.limits,np.array(values))))
            assert u.shape==(len(router.ROLES),32,5) and abs(u).max()<=.8
            obs = trial.measure(s,a,sim,c,latch,u)
            assert obs['survived'][0,4]==r['paid']
            saved.append(dict(n=r['n'],index=idx,forecast=forecast,q=tick['q'],ref=tick['ref'],
                              original=original,values=values,**obs))
    path = ROOT/f'shots-{panel}-{slot}.npz'
    np.savez_compressed(path,limits=m.limits,**{k:np.stack([r[k] for r in saved]) for k in saved[0]})
    files.add(path)
    _write(path.with_suffix('.json'),dict(cpu=process_time()-start,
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
