"""CL090. Score a shared high-stroke memory on isolated historical inputs."""
from contextlib import nullcontext
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import face_trials as train, switched_access as trial
from .face_trials import b,policy,w,_read,_write,digest

ROOT = Path('artifacts/cl090_drive_recall')
PLAN = ROOT/'PROTOCOL.md'


def proposals(memory,forecast,center,q,reference,limits,amount):
    key = w.key(forecast)
    strokes = memory['strokes'].copy()
    current = memory['poses']
    desired = np.stack([policy.predict(memory['model'],key,p[1]) for p in current])
    delta = desired-current
    change = np.einsum('nij,nj->ni',memory['maps'],delta)
    strokes[:,:5] += np.clip(change,-.32,.32)
    strokes = w.reflect(strokes,forecast,center)
    strokes[:,4] -= amount
    stride,lo,hi = limits[:,:5]
    clipped = np.clip(strokes[:,:5],lo,hi)
    excess = np.abs(strokes[:,:5]-clipped)
    strokes[:,:5] = clipped
    ticks = np.clip(60.*forecast[2]+strokes[:,10],3.,32.)
    strokes[:,10] = ticks
    speed = .8*stride
    def demand(base):
        return abs(clipped-base[:5])/(speed*ticks[:,None])
    travel = np.maximum(demand(q),demand(reference))
    dist = np.linalg.norm(memory['keys']-key,axis=1)
    rate = abs(strokes[:,5:10])/speed
    fields = np.column_stack([dist,dist**2,np.abs(memory['keys']-key),travel,travel.max(1),
            np.maximum(travel-.75,0.).sum(1),np.linalg.norm(excess,axis=1),rate,rate.max(1),
            np.linalg.norm(delta[:,:3],axis=1),np.linalg.norm(delta[:,3:],axis=1),
            abs(change).max(1),np.maximum(abs(change)-.32,0.).sum(1),current[:,1:3],
            desired[:,1:3],desired[:,3:],ticks,ticks-60*forecast[2]])
    return dict(values=strokes,features=fields,dist=dist,travel=travel.max(1))


def records(panel,slot,m,long,files):
    if panel<2:
        for index,p,w0,c,latch,tape in b.records(m,long,files):
            if index[0]==panel:
                yield index,p,w0,c,latch,0.
    else:
        yield from trial.records(panel-2,slot,m,long,files)


def run(panel,slot,core):
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body,tt1730_approach_history as opt
    from scripts.experimental import tt2054_live_policy as player
    start = process_time()
    files = {PLAN,Path(__file__),policy.DATA,policy.ROOT/'checks.json',player.BANK,body.MODEL,
             b.DATA,trial.ROOT/'results.json'}
    files.update(Path(o.__file__) for o in (trial,trial.cap,b,b.stand,policy,w,w.transfer.t,player,opt,long,s.D,s.A,s.C))
    assert all(digest(k)==h for k,h in _read(policy.ROOT/'checks.json')['pins'].items())
    arm = body.Arm()
    center = float(np.pi/2-np.arctan2(*arm.coef[-2:,1][::-1]))
    arm.coef[:3,0] += b.stand.DELTA
    with np.load(policy.DATA) as f,np.load(player.BANK) as v:
        mem = policy.encode(arm,f['keys'],f['strokes'])
        bank = dict(v)
    setup = s.L.setup
    scene = trial.cap.scene(panel-2,slot) if panel>=2 else nullcontext()
    with scene,patch.object(s.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = b.stand.setup(s)
    if panel>=2:
        for model in (a.model,sim.model):
            trial.cap.fixed.base.old.base.check(model,trial.cap.PANEL[panel-2].ANGLES[slot]/.06)
    saved = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for index,p,w0,c,latch,amount in records(panel,slot,m,long,files):
            tick = {k:np.asarray(v) for k,v in w0['ticks'][0].items()}
            forecast = opt.flight(tick['x'])
            if forecast[1]<=1.04:
                continue
            result = proposals(mem,forecast,center,tick['q'],tick['ref'],m.limits,amount)
            original = trial.cap.fixed.base.motion(player,tick,m.limits,bank,amount)
            u = np.vstack((original[None],policy.motion(tick['ref'],m.limits,result['values'])))
            assert u.shape==(62,32,5) and abs(u).max()<=.8
            obs = trial.measure(s,a,sim,c,latch,u)
            assert obs['survived'][0,4]==p['credit'][index[-1]]['legal']
            saved.append(dict(index=index,launch=p['card']['id'],forecast=forecast,amount=amount,**result,
                            **{k:obs[k] for k in ('tested','survived','approach','exit')}))
            print(panel,slot,len(saved),round(process_time()-start,2),flush=True)
    path = ROOT/f'shots-{panel}-{slot}.npz'
    np.savez_compressed(path,**{k:np.stack([r[k] for r in saved]) for k in saved[0]})
    files.add(path)
    _write(path.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()


def batch():
    # Import the long historical dependency tree once before any renderer or
    # world is created. Isolate the global scene in a fresh child for each grip.
    import multiprocessing as mp
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice,tt2054_live_policy,tt1432_long_cut
    assert len(os.listdir('/proc/self/task'))==1
    cores = sorted(os.sched_getaffinity(0))[:4]
    jobs = [(0,0),(1,0)]+[(group,slot) for slot in range(4) for group in (2,3)]
    todo = [(p,k,cores[i%len(cores)]) for i,(p,k) in enumerate(jobs)
            if not (ROOT/f'shots-{p}-{k}.json').exists()]
    if todo:
        with mp.get_context('fork').Pool(len(cores),maxtasksperchild=1) as pool:
            pool.starmap(run,todo,chunksize=1)


if __name__=='__main__':
    batch()
