"""CL511. Bounded offline population search on rolling-player states."""
from pathlib import Path
from time import process_time
import os
import sys
import numpy as np
from . import rolling_cuts as cuts, local_effects as engine, rate_overflow as warning
from .rolling_cuts import worker, digest

ROOT = Path('artifacts/cl511_rolling_teacher')
BATCH = 32
ROUNDS = 4


def eligible(p,t,s):
    # A previous outgoing ball is a different intervention, outside this test.
    strikes = [e for e in p['events'] if e['kind']=='contact' and e['step']<=t]
    return bool(strikes and strikes[-1]['side']==-1 and not s['received'] and not s['latch']
                and any(e['kind']=='separation' and strikes[-1]['step']<=e['step']<=t for e in p['events']))


def basis(clock,n):
    # Smooth independent coordinates, each normalized to unit summed rate.
    at = np.arange(n)[:,None]
    center = np.array([.14*clock,.52*clock,clock-6,clock-1])
    width = np.array([.16*clock,.18*clock,3.,2.])
    z = np.exp(-.5*((at-center)/width)**2)
    return z/z.sum(0)


def movements(u,coeff,clock,stride):
    z = basis(clock,len(u))
    return np.clip(u+np.einsum('ij,bjk->bik',z,coeff)/stride,-.8,.8)


def loss(out):
    ap = out['approach']
    gap = np.linalg.norm(ap[:,1:4]-ap[:,4:7],axis=1)
    miss = 6.+np.nan_to_num(gap,nan=1.)*10.
    # Rank failures by closeness to a forward flight that clears the net
    # and descends near the middle. Only native awards count as solutions.
    dep = out['departure']
    v,x = dep[:,2:5],dep[:,5:8]
    dt = np.maximum(0.,(.72-x[:,1])/np.maximum(1.,v[:,1]))
    high = x[:,2]+dt*v[:,2]-5.5*dt**2
    wide = x[:,0]+v[:,0]*dt
    distance = abs(high-.78)+.4*abs(wide)+np.maximum(0.,2.-v[:,1])
    miss = np.where((dep[:,1]==1)&np.isfinite(distance),1.+np.minimum(4.,distance),miss)
    return np.where(out['award'].all(1),-1.,np.where(out['award'][:,0],0.,miss))


def search(run,u,clock,stride,uid):
    rng = np.random.default_rng([511,uid])
    scale = np.array([.20,.14,.09,.055])[:,None]
    center = np.zeros((4,5))
    found,logs = [],[]
    best = None
    for k in range(ROUNDS):
        noise = rng.standard_normal((BATCH,4,5))
        coeff = center+noise*scale*np.repeat([.25,.55,1.,1.7],BATCH//4)[:,None,None]
        candidates = movements(u,coeff,clock,stride)
        response = run(candidates)
        losses = loss(response)
        ok = response['award'].all(1)
        for i in np.flatnonzero(ok):
            dist = np.linalg.norm(candidates[i]-u)
            found.append((float(dist),k,int(i),coeff[i].tolist()))
        elite = np.argsort(losses,kind='stable')[:6]
        center = coeff[elite].mean(0)
        scale = np.maximum(.01,coeff[elite].std(0)*.85)
        logs.append(dict(legal=int(response['award'][:,0].sum()),stable=int(ok.sum()),
                         hit=int((response['approach'][:,18]==1).sum()),elite=elite.tolist(),
                         best_loss=float(losses.min())))
        if len(found)>=2:
            break
    return dict(steps=logs,solutions=sorted(found))


def original(train,p,t,r,lag):
    u = cuts.command(train,p,t+lag,r)
    if lag:
        u = np.vstack([np.array(p['actions'][t:t+lag])[:,:5],u])
    return u


def flag(train,r):
    key = np.r_[r['choice']['f'],r['choice']['key']]
    _,debt,hit = warning.overflow(warning.raw(*train,key),round(r['clock']))
    if hit and r['revision']['length']>4:
        return 'flex' if abs(debt[3])>1. else 'pan'
    return None


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (engine,engine.native,engine.native.source,engine.native.advance,
                 engine.native.advance.a,engine.access,engine.access.stand,t,t.A,long,face,warning,cuts))
    train = worker.training(files)
    rows = []
    a,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for lag in (0,cuts.LEAD):
                for s,p,tick,j,r,h in cuts.cases(slot,files,lag):
                    terminal = j==p['offers']-1
                    if lag and (not terminal or not eligible(p,tick,s)):
                        continue
                    uid = p['card']['id']
                    engine.access.relocate(a,s,hand,long,np.zeros(3))
                    assert not guard.violations(a.data,update=False)
                    u = original(train,p,tick,r,lag)
                    def branch(batch):
                        assert np.isfinite(batch).all() and abs(batch).max()<=.8
                        return engine.native.branch(t,long,a,sim,hand,s,14+lag,batch)
                    with engine.native.source.surface(a,sim,engine.LEVELS['regular']):
                        out = branch(u[None])
                        first = engine.measure(out,face)[0]
                        engine.check(p,j,first)
                        row = dict(id=uid,game=int(s['index'][0]),leg=j,lag=lag,control=first,flag=flag(train,r))
                        if terminal:
                            result = search(branch,u,r['clock']+lag,hand.limits[0,:5],uid)
                            row.update(result)
                            if result['solutions']:
                                winner = movements(u,np.array([result['solutions'][0][-1]]),r['clock']+lag,hand.limits[0,:5])
                                proof = branch(winner)
                                row['verified'] = engine.measure(proof,face)[0]
                                assert row['verified']['stable']
                            print(slot,lag,uid,j,first['hit'],len(result['solutions']),len(result['steps']),flush=True)
                    rows.append(row)
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
         pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
