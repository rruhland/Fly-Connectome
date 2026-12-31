"""CL2020. Offline gradient-free practice, never loaded by the public motor."""
from pathlib import Path
from time import process_time
import os

import numpy as np

from . import joint_reserve as motor
from . import small_wave_practice as prior, small_wave_diagnose as archive

c = archive.c
ROOT = Path("artifacts/cl2020_joint_reserve")
FIT = ROOT/"fit.npz"
SEED = 202000


def vocabulary():
    """Public pre-action posture on archived later drops, no contact information."""
    controls = archive.load(archive.ROOT/"weak.json.gz")["games"]["prior"]
    params = np.asarray(archive.load(archive.ROOT/"roster.json.gz")["weak"]["params"])
    records = [r for g in controls for r in g[1:]]
    p = params[:,1:].reshape(-1,192)
    u = np.asarray([r["command"] for r in records])
    q = c.Court(p).advance(u)[:,:,c.Q]
    # Encoder samples at the end of one interval are observations for the next.
    def before(x):
        return np.pad(x[:, :-1, 1:4], ((0,0),(1,0),(0,0)))
    active = np.stack([(np.arange(u.shape[1])>=r["start"])&(np.arange(u.shape[1])<r["end"])
                       for r in records])
    public = motor.posture(before(u)[active],np.rint(before(q)[active]))
    rng = np.random.default_rng(SEED)
    centers = [np.zeros(6)]
    while len(centers)<motor.K:
        distance = ((public[:,None]-centers)**2).sum(axis=2).min(axis=1)
        centers.append(rng.choice(public,p=distance/distance.sum()))
    for _ in range(32):
        assignment = ((public[:,None]-centers)**2).sum(axis=2).argmin(axis=1)
        centers = [public[assignment==k].mean(axis=0) for k in range(motor.K)]
    return np.stack(centers)


def practice_score(dense, u, on, world):
    grade = prior.work.prior.p.grade(dense,u,on)
    # Smooth training credit, separate from the sequence metric at assessment.
    i,t,k = np.nonzero((dense[:,:,:,c.CLOSING]>0)&on[:,:,None])
    h = dense[i,t,k]
    lift, vz, radius = h[:,c.LIFT], h[:,17], h[:,c.RADIUS]
    height = np.clip(vz,0.,1.15)**2/(2.*9.81)
    weight = ((lift-.012)/.12).clip(0.,1.)
    quality = weight*(.70*(height/.052).clip(0.,1.2)+.16*(lift/.24).clip(0.,1.2)
                      +.14*(1.-radius/.076))
    reward = np.zeros((len(u),on.shape[1]+2))
    reward[i,h[:,c.NUMBER].astype(int)] = quality
    q = dense[:,:,-1,c.Q]
    motion = np.stack([archive.audit.motion(np.pad(x,((0,0),(1,0),(0,0)))) for x in (u,q)])
    tail = world.advance(np.repeat(u[:,-1:],15,axis=1))
    joint = np.concatenate((world.start[:,None,c.Q],q,tail[:,:,c.Q]),axis=1)
    end = ((np.arange(on.shape[1])+1)*on).max(axis=1)
    held = joint[np.arange(len(u))[:,None],end[:,None]+np.arange(16)]
    path = np.linalg.norm(np.diff(held,axis=1),axis=2).sum(axis=1)
    return np.column_stack((grade,reward[:,2:4],motion[:,:,2].mean(axis=0),motion[1,:,3],path))


def play(pool, centers, gains):
    n,steps = pool.batch.errors.shape
    world = c.Court(pool.batch.params)
    sensor = prior.work.Side(pool.batch,world.start,pool.error)
    frame = motor.Frame(n,pool.state,centers,gains)
    sample = world.start
    ref = np.zeros((n,3))
    rate, prev = ref.copy(),ref.copy()
    cmd = np.zeros((n,5))
    logs = []
    for t in range(steps):
        gap,speed,on,offset,vx,fresh = sensor.read(t)
        obs = frame.read(pool.tilt,offset,vx,on & fresh)
        q = np.rint(sample[:,2:5])
        target = prior.earlier.law.target(prior.steering(),obs,pool.state)
        rate = frame.rates(pool.weights,ref,rate,q,q-prev,gap,speed,target,on)
        prev = q
        ref += rate
        cmd[:,1:4] = ref
        dense = world.step(cmd,dense=True)
        sensor.record(dense)
        logs.append((dense,cmd.copy(),on.copy()))
        sample = dense[:,-1]
    dense,u,on = (np.stack(x,axis=1) for x in zip(*logs))
    return practice_score(dense,u,on,world)


def value(result):
    n,strict,margin,cost,opening,repeat,jerk,turns,travel = np.moveaxis(result,-1,0)
    # Reward the next lift specifically. Charge for losing the first.
    score = (.43*n+.30*strict+.31*margin+.55*opening+1.85*repeat+.24*opening*repeat
             +1.85*(n>=2)+.75*(strict>=2)-.60*((n[0]>0)&(n==0))
             -.7*cost-.00020*jerk-.020*turns-.008*travel)
    return .75*score.mean(axis=-1)+.25*score.min(axis=-1)


def fit(epochs=110, offers=14, count=18):
    if FIT.exists():
        raise FileExistsError(FIT)
    t0 = process_time()
    rng = np.random.default_rng(SEED+1)
    centers = vocabulary()
    pool = prior.work.pool("practice",SEED+2,steps=36)
    mass = motor.amplitude(pool.state)
    ids = np.flatnonzero(mass>.50)
    likely = np.flatnonzero((mass>.64)&(pool.state[:,0]>.586))
    print("eligible",len(ids),len(likely),flush=True)
    es = prior.work.prior.p.train.Population(np.zeros(motor.DIM),np.random.default_rng(SEED+3),
                                              sigma=1.65,size=count)
    log,record = [],[]
    # A restart deterministically rebuilds the optimizer from its saved ranks.
    partial = ROOT/"practice.npz"
    resumed = np.load(partial) if partial.exists() else None
    previous = float(resumed["cpu"]) if resumed else 0.
    ranks = []
    for epoch in range(epochs):
        pick = np.r_[rng.choice(likely,offers//2),rng.choice(ids,offers-offers//2)]
        models = np.vstack([np.zeros(motor.DIM),es.mean,es.proposals()])
        record.append(es.mean.copy())
        if resumed and epoch<len(resumed["ranks"]):
            ranks.append(resumed["ranks"][epoch])
            log.append(resumed["log"][epoch])
            np.testing.assert_array_equal(record[-1],resumed["record"][epoch])
            es.update(ranks[-1])
            continue
        batch = prior.matched(pool,np.tile(pick,len(models)))
        scores = play(batch,centers,np.repeat(models,offers*3,axis=0))
        grades = scores.reshape(len(models),offers,3,-1)
        vals = value(grades)
        rank = ((vals[2:]-vals[0])/np.sqrt(.8+vals[2:].var(axis=0))).mean(axis=1)
        ranks.append(rank)
        log.append([epoch,es.scale,*vals[:2].mean(axis=1),*grades[:2,:,:,0].sum(axis=(1,2)),
                    *(grades[:2,:,:,0]>=2).sum(axis=(1,2))])
        es.update(rank)
        if epoch%8==0 or epoch+1==epochs:
            cpu = previous+process_time()-t0
            print(np.round(log[-1],3),round(cpu,1),flush=True)
            tmp = ROOT/"pending.npz"
            np.savez_compressed(tmp,log=log,ranks=ranks,record=record,centers=centers,gains=es.mean,
                                cpu=cpu,seed=SEED,epochs=epochs,offers=offers,count=count)
            os.replace(tmp,partial)
    if resumed:
        resumed.close()
    os.replace(partial,FIT)


if __name__=="__main__":
    fit()
