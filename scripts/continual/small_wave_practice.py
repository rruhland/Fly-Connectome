"""CL2011. Feedback fit on responsive delayed pinhole observations."""
from time import process_time
from functools import lru_cache

import numpy as np

from . import small_wave as motor
from . import edge_return_fit as earlier
from .small_wave_diagnose import ROOT, audit, c, SIGNS

work = earlier.work
SEED = 201100
FIT = ROOT/"fit.npz"


@lru_cache(maxsize=1)
def steering():
    with np.load(earlier.archive("all")) as data:
        return data["gains"]


def play(data, adjust):
    n,steps = data.batch.errors.shape
    world = c.Court(data.batch.params)
    view = work.Side(data.batch,world.start,data.error)
    frame = motor.Frame(n,adjust,data.state)
    sample = world.start
    ref = np.zeros((n,3))
    rate = ref.copy()
    prev = ref.copy()
    cmd = np.zeros((n,5))
    logs = []
    for t in range(steps):
        gap, speed, on, offset, vx, fresh = view.read(t)
        obs = frame.read(data.tilt, offset, vx, on & fresh)
        q = np.rint(sample[:,2:5])
        target = earlier.law.target(steering(),obs,data.state)
        rate = frame.rates(data.weights, ref, rate, q, q-prev, gap, speed, target, on)
        prev = q
        ref = ref+rate
        cmd[:,1:4] = ref
        dense = world.step(cmd,dense=True)
        view.record(dense)
        logs.append((dense,cmd.copy(),on.copy()))
        sample = dense[:,-1]
    dense, u, on = (np.stack(x,axis=1) for x in zip(*logs))
    grade = work.prior.p.grade(dense,u,on)
    motion = np.stack([audit.motion(np.pad(x, ((0,0),(1,0),(0,0)))) for x in
                       (u,dense[:,:,-1,c.Q])])
    # Keep each last command fixed after expiry and sample another 500 ms.
    tail = world.advance(np.repeat(u[:,-1:], 15, axis=1))
    face = np.concatenate((world.start[:,None,c.FACE], dense[:,:,-1,c.FACE],
                           tail[:,:,c.FACE]), axis=1)
    end = ((np.arange(steps)+1)*on).max(axis=1)
    hold = face[np.arange(n)[:,None], end[:,None]+np.arange(16)]
    travel = np.linalg.norm(np.diff(hold,axis=1),axis=2).sum(axis=1)*1000.
    extra = np.column_stack((motion[:,:,2].mean(axis=0), motion[1,:,3], travel))
    return np.column_stack((grade, extra))


def matched(data, ids):
    # Last index runs across the three matched settling perturbations.
    batch = data.take(np.repeat(ids, 3))
    batch.batch.params[:,106] = np.tile(SIGNS, len(ids))
    return batch


def quality(scores):
    powers, strict, margin, cost, jerk, turns, travel = np.moveaxis(scores, -1, 0)
    ordinary = powers[0]
    utility = .53*powers+.43*strict+.55*margin-1.1*cost-.00025*jerk-.016*turns-.008*travel
    for level, gain, loss in ((1,.8,.8),(2,.8,.5),(3,.5,.5)):
        utility += gain*(powers>=level)-loss*((ordinary>=level)&(powers<level))
    return .60*utility.mean(axis=-1)+.40*utility.min(axis=-1)


def practice(epochs=76, offers=14, count=16):
    t0 = process_time()
    rng = np.random.default_rng(SEED)
    pool = work.pool("practice", SEED, steps=40)
    candidates = np.flatnonzero(motor.strength(pool.state)>.2)
    weak = candidates[motor.strength(pool.state[candidates])>.65]
    print("candidates", len(candidates), len(weak), flush=True)
    search = work.prior.p.train.Population(motor.initial(), np.random.default_rng(SEED+1),
                                           sigma=.58, size=count)
    history, trace = [], []
    for epoch in range(epochs):
        ids = np.r_[rng.choice(weak, offers//2), rng.choice(candidates, offers-offers//2)]
        proposals = np.vstack([np.zeros(motor.DIM), search.mean, search.proposals()])
        batch = matched(pool, np.tile(ids, len(proposals)))
        weights = np.repeat(proposals, offers*3, axis=0)
        result = play(batch,weights).reshape(len(proposals),offers,3,-1)
        scores = quality(result)
        trace.append(search.mean.copy())
        rank = np.mean((scores[2:]-scores[0])/np.sqrt(.55+scores[2:].var(axis=0)),axis=1)
        search.update(rank)
        history.append([epoch, search.scale, *scores[:2].mean(axis=1),
                        *result[:2,:,:,0].mean(axis=(1,2))])
        if epoch%10==0 or epoch+1==epochs:
            print(np.round(history[-1],3), round(process_time()-t0,1), flush=True)
    return dict(gains=search.mean, waves=trace, history=history, seed=SEED, offers=offers, size=count,
                epochs=epochs, cpu=process_time()-t0)


if __name__=="__main__":
    results = practice()
    with FIT.open("xb") as stream:
        np.savez_compressed(stream, **results)
