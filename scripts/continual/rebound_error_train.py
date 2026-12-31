"""CL1968. Derivative-free training on paired responsive releases only."""
import argparse
from pathlib import Path
from time import process_time
import numpy as np

from . import field_rates_train as train, field_rates_score as score, field_drops as d
from . import rebound_error as memory

ROOT = Path("artifacts/cl1968_rebound_error")
BASE = score.MOTORS["broad"]


def draw(rng, count, offers=2, ticks=40):
    """Persistent arm, material and camera. New arrivals and observation noise."""
    modes = rng.random(count)
    groups = ["desk","broad","lively","quick"]
    assigned = np.digitize(modes,[.42,.70,.90])
    data = d.draw(rng,count*offers,ticks,"desk")
    p = data.params.reshape(count,offers,-1)
    for i,group in enumerate(groups[1:],start=1):
        ix = np.where(assigned==i)[0]
        if len(ix):
            alt = d.draw(rng,len(ix)*offers,ticks,group)
            p[ix] = alt.params.reshape(len(ix),offers,-1)
    # Deliberately cross the rebound law and arm response in training.
    p[:,0,109] = rng.uniform(.53,.79,count)
    p[:,:,:115] = p[:,:1,:115]
    p[:,:,121:138] = p[:,:1,121:138]
    p[:,:,141:] = p[:,:1,141:]
    for x in (data.delay,data.scale):
        x.reshape(count,offers)[:] = x[::offers,None]
    return [take(data,slice(j,None,offers)) for j in range(offers)]


def take(data,ix):
    return d.Drops(*(x[ix] for x in (data.params,data.delay,data.scale,data.errors)))


def exposure(drops,weights,*,normalized=False):
    _, (dense, cmd, active, h, v) = train.play(drops, weights, trace=True)
    return extract(dense, cmd, active, h, v, normalized=normalized)


def extract(dense, cmd, active, h, v, *, normalized=False):
    n,steps = active.shape
    begin = active.argmax(axis=1)
    at = np.minimum(steps-1,begin[:,None]+np.arange(memory.WINDOW))
    lanes = np.arange(n)[:,None]
    prior = np.maximum(0,at-1)
    ref = np.where(at[...,None]>0,cmd[lanes,prior,1:4],0.)
    q = np.where(at[...,None]>0,np.rint(dense[lanes,prior,-1,2:5]),0.)
    z,seen,rise,impulse = memory.encode(ref,q,h[lanes,at],v[lanes,at],normalized=normalized)
    seen &= active.sum(axis=1)>=memory.WINDOW
    return np.where(seen[:,None],z,0.),seen,rise,impulse


def fit(seed, *, iters=130, count=32, size=30, steps=36, sigma=1., conditional=True, start=BASE):
    start_time = process_time()
    rng = np.random.default_rng(seed)
    prior = np.load(start)["weights"]
    init = np.zeros(4*len(prior))
    population = train.Population(init,rng,size=size,sigma=sigma)
    history,waves = [],[]
    for epoch in range(iters):
        before, after = draw(rng,count,ticks=steps)
        state,valid,_,_ = exposure(before,prior)
        if not conditional:
            state[:] = 0.
        theta = np.vstack([population.mean,population.proposals()])
        weights = memory.modify(prior,np.repeat(theta,count,axis=0),np.tile(state,(size+1,1)))
        quality = train.play(after.repeat(size+1),weights).reshape(size+1,count)
        value = quality.mean(axis=1)
        history.append([epoch,value[0],value[1:].mean(),value.max(),population.scale,valid.mean()])
        waves.append(population.mean.copy())
        population.update(value[1:])
        if epoch%10==0 or epoch==iters-1:
            print("%03d mean %.3f population %.3f max %.3f sigma %.2f seen %.2f cpu %.2f" %
                  (*history[-1],process_time()-start_time),flush=True)
    return dict(weights=population.mean,prior=prior,waves=np.array(waves),history=np.array(history),
                cpu=process_time()-start_time,conditional=conditional,seed=seed,start=str(start),
                count=count,steps=steps,population=size,sigma=sigma)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed",type=int)
    parser.add_argument("--start",type=Path,default=BASE)
    parser.add_argument("--iters",type=int,default=130)
    parser.add_argument("--count",type=int,default=32)
    parser.add_argument("--size",type=int,default=30)
    parser.add_argument("--steps",type=int,default=36)
    parser.add_argument("--sigma",type=float,default=1.)
    parser.add_argument("--fixed",dest="conditional",action="store_false")
    args = parser.parse_args()
    kind = "carry" if args.conditional else "fixed"
    path = ROOT/f"{kind}-{args.seed}.npz"
    if path.exists():
        raise FileExistsError(path)
    result = fit(**vars(args))
    with path.open("xb") as stream:
        np.savez_compressed(stream,**result)


if __name__=="__main__":
    main()
