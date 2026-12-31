"""CL1968. Practice correcting the next active rise and joint timing."""
from time import process_time
import argparse
from pathlib import Path
import numpy as np

from . import rebound_error_active as learn, rebound_error_train as t
from . import rebound_error_sequence as seq

SOURCE = t.ROOT/"carry-196805.npz"


def evidence(trace):
    dense,cmd,active,h,v = trace
    n,steps = active.shape
    begin = active.argmax(axis=1)
    at = np.minimum(steps-1,begin[:,None]+np.arange(learn.m.WINDOW))
    i = np.arange(n)[:,None]
    j = np.maximum(0,at-1)
    ref = np.where(at[...,None]>0,cmd[i,j,1:4],0.)
    q = np.where(at[...,None]>0,np.rint(dense[i,j,-1,2:5]),0.)
    x,ok,_,_,z,seen,_,_ = learn.summarize(ref,q,h[i,at],v[i,at],True)
    valid = active.sum(axis=1)>=learn.m.WINDOW
    return x,ok&valid,z,seen&valid


def update(state,feedback):
    values,valid,active,seen = feedback
    if state is None:
        return (values*valid[:,None],valid.astype(int),active*seen[:,None],seen.astype(int))
    a,count,b,other = state
    return (*learn.evolve(a,count,values,valid),*learn.evolve(b,other,active,seen))


def episode(x,weights,state):
    _,trace = t.train.play(x,weights,trace=True)
    return seq.quality(*trace[:3]),update(state,evidence(trace))


def controls(prior,base,gain,state,mode):
    z,count,a,seen = state
    if mode=="constant":
        gain = gain.copy().reshape(len(z),learn.WIDTH,-1)
        gain[:,1:] = 0.
        a = np.tile([1.,0.],(len(z),1))
    w = learn.modify(prior,base,gain,z,a)
    return np.where((count>0)[:,None],w,prior)


def train(seed,mode="carry",iters=150,count=32,size=28,steps=40,sigma=.68,source=SOURCE):
    t0 = process_time()
    rng = np.random.default_rng(seed)
    source_data = np.load(source)
    prior,base = source_data["prior"],source_data["weights"]
    assert source_data["normalized"]
    es = t.train.Population(np.zeros(learn.SIZE),rng,size=size,sigma=sigma)
    history,waves = [],[]
    for epoch in range(iters):
        x,y,z = t.draw(rng,count,offers=3,ticks=steps)
        _,state0 = episode(x,prior,None)
        state = tuple(np.concatenate([s]*(size+1),axis=0) for s in state0)
        gain = np.repeat(np.vstack([es.mean,es.proposals()]),count,axis=0)
        u = controls(prior,base,gain,state,mode)
        first,updated = episode(y.repeat(size+1),u,state)
        u = controls(prior,base,gain,updated,mode)
        second,_ = episode(z.repeat(size+1),u,updated)
        raw = (.5*first+.5*second).reshape(-1,count)
        # Give more credit to movement on late responses, observable in q.
        focus = np.clip(1.-.60*state0[0][:,1],.35,1.85)
        delta = raw - raw.mean(axis=0)
        relative = delta/np.sqrt(.15+raw.var(axis=0))
        value = np.mean((raw+.3*relative)*focus,axis=1)
        history.append([epoch,raw[0].mean(),raw[1:].mean(),raw.mean(axis=1).max(),es.scale])
        waves.append(es.mean.copy())
        es.update(value[1:])
        if epoch%10==0 or epoch==iters-1:
            print("%03d mean %.3f population %.3f max %.3f sigma %.2f cpu %.2f" %
                  (*history[-1],process_time()-t0),flush=True)
    return dict(gain=es.mean,weights=base,prior=prior,waves=np.array(waves),history=np.array(history),
                cpu=process_time()-t0,mode=mode,seed=seed,source=str(source),normalized=True,
                count=count,steps=steps,population=size,sigma=sigma)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed",type=int)
    parser.add_argument("--mode",choices=("carry","constant"),default="carry")
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--iters",type=int,default=150)
    parser.add_argument("--count",type=int,default=32)
    parser.add_argument("--size",type=int,default=28)
    parser.add_argument("--steps",type=int,default=40)
    parser.add_argument("--sigma",type=float,default=.68)
    args = parser.parse_args()
    path = t.ROOT/f"active-{args.mode}-{args.seed}.npz"
    if path.exists():
        raise FileExistsError(path)
    result = train(**vars(args))
    with path.open("xb") as stream:
        np.savez_compressed(stream,**result)


if __name__=="__main__":
    main()
