"""CL1968. Responsive motor learning through successive public corrections."""
from time import process_time
import argparse
import numpy as np

from . import rebound_error as m, rebound_error_train as t, field_court as c


def quality(dense,cmd,active):
    """Practice-only smooth height credit with finite time and movement costs."""
    n,steps = active.shape
    end = np.max((np.arange(steps)+1)*active,axis=1)
    i,j,k = np.nonzero(dense[:,:,:,c.CLOSING]>0)
    hits = dense[i,j,k]
    number = hits[:,c.NUMBER].astype(int)
    v = np.maximum(0.,hits[:,17])
    apex = np.clip((end[i]-j-(k+1)/22)/30.,0.,v/9.81)
    rise = np.maximum(0.,apex*(v-4.905*apex)-v/1200.)
    lift = hits[:,c.LIFT]
    height = ((rise-.031)/.023).clip(0.,1.)
    speed = ((lift-.015)/.08).clip(0.,1.)
    margin = ((rise-.042)/.008).clip(0.,1.)*((lift-.03)/.04).clip(0.,1.)
    credit = .58*height*speed+.42*margin
    value = (.10*np.minimum(rise/.06,1.35)+.14*(lift/.26).clip(-.15,1.)
             +.08*(1.-(hits[:,c.RADIUS]/.076)**2).clip(0.,1.)+1.40*credit)
    table = np.zeros((2,n,steps+1))
    table[0,i,number] = value
    table[1,i,number] = credit
    powers = table[0,:,2:7]
    powers[:,1:] *= np.cumprod(.12+.88*table[1,:,2:6],axis=1)
    work = powers@np.array([1.10,1.2,1.2,.9,.65])
    # Charge rapid commands and avoid learning to end with a large velocity.
    v = np.diff(cmd[:,:,1:4],axis=1,prepend=0.)
    a = np.diff(v,axis=1,prepend=0.)
    jerk = np.diff(a,axis=1,prepend=0.)
    movement = .00016*(a*a).mean(axis=2).sum(axis=1)
    movement += .00015*(jerk*jerk).mean(axis=2).sum(axis=1)
    movement += .00008*(v*v).mean(axis=2).sum(axis=1)
    at = np.maximum(end[:,None]-np.array([1,2,3]),0)
    movement += .0018*np.mean(v[np.arange(n)[:,None],at]**2,axis=(1,2))
    return work-movement


def step(x,prior,theta,state,mode):
    if mode=="fixed":
        state = np.zeros_like(state)
    elif mode=="body":
        state = state.copy()
        state[:,0] = 0.
    weights = m.modify(prior,theta,state)
    _, trace = t.train.play(x,weights,trace=True)
    z,valid,_,_ = t.extract(*trace,normalized=True)
    scores = quality(*trace[:3])
    return scores, np.where(valid[:,None],state+.6*(z-state),state)


def train(seed, mode="carry", iters=160,count=32,size=28,steps=38,sigma=.9,start=t.BASE):
    t0 = process_time()
    rng = np.random.default_rng(seed)
    prior = np.load(start)["weights"]
    init = np.zeros(4*len(prior))
    es = t.train.Population(init,rng,size=size,sigma=sigma)
    history,waves = [],[]
    for epoch in range(iters):
        x,y,z = t.draw(rng,count,offers=3,ticks=steps)
        evidence = t.exposure(x,prior,normalized=True)[0]
        state = np.tile(evidence,(size+1,1))
        theta = np.repeat(np.vstack([es.mean,es.proposals()]),count,axis=0)
        first,updated = step(y.repeat(size+1),prior,theta,state,mode)
        second,_ = step(z.repeat(size+1),prior,theta,updated,mode)
        raw = (.5*first+.5*second).reshape(-1,count)
        centered = raw - raw.mean(axis=0)
        normalized = centered/np.sqrt(.15+raw.var(axis=0))
        value = raw.mean(axis=1) + .3*normalized.mean(axis=1)
        history.append([epoch,raw[0].mean(),raw[1:].mean(),raw.mean(axis=1).max(),es.scale])
        waves.append(es.mean.copy())
        es.update(value[1:])
        if epoch%10==0 or epoch==iters-1:
            print("%03d mean %.3f population %.3f max %.3f sigma %.2f cpu %.2f" %
                  (*history[-1],process_time()-t0),flush=True)
    return dict(weights=es.mean,prior=prior,waves=np.array(waves),history=np.array(history),
                cpu=process_time()-t0,mode=mode,seed=seed,start=str(start),normalized=True,
                count=count,steps=steps,population=size,sigma=sigma)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed",type=int)
    parser.add_argument("--mode",choices=("carry","fixed","body"),default="carry")
    parser.add_argument("--start",type=t.Path,default=t.BASE)
    parser.add_argument("--iters",type=int,default=160)
    parser.add_argument("--count",type=int,default=32)
    parser.add_argument("--size",type=int,default=28)
    parser.add_argument("--steps",type=int,default=38)
    parser.add_argument("--sigma",type=float,default=.9)
    args = parser.parse_args()
    path = t.ROOT/f"{args.mode}-{args.seed}.npz"
    if path.exists():
        raise FileExistsError(path)
    result = train(**vars(args))
    with path.open("xb") as stream:
        np.savez_compressed(stream,**result)


if __name__=="__main__":
    main()
