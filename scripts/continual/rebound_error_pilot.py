"""CL1968. Fast delayed-camera pilot and paired diagnostics."""
from time import process_time
import json
import argparse
import numpy as np

from . import rebound_error_train as t, rebound_error as memory
from . import field_court as c, field_rates_score as score


def grade(drops,weights, full=False, normalized=False):
    _, (dense, u, active, h, v) = t.train.play(drops, weights, trace=True)
    z,ok,rise,impulse = t.extract(dense,u,active,h,v,normalized=normalized)
    obs = np.maximum(0,active.argmax(axis=1))
    velocity = np.diff(u,axis=1,prepend=0.)
    change = np.diff(velocity,axis=1,prepend=0.)
    assert np.max(np.abs(change[active]),initial=0)<=4
    stop = np.max((np.arange(u.shape[1])+1)*active,axis=1)
    run = np.zeros((len(u),2),dtype=int)
    for i, data in enumerate(dense):
        hits = c.contacts(data[:stop[i]])
        run[i] = score.sequence(hits),score.sequence(hits,.05)
    motion = score.motion(dense[:,:,-1,c.Q])
    return dict(run=run, state=z, valid=ok, rise=rise, motion=motion, start=obs, command=u if full else [])


def run(path,modes,seed=196800,n=384,offers=5):
    data = np.load(path)
    prior = data["prior"]
    bank = data["weights"]
    rng = np.random.default_rng(seed)
    drops = t.draw(rng,n,offers=offers,ticks=55)
    stats = {}
    for mode in modes:
        state = np.zeros((n,3))
        seen = np.zeros(n,dtype=bool)
        entries = []
        for x in drops:
            if mode in score.MOTORS:
                w = np.load(score.MOTORS[mode])["weights"]
            else:
                w = memory.modify(prior,bank,state)
                if mode!="constant":
                    w[~seen] = prior
            out = grade(x,w,normalized=bool(data.get("normalized",False)))
            valid = out["valid"]
            rate = np.where(seen,.60,1.)
            if mode=="last":
                rate[:] = 1.
            if mode=="first":
                rate[seen] = 0.
            if mode in ("frozen","constant"):
                rate[:] = 0.
            state += (rate*valid)[:,None]*(out["state"]-state)
            if mode=="wrong":
                state[valid] *= -1.
            if mode=="no_ball":
                state[:,0] = 0.
            if mode=="no_body":
                state[:,1:] = 0.
            seen |= valid
            entries.append(out)
        stats[mode] = {k: np.stack([e[k] for e in entries],axis=1) for k in entries[0] if k!="command"}
        r = stats[mode]["run"][:,:,0]
        print(mode,"powers",r.sum(),"by offer",r.sum(axis=0),"runs",
              [(r>=j).sum().item() for j in (1,2,3,4,8)],"turns",round(stats[mode]["motion"][:,:,3].mean(),2),flush=True)
    return stats,drops


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--modes",nargs="+",default=["broad","desk","quick","carry","frozen","wrong","no_ball","no_body"])
    parser.add_argument("--n",type=int,default=384)
    parser.add_argument("--seed",type=int,default=196800)
    parser.add_argument("--offers",type=int,default=5)
    parser.add_argument("--save")
    args = parser.parse_args()
    t0 = process_time()
    result,_ = run(args.path,args.modes,args.seed,args.n,args.offers)
    if args.save:
        with (t.ROOT/f"{args.save}.npz").open("xb") as out:
            np.savez_compressed(out,cpu=process_time()-t0,seed=args.seed,source=args.path,
                                **{f"{key}_{field}":arr for key,values in result.items() for field,arr in values.items()})


if __name__=="__main__":
    main()
