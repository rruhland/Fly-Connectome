"""Small responsive development sets. No held-out camera data here."""
from time import process_time
import json
import argparse
import numpy as np
from . import rebound_error_train as t, rebound_error_transfer as replay, rebound_error as m


def run(path, modes, seed=196804, n=16, offers=6):
    rng = np.random.default_rng(seed)
    data = np.load(path)
    seq = t.draw(rng,n,offers,60)
    out = {key:[] for key in modes}
    for i in range(n):
        live = {}
        for key in modes:
            if key in t.score.MOTORS:
                prior = np.load(t.score.MOTORS[key])["weights"]
                live[key] = m.Memory(prior,data["weights"],"reset")
            else:
                live[key] = m.Memory(data["prior"],data["weights"],key)
            out[key].append([])
        for j,x in enumerate(seq):
            cache = {}
            for key in modes:
                w = live[key].weights()
                if w.tobytes() not in cache:
                    r = replay.trial(w,x.params[i],100*seed+10*i+j,100*seed+10*i,
                                     changed=i%4==2,normalized=bool(data.get("normalized",False)))
                    replay.verify(r)
                    cache[w.tobytes()] = r
                row = cache[w.tobytes()]
                live[key] = replay.update(live[key],row)
                out[key][-1].append(row)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--modes",nargs="+",default=["reset","carry","body","wrong"])
    parser.add_argument("--n",type=int,default=16)
    parser.add_argument("--seed",type=int,default=196804)
    parser.add_argument("--offers",type=int,default=6)
    parser.add_argument("--save")
    args = parser.parse_args()
    t0 = process_time()
    result = run(args.path,args.modes,args.seed,args.n,args.offers)
    stats = {}
    for mode,row in result.items():
        flat = [j for x in row for j in x]
        stats[mode] = {k:np.array([r[k] for r in flat]).reshape((args.n,args.offers,-1)) for k in
                       ("active","power","strict","measured","issued","coast")}
        s = stats[mode]["power"][:,:,0]
        print(mode,sum(r["active"] for r in flat),sum(r["evidence"] is not None for r in flat),
              s.sum(),[(s>=k).sum().item() for k in (1,2,3,4)],s.sum(axis=0),
              np.mean(stats[mode]["measured"],axis=(0,1)).round(2),flush=True)
    if args.save:
        with (t.ROOT/f"{args.save}.npz").open("xb") as out:
            np.savez_compressed(out,cpu=process_time()-t0,seed=args.seed,source=args.path,
                                **{f"{key}_{field}":arr for key,values in stats.items() for field,arr in values.items()})


if __name__=="__main__":
    main()
