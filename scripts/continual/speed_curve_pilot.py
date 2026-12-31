"""CL1981. Development on independent future simulated drops."""
import argparse
from time import process_time
import numpy as np
from . import speed_curve_practice as p


def table(rows,mode,seed,override=None):
    if mode in p.NAMES:
        return p.old_rates(rows,mode)
    kind = "constant" if mode=="constant" else "flat" if mode=="refit" else "curve"
    trained = np.load(p.ROOT/f"{kind}-{seed}.npz")
    state = p.samples(rows,"flat" if mode=="refit" else "carry" if mode in ("start","curve") else mode)
    coeff = p.learner.features(state,kind)
    weights = trained["start"] if mode=="start" else trained["gains"]
    if override is not None:
        weights = override
    return trained["prior"]+coeff@weights


def pilot(rows,modes,seed=198103,case=198132):
    start = process_time()
    x = p.offers(rows,case,steps=53)
    repeats = len(x.params)//len(rows)
    results = {}
    group = np.array([r["index"] for r in rows])
    for mode in modes:
        weights = table(rows,mode,seed)
        scores = p.group(x,np.repeat(weights,repeats,axis=0)).reshape(len(rows),repeats,4)
        results[mode] = scores
        n = scores[:,:,0]
        print(mode,"total",int(n.sum()),"runs",[(n>=k).sum().item() for k in (1,2,3,4)],
              "by family",[int(n[group==j].sum()) for j in range(8)],
              "triples",[int((n[group==j]>=3).sum()) for j in range(8)],flush=True)
    return dict(seed=seed,case=case,group=group,cpu=process_time()-start,**results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--modes",nargs="+",default=["reset","desk","body_fit","carry",
                                                       "start","curve","flat","reverse","raw","wrong"])
    parser.add_argument("--seed",type=int,default=198103)
    args = parser.parse_args()
    path = p.ROOT/f"{args.name}.npz"
    if path.exists():
        raise FileExistsError(path)
    result = pilot(p.bank.read(p.bank.PILOT)["rows"],args.modes,seed=args.seed)
    with path.open("xb") as out:
        np.savez_compressed(out,**result)


if __name__=="__main__":
    main()
