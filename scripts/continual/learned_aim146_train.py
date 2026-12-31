"""Use paired physical interventions to locate a useful optical set point."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import learned_aim146_check as check
from .learned_aim146_lab import (prior, inputs, sample, read, delivery, ROOT)

PRACTICE = ROOT/"practice.npz"
FIT = ROOT/"fit.json"
LEVELS = (0,-16,-8,8,16)
SEED = 2146100


def parameters(files):
    pins = json.loads(check.CHECK.read_bytes())["pins"]
    assert pins == delivery.pins(map(Path,pins))
    files.update({Path(__file__), Path(check.__file__), check.CHECK, *map(Path,pins)})
    return inputs(files)


def practice(d, weights, name, level):
    n,m = d.p.shape[:2]
    memory = np.zeros((n,10))
    target = np.full((n,3),level)
    history = []
    for j in range(m):
        scores,tapes = sample(d,j,weights,name,target,memory)
        flow = [read(rows) for rows in tapes]
        speed = [.0 if x is None else x.after for x in flow]
        observed = [x is not None for x in flow]
        achieved = tapes[:,0,8:11]+target
        history.append(np.column_stack((scores[:,1],speed,observed,achieved)))
    return np.stack(history,axis=1)


def utility(k):
    return np.minimum(8,k)+(k>=2)+2*(k>=3)


def fit(z):
    """Neutral outcome of a matched practice offer identifies effect modification.

    Subtract the neutral observation from the paired intervention for each
    physical offer. Missing treatment observations are not assigned zero speed.
    """
    k = z[...,0]
    observed = z[...,2].astype(bool)
    u = utility(k)
    x = z[...,3:].mean(axis=-1)
    speed = z[...,1]
    seen = observed[0] & observed
    assert not x[0].any()
    paired = seen & (abs(x) > 0.)
    reach = x[paired]
    change = (speed-speed[0])[paired]
    beta = float((reach@change)/(reach@reach))
    valid = observed[0]
    design = np.stack((x,x*x,x*speed[0]),axis=-1)
    y = u-u[0]
    idx = np.broadcast_to(valid,y.shape)
    coef = np.linalg.lstsq(design[idx],y[idx],rcond=None)[0]
    aim = float(-coef[0]/coef[2]) if coef[2] else None
    supported = bool(.001 < beta < .05 and coef[2] < 0 and coef[1] < 0
                     and aim is not None and abs(aim) <= .22)
    if not .001 <= beta <= .05:
        raise ValueError("no usable speed response")
    best = int(np.argmax(u.sum(axis=(1,2))))
    return dict(aim=aim if supported else 0., supported=supported, unconstrained=aim, slope=beta,
                constant=LEVELS[best], coefficients=coef.tolist(),
                rmse=float(np.sqrt(np.mean((change-beta*reach)**2))),
                offers=int(k[0].size), seen=int(valid.sum()), paired=int(paired.sum()),
                levels=list(LEVELS), grades=u.sum(axis=(1,2)).tolist(),
                counts=[(k>=j).sum(axis=(1,2)).tolist() for j in (1,2,3,4,8)])


def main():
    start = process_time()
    files = set()
    models = parameters(files)
    tapes = {}
    output = {}
    for name, weights in models.items():
        records = []
        for i in range(8):
            d = prior.sample(SEED+i,16,4)
            records.append(np.stack([practice(d,weights,name,t) for t in LEVELS]))
        tapes[name] = np.concatenate(records,axis=1)
        output[name] = fit(tapes[name])
        print(name,output[name],flush=True)
    with PRACTICE.open("xb") as f:
        np.savez_compressed(f,**tapes)
    with FIT.open("x") as f:
        json.dump(dict(results=output, pins=delivery.pins(files|{PRACTICE}),
                       cpu=process_time()-start), f,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
