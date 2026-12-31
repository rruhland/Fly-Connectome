"""Fresh paired acquisitions with finite sensitivity to small tracking errors."""
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import stop_margin137_train as previous
from .stop_margin137_train import (draw, quality, verify, run, ROOT, delivery, motor,
                  PROFILE, W, LENSES, lab, eligible)

PLAN = ROOT/"BOUNDED.md"
FIT = ROOT/"bounded.npz"
SEED = 2137250
SCHEDULE = (64,128,192)
# Last two features amplify the direction of error at larger total displacements.
SCALES = np.tile([.14,.12,.18,.16,.10,.11,.62,.35], 3)


def inputs(files):
    (_,_,w),_ = previous.read(files)
    files.update({PLAN, Path(__file__)})
    return w


def candidates(w, x):
    z = np.tile(w, (len(x), 1))
    z[:,48:] = SCALES*np.tanh(x)
    return z


def objective(x, goal):
    v = x[...,1]
    extra = sum(a*((v[-1]>=k) & (v<k)) for k,a in ((1,1.2),(2,1.8),(3,4.)))
    return previous.objectives(x, goal)-extra.mean(axis=(1,2))


def choose(x, goal):
    scores = objective(x, goal)[:-1]
    flags = np.array([eligible(x[[k,-1]]) for k in range(len(scores))])
    if goal=="gap" and flags.any():
        scores = np.where(flags, scores, -np.inf)
    return int(np.argmax(scores)), flags.tolist()


def fit():
    t = process_time()
    files = set()
    w = inputs(files)
    histories, options = [], []
    pops = [lab.bank.es.Population(np.zeros(motor.WIDTH), np.random.default_rng(SEED-1),
                                  .60,16) for _ in LENSES]
    for i in range(SCHEDULE[-1]):
        field = draw(SEED+i)
        summaries = []
        for pop,goal in zip(pops,LENSES,strict=True):
            coeff = np.vstack([pop.proposals(), pop.mean, np.zeros(motor.WIDTH)])
            players = candidates(w, coeff)
            y = run(field, players)
            scores = objective(y, goal)
            pop.update(scores[:-2])
            summaries.append([scores[-2], scores[-1], pop.scale, *[float(z[...,25].mean()) for z in y[-2:]],
                        *[float((z[...,1]>=k).sum()) for k in (2,3) for z in y[-2:]]])
        histories.append(summaries)
        if (i+1)%32==0:
            print(i+1, round(process_time()-t,1), np.round(np.mean(histories[-32:],0),2).tolist(),flush=True)
        if i+1 in SCHEDULE:
            pair = candidates(w, [pop.mean for pop in pops])
            options.extend((pair,.5*(pair+w)))
    weights = np.asarray(options)
    players = np.vstack([weights.reshape(-1,W),w])
    x = np.concatenate([run(draw(SEED+300+i,16,6,True), players) for i in range(20)],axis=1)
    groups = [x[[*range(j,len(x)-1,2),-1]] for j in (0,1)]
    chosen,flags = zip(*(choose(a,name) for a,name in zip(groups,LENSES,strict=True)))
    for k,y in enumerate(x):
        r = quality(y)
        print(k,r["count"],r["total"],np.round(np.array(r["motion"])[[3,5,9,10,13]],2),flush=True)
    print("selected",chosen,flags,flush=True)
    with FIT.open("xb") as f:
        np.savez_compressed(f, history=histories, candidates=weights, validation=x, chosen=chosen, flags=flags,
                            old=w, pins=json.dumps(delivery.pins(files)), cpu=process_time()-t)


def read(files):
    w = inputs(files)
    with np.load(FIT, allow_pickle=False) as f:
        assert delivery.pins(files)==json.loads(str(f["pins"]))
        files.add(FIT)
        np.testing.assert_array_equal(w,f["old"])
        x = f["validation"]
        assert len(f["history"])==SCHEDULE[-1]
        assert x.shape == (13,320,6,previous.OUT)
        found = []
        for j,name in enumerate(LENSES):
            selected,ok = choose(x[[*range(j,len(x)-1,2),-1]],name)
            assert f["chosen"][j]==selected and f["flags"][j].tolist()==ok
            out = f["candidates"][selected,j]
            assert np.all(abs(out[48:]) <= SCALES)
            np.testing.assert_array_equal(out[:48],w[:48])
            found.append(out)
        return (*found,w),float(f["cpu"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("use assertions")
    if not FIT.exists():
        fit()
    read(set())
