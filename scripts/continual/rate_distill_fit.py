"""CL1944. Match motor practice while varying the available past information."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

from . import opening_memory_fit as base, rate_distill as actor
from .opening_memory_fit import body, old, pair, train, sessions, films, study

ROOT = Path("artifacts/cl1944_rate_distill")
RESULT = ROOT/"results.json.gz"
ROLES = ("constant","adaptive")


def model(k):
    return ROOT/(k+".json.gz")


def inputs():
    return [ROOT/"PROTOCOL.md",Path(__file__),Path(base.__file__),Path(actor.__file__),base.MODEL,
            *base.inputs()]


def prepare(stack,files):
    pre = np.array(pair.read(old.MODEL)["models"]["broad"]["w"])
    early = np.array(pair.read(base.MODEL)["early"])
    delay = study.model(early[:2],"delay")
    cpp,probe = pair.run.CPP,pair.probe
    histories,conditions = [],[]
    for j,c in enumerate((None,early,delay)):
        stack.enter_context(patch.object(pair.run,"CPP",cpp))
        stack.enter_context(patch.object(pair,"probe",probe))
        engine = stack.enter_context(body.runtime(c))
        batch,play,sim = base.practice(files,c,engine,pre)
        for i,film,e in batch:
            p, = e["p"]
            if j==2:
                p[106] = 0.
            u,q = play(p,e,e["broad"][None],e["state"][None].copy())
            e["ref"] = train.metrics(e,q,u,film)[:,0]
            start,stop = e["r"]["start"],e["stop"]
            histories.append((e["horizon"],np.diff(u[0,start-1:stop,1:4],axis=0)))
        conditions.append((batch,play,sim))
    return actor.imitate(histories),conditions


def learn(start,conditions,role):
    assert role in ROLES
    rng = np.random.default_rng(194401)
    scale = np.repeat([2.8,2.8,2.8,1.65,1.6,1.6],actor.N)
    if role=="constant":
        scale[-2*actor.N:] = 0.
    mean = start.copy()
    std = scale.copy()
    pool = [mean]
    for t in range(45):
        z = rng.normal(size=(20,len(mean)))
        z[:,:3*actor.N] = (.70*z[:,:3*actor.N]+.71*np.tile(rng.normal(size=(20,actor.N)),(1,3)))
        pop = np.vstack([pool[-1],mean,mean+z*std,mean-z*std]).clip(-16.,16.)
        shift = int(rng.choice([-4,0,4]))
        data = np.mean([base.assess(c,pop,shift) for c in conditions],0)
        top = pop[np.argsort(-data[0],kind="stable")[:9]]
        pool.append(top[0])
        mean = .75*top.mean(0)+.25*mean
        std = np.maximum(.075*scale,.59*top.std(0)+.41*std)
        if t%6==0:
            print(t,data[:,data[0].argmax()].round(3),pair.cpu(),flush=True)
    params = np.stack(pool)
    stats = np.mean([base.assess(c,params,j) for c in conditions for j in (-6,-3,0,3,6)],axis=0)
    k = stats[0].argmax()
    print(role,k,stats[:,k],pair.cpu(),flush=True)
    return dict(w=params[k],stats=stats,index=int(k),pool=params)


def main(role):
    files = inputs()
    with ExitStack() as stack,patch.object(base.actor,"apply",actor.apply):
        initial,conditions = prepare(stack,files)
        result = learn(initial,conditions,role)
    sessions.base.write(model(role),dict(model=result,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main(sys.argv[1])
