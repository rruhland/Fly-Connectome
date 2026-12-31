"""CL2002. Equal exposure adaptation and prior-only coefficient practice."""
from pathlib import Path
from time import process_time
from functools import lru_cache
import sys
import numpy as np

from . import small_excursion_practice as work
from .small_excursion_practice import ROOT, learn, motor

SEED = 200203
ONLINE = ROOT/"during.npz"


def path(kind):
    return ROOT/f"{kind}-{SEED}.npz"


def reward(g,prior):
    n,strict,margin,effort = np.moveaxis(g,-1,0)
    value = .60*n+.43*strict+.38*margin-1.1*effort
    for stage,score,penalty in ((1,1.1,1.2),(2,.52,.33),(3,.66,.31)):
        value += score*(n>=stage)-penalty*((prior[:,0]>=stage)&(n<stage))
    return value


def init(data,conditional):
    score = reward(data["grades"],data["grades"][0])
    teachers = data["donors"]
    x = data["features"] if conditional else np.ones((score.shape[1],1))
    weights = (x**1.5).T
    index = np.argmax(weights@score.T,axis=1)
    start = teachers[index].copy()
    return start,x,index


def fit(kind,epochs=112,count=48,size=20):
    start = process_time()
    data = dict(np.load(work.BANK))
    batch = work.cohort()
    mean,x,index = init(data,kind=="prediction")
    print(kind,"initial",index,flush=True)
    rng = np.random.default_rng(SEED)
    searches = [work.old.prior.p.train.Population(w,np.random.default_rng(SEED+37*(i+1)),
                sigma=.61,size=size) for i,w in enumerate(mean)]
    history,trace = [],[]
    for epoch in range(epochs):
        ix = rng.integers(batch.lane.size,size=count)
        alpha = x[ix]
        values = np.stack([np.vstack([o.mean,o.proposals()]) for o in searches],axis=1)
        trace.append(values[0].copy())
        g = batch.take(np.tile(ix,size+1))
        w = np.einsum("nk,bkj->bnj",alpha,values).reshape((size+1)*count,-1)
        results = work.play(g,w).reshape(size+1,count,4)
        quality = reward(results,data["grades"][0,ix])
        norm = (quality-quality.mean(axis=0))/np.sqrt(.65+quality.var(axis=0))
        local = norm[1:]@alpha
        for j,o in enumerate(searches):
            if alpha[:,j].sum()>.35 and local[:,j].std()>1.e-4:
                o.update(local[:,j])
        history.append([quality[0].mean(),quality[1:].mean(),results[0,:,0].mean(),
                        np.mean([o.scale for o in searches])])
        if epoch%20==0 or epoch+1==epochs:
            print(kind,epoch,np.round(history[-1],3),round(process_time()-start,2),flush=True)
    return dict(kind=kind,initial=mean,source=index,gains=np.stack([o.mean for o in searches]),
                history=np.array(history),waves=np.array(trace),seed=SEED,count=count,size=size,
                cpu=process_time()-start)


def during():
    """Same-drop alternative after six observed reference/encoder intervals."""
    start = process_time()
    weights = np.load(path("constant"))["gains"][0]
    inputs,targets = [],[]
    for prepare in (False,True):
        batch = work.cohort(200204,n=1536,calibrate=prepare)
        _,x,usable = work.run(batch,weights,history=True)
        inputs.append(x[usable])
        targets.append(batch.forecast[usable])
    x,y = np.vstack(inputs),np.vstack(targets)
    predictor = learn.fit(x,y)
    print("during",x.shape,round(process_time()-start,2),flush=True)
    return dict(center=predictor.center,mean=predictor.mean,slope=predictor.slope,
                n=np.asarray([len(v) for v in inputs]),cpu=process_time()-start)


@lru_cache(maxsize=1)
def policy():
    base = np.load(path("constant"))["gains"][0]
    learner = np.load(path("prediction"))["gains"]
    info = dict(np.load(work.BANK))
    active = dict(np.load(ONLINE))
    def rule(src):
        return motor.public.Forecast(src["center"],src["mean"],src["slope"])
    mapping = motor.Map(info["pivot"],info["pc"],info["knots"])
    return motor.Policy(info["signature"],rule(info),rule(active),mapping,learner,base)


if __name__=="__main__":
    for mode in sys.argv[1:]:
        if mode not in ("prediction","constant","during"):
            raise ValueError(mode)
        target = ONLINE if mode=="during" else path(mode)
        if target.exists():
            raise FileExistsError(target)
        result = during() if mode=="during" else fit(mode)
        with target.open("xb") as stream:
            np.savez_compressed(stream,**result)
