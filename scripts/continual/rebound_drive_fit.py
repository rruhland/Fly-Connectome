"""CL1871. Same credit and unselected practice histories for both action spaces."""
from pathlib import Path
import numpy as np

from . import rebound_drive as motor
from .rebound_drive_setup import ROOT, CACHE, study, replay, pair, old, run, films, sessions
from . import bounce_discovery_fit as prize

FIT = ROOT/"fit.json.gz"


def inputs():
    return [Path(__file__),Path(motor.__file__),ROOT/"PROTOCOL.md",CACHE,
            *(Path(m.__file__) for m in (prize,prize.data.motor,pair.common.base.motion,pair.run.fit.prev))]


def batch(test=False):
    bank = pair.read(CACHE)
    assert films.src.pins(list(map(Path,bank["pins"])))==bank["pins"]
    law = study.weights()
    with run.configured():
        for d in bank["bank"]:
            name,i = d["name"],d["i"]
            if (name=="original")==test:
                continue
            r, = pair.read(study.donor(name,i))
            assert d["seed"]==r["seed"]
            p = np.array(d["params"])
            with study.config(name,i,law):
                e = pair.example(i%24,r,p,"active")
            landing = study.PLAYER.fit
            x = landing.apply(e,pair.fit.baseline(e),landing.basis(e),landing.projection(e["frames"]),
                              np.asarray(law["landing"])[None])[0]
            j,clock = motor.clock(e["frames"])
            e.update(state=np.array(d["state"]),x=x,j=j,clock=clock,rules=d,
                     times=[pair.fit.timing.desynchronize(p,z) for z in (0,-6,6)])
            yield e,r


def score(records,w,play,sim):
    sums = []
    for e,b in records:
        p, = e["p"]
        x = motor.control(e["x"],e["j"],b,w)
        u,q = play(p,e,x,np.repeat(e["state"][None],len(w),axis=0))
        np.testing.assert_array_equal(u[0],e["tape"])
        pair.common.validate(e,u)
        h = np.array([sim(p0,u,e["setup"]) for p0 in e["times"]])
        gain,n,floor = prize.award(h,e["deadline"])
        # Smooth credit within a narrow band of each threshold, with prefix survival.
        v,z,_,time = np.moveaxis(h[:,:,1:,:4],-1,0)
        m = np.minimum((v-.05)/.05,(z-.045)/.018)
        soft = np.cumprod(np.clip(.5+m,0.,1.)*(time<e["deadline"]),axis=2).sum(2).mean(0)
        cost,turns,issued,tail = pair.common.base.motion.motion(e,q,u)
        j = e["r"]["start"]
        dv = np.diff(u[:,j-1:e["stop"],1:4],axis=1,n=3)
        jerk = (dv**2).mean((1,2)) if dv.shape[1] else np.zeros(len(w))
        value = gain+.45*(soft-soft[0])-(cost-cost[0])-.06*(jerk-jerk[0])
        sums.append(np.stack([value,n,floor,turns,issued,tail,soft]))
    return np.sum(sums,axis=0)


def learn(examples,mode,play,sim):
    records = [(e,motor.basis(e["clock"],mode)) for e in examples if e["j"] is not None]
    rng = np.random.default_rng(187101)
    log = []
    best = center = np.zeros(motor.N)
    scale = np.array([.7,1.,2.,2.,1.5,1.5,1.5,1.5,1.,.5,.6,.8,.5,.6])
    sigma = scale
    for epoch in range(26):
        noise = rng.normal(size=(16,motor.N))*sigma
        w = np.vstack([np.zeros_like(best),best,center,center+noise,center-noise]).clip(-12.,12.)
        values = score(records,w,play,sim)
        order = np.argsort(-values[0,1:],kind="stable")+1
        elite = w[order[:5]]
        best = elite[0]
        center = .25*center+.75*elite.mean(0)
        sigma = np.maximum(.06*scale,.6*sigma+.4*elite.std(0))
        log.append(dict(reference=values[:,0],best=values[:,order[0]],cpu=pair.cpu()))
        if epoch%6==0:
            print(mode,epoch,log[-1],flush=True)
    return dict(w=best,log=log,n=len(records))


def main():
    examples = [e for e,r in batch()]
    assert len(examples)==48
    with pair.runtime() as (play,sim):
        models = {k:learn(examples,k,play,sim) for k in ("alternate","common")}
    sessions.base.write(FIT,dict(models=models,cpu=pair.cpu(),pins=films.src.pins(inputs())))


if __name__=="__main__":
    main()
