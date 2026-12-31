"""CL1942. Practice carrying over a public observation of the last startup."""
import json
from pathlib import Path
from contextlib import ExitStack

import numpy as np

from . import directional_response_score as body, opening_memory as actor
from .directional_response_score import old, pair, train, films, sessions, study, TICK

ROOT = Path("artifacts/cl1942_opening_memory")
MODEL = ROOT/"fit.json.gz"
RESULT = ROOT/"results.json.gz"


def observation(e,u,q):
    k = e["r"]["start"]
    if k is None or e["stop"]<k+4:
        return None
    y = np.floor(q[:,[k,k+3]]/TICK+.5)
    return actor.read(y[:,1]-y[:,0],u[:,k+1,1:4]-u[:,k-1,1:4])


def setup(e,curve,pre):
    p = e["p"][0].copy()
    if curve is not None:
        p[31:58] = (body.normalize(curve)[0]*p[39:58:9,None]).ravel()
    x = old.actor.apply(e["control"],e["horizon"],pre[None])[0]
    return dict(e,p=[p],broad=x)


def inputs():
    return [ROOT/"PROTOCOL.md",Path(__file__),*(Path(m.__file__) for m in
            (body,study,study.desk,actor,old,old.fit,old.actor,old.prior,old.fit.study,train,train.grade,
             pair.fit.motor,pair.fit.law,pair.common)),old.MODEL,old.prior.fitpath("rehearsal"),
             study.BASE,*train.inputs()]


def practice(files,curve,engine,pre):
    play,sim = engine
    batch = []
    for law,i,film,b in old.fit.examples(files,True):
        e = setup(b,curve,pre)
        p, = e["p"]
        u,q = play(p,e,e["broad"][None],e["state"][None].copy())
        e["ref"] = train.metrics(e,q,u,film)[:,0]
        batch.append((i,film,e))
    assert len(batch)==16
    return batch,play,sim


def assess(condition,w,shift):
    batch,play,sim = condition
    result = []
    for i,film,e in batch:
        if i%6==0:
            memory = np.zeros((len(w),3))
        p, = e["p"]
        x = actor.apply(e["broad"],e["horizon"],w,memory)
        u,q = play(p,e,x,np.repeat(e["state"][None],len(w),0))
        pair.common.validate(e,u)
        memory = observation(e,u,q)
        assert memory is not None
        a,b,s,j = train.metrics(e,q,u,film)
        ma,mb,ms,mj = e["ref"][:,None]
        tail = np.linalg.norm(np.diff(q[:,e["stop"]:e["stop"]+16],axis=1),axis=2).sum(1)
        rough = np.maximum(a-ma,0.)+np.maximum(b-mb,0.)
        penalty = (.19*rough+.085*(a+b)+.48*tail+1.55*(j/mj-1.)
                   +1.7*np.maximum(0.,j/mj-1.)+3.5*np.maximum(0.,abs(s/ms-1)-.035))
        hits = []
        for level in old.fit.LEVELS:
            config = pair.fit.law.calibration("constant",level,2.,0.)
            h = sim(pair.fit.timing.desynchronize(p,shift),u,config)
            hits.append([old.fit.study.margin(h,e["deadline"])[:,0],
                         *(train.menu.counts(h,e["deadline"],mm)[0] for mm in (45,50))])
        g,n,r = np.transpose(hits,(1,0,2))
        value = old.actor.reward(g,n,r,True)-penalty
        result.append([value,*n,*r,*g,a,b,s,j,tail])
    return np.mean(result,0)


def learn(conditions):
    rng = np.random.default_rng(194201)
    scale = np.repeat([3.3,1.9,1.9],len(actor.CENTERS))
    mean = np.zeros(actor.SIZE)
    std = scale.copy()
    pool = [mean]
    for t in range(36):
        z = rng.normal(size=(18,len(mean)))
        pop = np.vstack([pool[-1],mean,mean+z*std,mean-z*std]).clip(-14.,14.)
        shift = int(rng.choice([-4,0,4]))
        data = np.mean([assess(c,pop,shift) for c in conditions],0)
        top = pop[np.argsort(-data[0],kind="stable")[:8]]
        pool.append(top[0])
        mean = .75*top.mean(0)+.25*mean
        std = np.maximum(.065*scale,.58*top.std(0)+.42*std)
        if t%6==0:
            print(t,data[:,data[0].argmax()].round(3),pair.cpu(),flush=True)
    params = np.stack(pool)
    stats = np.mean([assess(c,params,j) for c in conditions for j in (-6,-3,0,3,6)],axis=0)
    k = stats[0].argmax()
    print(k,stats[:,k],pair.cpu(),flush=True)
    return dict(w=params[k],stats=stats,index=int(k),pool=params)


def main():
    files = inputs()
    tapes,_,_,pins,_ = study.desk.inputs()
    base = np.array(json.loads(study.BASE.read_bytes())["gain"])
    early = study.model(study.fit(tapes[:10],base,True))
    pre = np.array(pair.read(old.MODEL)["models"]["broad"]["w"])
    with ExitStack() as ctx:
        conditions = [practice(files,c,ctx.enter_context(body.runtime(c)),pre) for c in (None,early)]
        trained = learn(conditions)
    sessions.base.write(MODEL,dict(model=trained,early=early,public=pins,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
