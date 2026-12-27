"""CL1922. Individual feasibility with simulator teaching, never used in the actor."""
from pathlib import Path

import numpy as np

from . import joint_echo_score as screen
from .joint_echo_score import actor,train,pair,sessions,films,fit,study,ref,MODEL,RESULT

ROOT = study.ROOT
OUT = ROOT/"diagnostic.json.gz"


def evaluate(item,play,sim,w):
    _,i,film,e = item
    p, = e["p"]
    x = actor.control(e["mixed"],e["horizon"],w)
    u,q = play(p,e,x,np.repeat(e["state"][None],len(w),0))
    pair.common.validate(e,u)
    low,high = pair.common.grade(sim,e,u)
    h = sim(p,u,e["setup"])
    a,b,s,j = train.metrics(e,q,u,film)
    ma,mb,ms,mj = e["ref"]
    cost = np.maximum(0,a-ma)+np.maximum(0,b-mb)+2*np.maximum(0,j/mj-1)+4*np.maximum(0,abs(s/ms-1)-.05)
    scores = []
    for k in range(len(w)):
        scores.append(dict(n=low[6,k],high=high[6,k],floor=low[:,k].min(),strong=high[:,k].min(),
                           previous=(low[:,k]>=e["grades"]).all() and (high[:,k]>=e["grades_high"]).all(),
                           m=a[k],u=b[k],speed=s[k],jerk=j[k],cost=cost[k],
                           quiet=a[k]<=ma and b[k]<=mb,hits=h[k,:5,:5],
                           shifts=low[:,k],upper=high[:,k],pitch=u[k,:,1:4].astype(int)))
    return scores


def priority(r):
    return (r["floor"]>=4,r["n"]>=4,r["strong"]>=4,r["high"]>=4,
            r["floor"],r["n"],r["previous"],r["quiet"],-r["cost"])


def optimize(item,play,sim,seed,start,live):
    rng = np.random.default_rng(seed)
    scale = np.r_[np.full(actor.N,4.),np.full(actor.N,2.),np.full(8,.25*live)]
    mean,std = start.copy(),scale.copy()
    pool = [mean]
    for it in range(46):
        noise = rng.normal(size=(24,len(mean)))
        pop = np.vstack([mean,pool[-1],mean+noise*std,mean-noise*std])
        score = study.trial([item],play,sim,pop,(0,0,-5,5)[it%4],True)[0]
        elite = pop[np.argsort(-score,kind="stable")[:9]]
        mean = .75*elite.mean(0)+.25*mean
        std = np.maximum(.055*scale,.68*elite.std(0)+.32*std)
        pool.append(elite[0])
    w = np.array(pool)
    trials = evaluate(item,play,sim,w)
    k = max(range(len(w)),key=lambda j:priority(trials[j]))
    quiet = [t for t in trials if t["floor"]>=4 and t["previous"] and t["quiet"]]
    return dict(w=w[k],**trials[k],any_quiet=len(quiet)>0)


def brief(v):
    return {k:v[k] for k in ("n","high","floor","strong","previous","quiet","m","u","cost")}


def main():
    files = [*study.files(),Path(__file__),Path(screen.__file__),Path(ref.__file__),
             ROOT/"DIAGNOSTIC.md",MODEL,RESULT]
    weights = pair.read(MODEL)
    rows,transfer = [],[]
    bank,old = [],None
    with study.runtime() as (play,sim):
        items = list(fit.examples(files,play,sim))+list(ref.transfer(files))
        study.prepare(items,play,sim)
        for item in items:
            law,i,film,e = item
            raw,_ = play(e["p"][0],e,e["mixed"][None],e["state"][None].copy())
            e["grades_high"] = pair.common.grade(sim,e,raw)[1][:,0]
            if law!="speed":
                continue
            row = dict(i=i,seed=film["seed"],start=e["r"]["start"],deadline=e["deadline"])
            for role in ("live","time"):
                row[role] = optimize(item,play,sim,film["seed"]+192200,
                                     np.array(weights[role]["w"]),role=="live")
            old = next((r for r in rows if r["seed"]==film["seed"]-1),None)
            if i%6 and old is not None:
                row["previous"] = brief(evaluate(item,play,sim,np.array([old["live"]["w"]]))[0])
            if len(rows)<16:
                bank.append(row["live"]["w"])
            rows.append(row)
            print(len(rows),row["seed"],*(int(row[k]["floor"]) for k in ("live","time")),
                  pair.cpu(),flush=True)
        assert len(rows)==48 and len(bank)==16
        # Input iteration visits the first four of every setup before the last two.
        for r in rows:
            if r["i"]%6:
                assert "previous" in r
        for j,item in enumerate(items):
            law,i,film,e = item
            scores = evaluate(item,play,sim,np.array(bank))
            transfer.append(dict(panel=law,i=i,seed=film["seed"],training=j<32,
                                 scores=[brief(t) for t in scores]))
    utility = np.mean([[r["n"]+.5*r["floor"]+1.5*(r["floor"]>=4)-3.*(r["n"]==0)-.1*r["cost"]
                        for r in v["scores"]] for v in transfer[:32]],axis=0)
    best = int(utility.argmax())
    sessions.base.write(OUT,dict(rows=rows,transfer=transfer,utility=utility,best=best,
                               cpu=pair.cpu(),pins=films.src.pins(files)))


if __name__=="__main__":
    main()
