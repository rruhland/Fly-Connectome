"""CL1892. Fit a velocity correction offline on recorded lessons only."""
from pathlib import Path
import numpy as np
from . import speed_shortfall as actor, rim_authority_setup as bench, separate_timing as search
from .rim_authority_setup import pair, sessions, films

ROOT = Path("artifacts/cl1892_speed_shortfall")
FIT = ROOT/"fit.json.gz"


def inputs():
    return [ROOT/"PROTOCOL.md",bench.BANK,pair.run.CPP,Path(__file__),
           *(Path(m.__file__) for m in (actor,actor.reader,bench,pair,pair.fit,pair.fit.law,
                 pair.fit.timing,search,search.menu,pair.common,pair.common.base.motion))]


def read(training):
    data = pair.read(bench.BANK)
    assert films.src.pins(list(map(Path,data["pins"])))==data["pins"]
    law,fit = bench.weights(),bench.governor.screen.weights()
    for d in data["records"]:
        if training!=(d["name"]=="original"):
            continue
        r, = pair.read(Path(d["file"]))
        with bench.environment(d["name"],d["i"],law):
            e = bench.prepare(d["i"]%24,r,np.array(d["params"]),np.array(d["state"]),law,fit)
        yield d["name"],d["i"],r,e


def stream(episodes):
    for name,i,r,e in episodes:
        width = 6 if name=="original" else 4
        if i%width==0:
            memory = actor.Memory()
        body = e["state"][:24].reshape(3,8)[:,:3].sum(1)
        origin = e["origin"]
        before = {k:memory.choose(body,origin,k) for k in actor.ROLES}
        result = dict(panel=name,i=i,group=i//width,seed=r["seed"],before=before)
        yield result,r,e
        memory.add(body,origin,actor.reader.observe(r["detections"]))


def samples():
    for d,r,e in stream(read(True)):
        ratio = d["before"]["carry"][1]
        if e["frames"] and ratio:
            yield e,actor.basis(e["frames"],ratio)


def quality(h,deadline):
    v,z,_,t = h[:,1:4,:4].transpose(2,0,1)
    ok = (t>0)&(t<deadline)&(v>.05)
    margin = np.minimum((v-.05)/.10,(z-.047)/.018)
    cont = np.where((t>0)&(t<deadline),np.clip(margin,-1,1),-1)
    n = search.menu.counts(h,deadline)[0]
    high = search.menu.counts(h,deadline,50)[0]
    pair_margin = .45*cont[:,0]+.55*np.minimum(cont[:,0],cont[:,1])
    return n+.5*high+1.25*(n>0)+.45*pair_margin,n


def scores(batch,w,play,sim):
    value,hits,robust = [],[],[]
    for e,features in batch:
        p, = e["p"]
        x = actor.apply(e["x"],w,features,e["origin"])
        u,q = play(p,e,x,np.repeat(e["state"][None],len(x),axis=0))
        pair.common.validate(e,u)
        np.testing.assert_array_equal(u[0],e["tape"])
        results = [quality(sim(pair.fit.timing.desynchronize(p,k),u,e["setup"]),e["deadline"])
                   for k in (0,-6,6)]
        benefit = np.array([v[0] for v in results])
        n = np.array([v[1] for v in results])
        gains = .4*benefit[0]+.3*benefit.mean(0)+.3*benefit.min(0)
        d = gains-gains[0]
        _,rapid,issued,tail = pair.common.base.motion.motion(e,q,u)
        jerk = np.mean(np.diff(q[:,e["r"]["start"]-1:e["stop"]+1],n=3,axis=1)**2,axis=(1,2))
        cost = .24*rapid+.12*issued+.2*tail+.28*jerk
        value.append(d+.55*d.clip(max=0)-cost+cost[0])
        hits.append(n[0])
        robust.append(n.min(0))
    return np.sum(value,0)-.001*(w*w).sum((1,2)),np.sum(hits,0),np.sum(robust,0)


def main():
    files = inputs()
    rng = np.random.default_rng(189200)
    batch = list(samples())
    center = best = np.zeros(actor.SHAPE)
    scale = np.broadcast_to([1.35,2.25,1.,1.3,1.1],actor.SHAPE)
    sigma,log = scale,[]
    with pair.runtime() as (play,sim):
        for j in range(24):
            z = rng.normal(size=(12,*actor.SHAPE))*sigma
            w = np.concatenate(([np.zeros_like(best),best,center],center+z,center-z)).clip(-8.,8.)
            v,n,t = scores(batch,w,play,sim)
            order = np.argsort(-v,kind="stable")
            elite = w[order[:5]]
            best = elite[0]
            center = .24*center+.76*elite.mean(0)
            sigma = np.maximum(.08*scale,.55*sigma+.45*elite.std(0))
            k = order[0]
            log.append(dict(epoch=j,value=v[k],n=[n[0],n[k]],floor=[t[0],t[k]],cpu=pair.cpu()))
            if j%3==0:
                print(len(batch),log[-1],flush=True)
    sessions.base.write(FIT,dict(log=log,w=best,samples=len(batch),pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
