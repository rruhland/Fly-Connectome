"""CL1918. Regress a lagged direct motor and refine the whole episode with settling cost."""
from pathlib import Path
import numpy as np
from . import phase_motor_fit as train, inertial_rate as actor, third_cycle_search as study
from . import third_cycle_distill as late
from .phase_motor_fit import pair,sessions,films

ROOT = Path("artifacts/cl1918_inertial_rate")
MIXED = study.ROOT/"distill.json.gz"
MODEL = ROOT/"fit.json.gz"
RESULT = ROOT/"results.json.gz"


def mixed(e):
    w = np.asarray(pair.read(MIXED)["picks"]["mixed"])
    return late.apply(e["control"],e["horizon"],e["revision"],w[None])[0]


def examples(files,play,sim):
    for law,i,film,e,ref in study.examples(files):
        study.verify(e,film,ref,play,sim)
        e["mixed"] = mixed(e)
        e["old"] = np.array(ref["rehearsal"]["shifts"])
        yield law,i,film,e


def regression(items,play):
    design,label = [],[]
    for law,i,film,e in items:
        p, = e["p"]
        u,q = play(p,e,e["mixed"][None],e["state"][None].copy(),detail=True)
        k,t = e["r"]["start"],e["stop"]
        actual = np.floor(q[0,k-1:t,:3]/(360./4096.)+.5)
        response = np.clip((q[0,k:t,3:6]-.45)/.32,-1.5,1.5)
        issued = u[0,k-2:t,1:4]
        velocity = np.diff(issued,axis=0)
        gap = ((issued[1:-1]-actual[1:])/16).clip(-2,2)
        delta = np.diff(actual,axis=0)/8
        delta[0] = 0.
        z = np.repeat(actor.basis(t-k,e["horizon"]),3,0)
        design.append(np.c_[z,z*response.reshape(-1,1),velocity[:-1].ravel(),gap.ravel(),delta.ravel()])
        label.append(velocity[1:].ravel())
    x,y = np.concatenate(design),np.concatenate(label)
    penalty = np.r_[np.full(2*actor.N,.09),1100.,18.,18.]
    w = np.linalg.solve(x.T@x+np.diag(penalty),x.T@y)
    return w


def trial(items,play,sim,w,shift):
    batch = []
    for law,i,film,e in items:
        p, = e["p"]
        x = actor.control(e["x"],e["horizon"],w)
        u,q = play(p,e,x,np.repeat(e["state"][None],len(w),0))
        pair.common.validate(e,u)
        h = sim(pair.fit.timing.desynchronize(p,shift),u,e["setup"])
        n = train.menu.counts(h,e["deadline"])[0]
        high = train.menu.counts(h,e["deadline"],50)[0]
        a,b,s,j = train.metrics(e,q,u,film)
        ma,mb,ms,mj = e["motions"][:,1]
        tail = np.linalg.norm(np.diff(q[:,e["stop"]:e["stop"]+16],axis=1),axis=2).sum(1)
        t = u[:,e["r"]["start"]-1:e["stop"]+1,1:4]
        jerk = np.mean(np.diff(t,n=3,axis=1)**2,axis=(1,2))
        more = np.maximum(0.,a-ma)+np.maximum(0.,b-mb)
        old = e["old"][shift+6]
        motion = (.135*more+.07*(a+b)+.011*jerk+.55*tail+1.2*(j/mj-1)
                  +1.5*np.maximum(0.,j/mj-1)+2.*np.maximum(0.,abs(s/ms-1)-.04))
        value = (n+.35*high+1.7*(n>=3)+.5*(high>=3)-3*(n==0)
                 -1.25*np.maximum(0.,old-n)-motion)
        batch.append([value,n,n>=3,a,b,s,j,tail,n<old])
    return np.mean(batch,axis=0)


def main():
    files = [Path(__file__),ROOT/"PROTOCOL.md",MIXED,Path(actor.__file__),Path(study.__file__),
             Path(late.__file__),study.prior.RESULT,study.prior.fitpath("rehearsal"),*train.inputs()]
    rng = np.random.default_rng(191801)
    with pair.runtime() as (play,sim):
        items = [t for t in examples(files,play,sim) if t[1]%6<4]
        fit = regression(items,play)
        print("initial",fit[-3:],pair.cpu(),flush=True)
        scale = np.r_[np.full(actor.N,2.15),np.full(actor.N,1.65),.15,1.15,.86]
        mean,std = fit.copy(),scale.copy()
        best = [fit]
        for step in range(52):
            noise = rng.normal(size=(24,len(fit)))
            pop = np.vstack([mean,best[-1],mean+noise*std,mean-noise*std])
            pop[:,-3] = pop[:,-3].clip(-.35,.72)
            pop[:,-2:] = pop[:,-2:].clip(-4.,4.)
            scores = trial(items,play,sim,pop,(0,4,-4)[step%3])
            elite = pop[np.argsort(-scores[0])[:10]]
            mean = .75*elite.mean(0)+.25*mean
            std = np.maximum(.065*scale,.56*elite.std(0)+.44*std)
            best.append(elite[0])
            if step%10==0:
                print(step,scores[:,np.argmax(scores[0])].round(3),pair.cpu(),flush=True)
        pool = np.asarray(best)
        costs = np.mean([trial(items,play,sim,pool,s) for s in (-6,-3,0,3,6)],axis=0)
        j = int(costs[0].argmax())
        print("best",j,costs[:,j],pair.cpu(),flush=True)
        sessions.base.write(MODEL,dict(pool=pool,values=costs,index=j,w=pool[j],pins=films.src.pins(files),
                            cpu=pair.cpu()))


if __name__=="__main__":
    main()
