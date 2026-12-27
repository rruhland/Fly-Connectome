"""CL1926. Two equal-exposure practices on earlier CL1902 histories."""
from pathlib import Path
import numpy as np
from . import phase_motor_fit as train, motor_rehearsal as prior, impact_coverage as actor
from . import third_cycle_search as study
from .phase_motor_fit import pair,sessions,films

ROOT = Path("artifacts/cl1926_impact_coverage")
MODEL = ROOT/"fit.json.gz"
RESULT = ROOT/"results.json.gz"
MODES = ("narrow","broad")
LEVELS = (.54,.62)


def examples(files,fit):
    w = np.array(pair.read(prior.fitpath("rehearsal"))["w"])
    for law,i,film,e in train.examples(files,fit):
        if law=="constant":
            e["control"] = prior.actor.rates(e["x"],e["horizon"],w[None])[0]
            yield law,i,film,e


def assess(batch,play,sim,w,shift,broad):
    records = []
    for law,i,film,e in batch:
        p, = e["p"]
        x = actor.apply(e["control"],e["horizon"],w)
        u,q = play(p,e,x,np.repeat(e["state"][None],len(w),0))
        pair.common.validate(e,u)
        a,b,s,j = train.metrics(e,q,u,film)
        ma,mb,ms,mj = e["ref"][:,None]
        tail = np.linalg.norm(np.diff(q[:,e["stop"]:e["stop"]+16],axis=1),axis=2).sum(1)
        rough = np.maximum(a-ma,0.)+np.maximum(b-mb,0.)
        penalty = (.19*rough+.085*(a+b)+.48*tail+1.55*(j/mj-1.)
                   +1.7*np.maximum(0.,j/mj-1.)+3.5*np.maximum(0.,abs(s/ms-1)-.035))
        hits = []
        for level in LEVELS:
            config = pair.fit.law.calibration("constant",level,2.,0.)
            h = sim(pair.fit.timing.desynchronize(p,shift),u,config)
            hits.append([study.margin(h,e["deadline"])[:,0],
                         *(train.menu.counts(h,e["deadline"],mm)[0] for mm in (45,50))])
        g,n,r = np.transpose(hits,(1,0,2))
        value = actor.reward(g,n,r,broad)-penalty
        records.append([value,*n,*r,*g,a,b,s,j,tail])
    return np.mean(records,0)


def learn(batch,play,sim,broad):
    rng = np.random.default_rng(192601)
    scale = np.r_[np.repeat([4.5,2.2],len(actor.CENTERS)),1.3,1.5,.85]
    mean = np.zeros(actor.SIZE)
    std = scale.copy()
    pool = [mean]
    for t in range(41):
        z = rng.normal(size=(22,len(mean)))
        pop = np.vstack([pool[-1],mean,mean+z*std,mean-z*std]).clip(-22.,22.)
        pop[:,-3:] = pop[:,-3:].clip(-4.,4.)
        data = assess(batch,play,sim,pop,(0,4,0,-4)[t%4],broad)
        top = pop[np.argsort(-data[0],kind="stable")[:9]]
        pool.append(top[0])
        mean = .75*top.mean(0)+.25*mean
        std = np.maximum(.065*scale,.58*top.std(0)+.42*std)
        if t%10==0:
            print(broad,t,data[:,data[0].argmax()].round(3),pair.cpu(),flush=True)
    params = np.stack(pool)
    stats = np.mean([assess(batch,play,sim,params,j,broad) for j in (-6,-3,0,3,6)],axis=0)
    k = stats[0].argmax()
    print(broad,k,stats[:,k],pair.cpu(),flush=True)
    return dict(w=params[k],stats=stats,index=int(k),pool=params)


def main():
    files = [ROOT/"PROTOCOL.md",Path(__file__),Path(actor.__file__),Path(study.__file__),
             Path(prior.__file__),prior.fitpath("rehearsal"),*train.inputs()]
    batch = list(examples(files,True))
    assert len(batch)==16
    with pair.runtime() as (play,sim):
        for law,i,film,e in batch:
            p, = e["p"]
            u,q = play(p,e,e["control"][None],e["state"][None].copy())
            e["ref"] = train.metrics(e,q,u,film)[:,0]
        models = {k:learn(batch,play,sim,k=="broad") for k in MODES}
        sessions.base.write(MODEL,dict(models=models,cpu=pair.cpu(),pins=films.src.pins(files)))


if __name__=="__main__":
    main()
