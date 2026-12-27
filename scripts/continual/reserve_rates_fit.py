"""CL1932. Same practice budget, different learned preparations."""
from pathlib import Path
import numpy as np
from . import impact_coverage_fit as prior, joint_surplus_fit as warm, reserve_rates as actor
from .impact_coverage_fit import pair,films,train,sessions,study

ROOT = Path("artifacts/cl1932_reserve_rates")
MODEL = ROOT/"fit.json.gz"
RESULT = ROOT/"results.json.gz"


def prepare(film,e):
    e["cue"] = actor.sample(film["detections"],e["frames"])
    e["broad"] = prior.actor.apply(e["control"],e["horizon"],np.array([weights()]))[0]


def weights():
    return pair.read(prior.MODEL)["models"]["broad"]["w"]


def start():
    return np.r_[pair.read(warm.MODEL)["models"]["independent"]["w"],np.zeros(3)]


def evaluate(batch,play,sim,w,shift,name):
    records = []
    for law,i,film,e in batch:
        p, = e["p"]
        x = actor.recover(e[name],e["horizon"],*e["cue"],w)
        u,q = play(p,e,x,np.repeat(e["state"][None],len(w),0))
        pair.common.validate(e,u)
        a,b,s,j = train.metrics(e,q,u,film)
        ma,mb,ms,mj = e["motions"][:,1]
        tail = np.linalg.norm(np.diff(q[:,e["stop"]:e["stop"]+16],axis=1),axis=2).sum(1)
        penalty = (.12*(a+b)+.105*(np.maximum(a-ma,0.)+np.maximum(b-mb,0.))+.55*tail
                   +1.1*(j/mj-1)+1.7*np.maximum(0.,j/mj-1.)+3.5*np.maximum(0.,abs(s/ms-1)-.04))
        h = sim(pair.fit.timing.desynchronize(p,shift),u,e["setup"])
        low,high = (train.menu.counts(h,e["deadline"],mm)[0] for mm in (45,50))
        m = np.minimum.accumulate(study.margin(h,e["deadline"]),axis=1)
        loss = np.maximum(0.,e["baseline"][shift+6]-low)
        value = (low+.43*high+.8*(low>=3)+.19*(high>=3)-1.35*loss-4.*(low==0)
                 +.36*(m[:,1]/14.).clip(-1.,1.)+.14*(m[:,2]/18.).clip(-1.,1.)-penalty)
        records.append([value,low,high,low>=2,low>=3,loss,a,b,s,j,tail])
    return np.mean(records,0)


def fit(batch,play,sim,name):
    rng = np.random.default_rng(193201)
    mean = start()
    scale = np.r_[np.repeat([2.1,1.4],15),.1,1.2,1.,1.4]
    std = scale.copy()
    pool = [mean]
    for t in range(39):
        noise = rng.normal(size=(21,len(mean)))
        pop = np.vstack([pool[-1],mean,mean+noise*std,mean-noise*std])
        pop[:,-4] = pop[:,-4].clip(-.25,.62)
        pop[:,-3:] = pop[:,-3:].clip(-5.,5.)
        a = evaluate(batch,play,sim,pop,(0,4,-4)[t%3],name)
        top = pop[np.argsort(-a[0],kind="stable")[:9]]
        pool.append(top[0])
        mean = .25*mean+.75*top.mean(0)
        std = np.maximum(.055*scale,.58*top.std(0)+.42*std)
    w = np.array(pool)
    stats = np.mean([evaluate(batch,play,sim,w,t,name) for t in (-6,-3,0,3,6)],axis=0)
    k = int(stats[0].argmax())
    print(name,k,stats[:,k],pair.cpu(),flush=True)
    return dict(index=k,pool=w,stats=stats,w=w[k])


def main():
    files = [ROOT/"PROTOCOL.md",Path(__file__),prior.MODEL,warm.MODEL,study.prior.RESULT,
             study.prior.fitpath("rehearsal"),*train.inputs(),*(Path(m.__file__) for m in
              (actor,actor.camera,actor.learned,study,prior,prior.actor,warm))]
    with pair.runtime() as (play,sim):
        batch = []
        for law,i,film,e,ref in study.examples(files):
            if i%6<4:
                study.verify(e,film,ref,play,sim)
                prepare(film,e)
                e["baseline"] = ref["rehearsal"]["shifts"]
                batch.append((law,i,film,e))
        assert len(batch)==32
        models = {k:fit(batch,play,sim,k) for k in ("broad","control")}
        sessions.base.write(MODEL,dict(models=models,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
