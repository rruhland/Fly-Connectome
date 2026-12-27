"""CL1924. Retain earlier powers with a shared response on matched releases."""
from pathlib import Path
import numpy as np
from . import inertial_rate_fit as fit, joint_surplus as actor
from .inertial_rate_fit import pair, films, train, sessions, study

ROOT = Path("artifacts/cl1924_joint_surplus")
MODEL = ROOT/"fit.json.gz"
RESULT = ROOT/"results.json.gz"
MODES = ("independent","paired")


def evaluate(batch,play,sim,w,shift,paired):
    stats = []
    for law,i,film,e in batch:
        p, = e["p"]
        x = actor.rates(e["control"],e["horizon"],e["revision"],w)
        u,q = play(p,e,x,np.repeat(e["state"][None],len(w),0))
        pair.common.validate(e,u)
        h = sim(pair.fit.timing.desynchronize(p,shift),u,e["setup"])
        n = train.menu.counts(h,e["deadline"])[0]
        high = train.menu.counts(h,e["deadline"],50)[0]
        a,b,s,j = train.metrics(e,q,u,film)
        ma,mb,ms,mj = e["motions"][:,1]
        tail = np.linalg.norm(np.diff(q[:,e["stop"]:e["stop"]+16],axis=1),axis=2).sum(1)
        more = np.maximum(a-ma,0.)+np.maximum(b-mb,0.)
        loss = (.16*more+.095*(a+b)+.41*tail+1.25*(j/mj-1)
                +1.45*np.maximum(0.,j/mj-1)+2.5*np.maximum(0.,abs(s/ms-1)-.04))
        gap = study.margin(h,e["deadline"])[:,:2].min(1)
        old = np.full(len(n),e["old"][shift+6])
        stats.append([n,high,old,gap,loss,a,b,s,j,tail])
    a = np.array(stats).reshape(2,-1,10,len(w)).transpose(2,0,1,3)
    n,high,old,gap,loss = a[:5]
    value = actor.advantage(n,high,old,gap,paired)-loss.mean((0,1))
    return np.vstack([value,n.mean((0,1)),(n>=3).mean((0,1)),(n.min(0)>=2).mean(0),
                      (n<old).mean((0,1)),a[5:].mean((1,2))])


def learn(batch,play,sim,paired):
    mean = np.r_[pair.read(fit.MIXED)["picks"]["mixed"], 0.]
    rng = np.random.default_rng(192401)
    scale = np.r_[np.repeat([2.,1.45],actor.source.N),.115]
    std = scale.copy()
    pool = [mean]
    for t in range(39):
        noise = rng.normal(size=(22,len(mean)))
        pop = np.vstack([pool[-1],mean,mean+noise*std,mean-noise*std])
        pop[:,-1] = pop[:,-1].clip(-.22,.67)
        stat = evaluate(batch,play,sim,pop,(0,4,-4)[t%3],paired)
        elite = pop[np.argsort(-stat[0],kind="stable")[:9]]
        mean = .76*elite.mean(0)+.24*mean
        std = np.maximum(.06*scale,.61*elite.std(0)+.39*std)
        pool.append(elite[0])
        if t%10==0:
            print(paired,t,stat[:,stat[0].argmax()].round(3),pair.cpu(),flush=True)
    w = np.stack(pool)
    stat = np.mean([evaluate(batch,play,sim,w,s,paired) for s in [-6,-3,0,3,6]],0)
    k = int(np.argmax(stat[0]))
    print(paired,k,stat[:,k],pair.cpu(),flush=True)
    return dict(w=w[k],index=k,pool=w,stat=stat)


def main():
    files = [ROOT/"PROTOCOL.md",Path(__file__),fit.MIXED,Path(actor.__file__),Path(actor.source.__file__),
             Path(fit.__file__),Path(study.__file__),study.prior.RESULT,study.prior.fitpath("rehearsal"),
             *train.inputs()]
    with pair.runtime() as (play,sim):
        batch = [t for t in fit.examples(files,play,sim) if t[1]%6<4]
        assert len(batch)==32 and all(a[1]==b[1] and a[0]!=b[0] for a,b in zip(batch,batch[16:]))
        models = {k:learn(batch,play,sim,k=="paired") for k in MODES}
        sessions.base.write(MODEL,dict(models=models,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
