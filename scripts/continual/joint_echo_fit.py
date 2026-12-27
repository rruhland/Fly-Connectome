"""CL1922. Matched training with and without a short memory for issued rates."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import inertial_rate_fit as fit, joint_echo as actor
from .inertial_rate_fit import study,train,pair,films,sessions

ROOT = Path("artifacts/cl1922_joint_echo")
MODEL = ROOT/"fit.json.gz"
RESULT = ROOT/"results.json.gz"
PLAN = ROOT/"PROTOCOL.md"
N = actor.N


def files():
    assert sha256(PLAN.read_bytes()).hexdigest()=="1ce59787bc1e553b11a850a396b3515f1f5d4c31b52914b2d3cfab0d47a40213"
    return [PLAN,Path(__file__),fit.MIXED,Path(actor.__file__),Path(fit.__file__),Path(study.__file__),
            Path(fit.late.__file__),study.prior.RESULT,study.prior.fitpath("rehearsal"),*train.inputs()]


@contextmanager
def runtime():
    with TemporaryDirectory() as d:
        src = Path(d)/"drive.cpp"
        src.write_text(actor.inject(pair.run.CPP.read_text()))
        with patch.object(pair.run,"CPP",src), pair.runtime() as model:
            yield model


def prepare(items,play,sim):
    for law,i,film,e in items:
        p, = e["p"]
        x = actor.control(e["mixed"],e["horizon"],np.zeros((1,actor.SIZE)))
        u,q = play(p,e,np.vstack((x,e["mixed"][None])),np.repeat(e["state"][None],2,0))
        np.testing.assert_array_equal(u[0],u[1])
        e["grades"] = pair.common.grade(sim,e,u[:1])[0][:,0]
        e["ref"] = train.metrics(e,q,u,film)[:,0]


def trial(items,play,sim,w,shift,individual=False):
    batch = []
    for law,i,film,e in items:
        p, = e["p"]
        x = actor.control(e["mixed"],e["horizon"],w)
        u,q = play(p,e,x,np.repeat(e["state"][None],len(w),0))
        pair.common.validate(e,u)
        h = sim(pair.fit.timing.desynchronize(p,shift),u,e["setup"])
        n = train.menu.counts(h,e["deadline"])[0]
        high = train.menu.counts(h,e["deadline"],50)[0]
        a,b,s,j = train.metrics(e,q,u,film)
        ma,mb,ms,mj = e["ref"]
        v,z,r,t = np.moveaxis(h[:,1:5,:4],-1,0)
        margin = np.minimum((z-.045)/.02,(v-.05)/.125).clip(-1.4,.5)
        margin = np.where(t>0, np.minimum(margin, (e["deadline"]-t)*30.), -1.6)
        m = margin.min(1).clip(-1.6,.5)
        tail = np.linalg.norm(np.diff(q[:,e["stop"]:e["stop"]+16],axis=1),axis=2).sum(1)
        motion = (.09*(np.maximum(a-ma,0)+np.maximum(b-mb,0))+.019*(a+b)+.22*tail
                  +1.15*np.maximum(0,j/mj-1)+1.5*np.maximum(0,abs(s/ms-1)-.05))
        value = (n+.32*high+1.3*(n>=3)+5.*(n>=4)+.6*(high>=4)-4.*(n==0)
                 -1.5*np.maximum(e["grades"][shift+6]-n,0)
                 +.85*m*(law=="speed")-motion)
        if individual:
            value = m+.18*margin.mean(1)+.02*n-.025*motion
        batch.append([value,n,n>=3,n>=4,m,a,b,s,j,tail])
    return np.mean(batch,axis=0)


def fit_one(items,play,sim,live):
    rng = np.random.default_rng(192209)
    scale = np.r_[np.full(N,3.),np.full(N,1.6),np.full(8,.24*live)]
    mean = np.zeros(actor.SIZE)
    std = scale.copy()
    pool = [mean]
    for it in range(64):
        noise = rng.normal(size=(30,actor.SIZE))
        pop = np.vstack([mean,pool[-1],mean+noise*std,mean-noise*std])
        score = trial(items,play,sim,pop,(0,3,0,-3)[it%4])
        elite = pop[np.argsort(-score[0],kind="stable")[:10]]
        mean = .81*elite.mean(0)+.19*mean
        std = np.maximum(.068*scale,.62*elite.std(0)+.38*std)
        pool.append(elite[0])
        if it%10==0:
            print(live,it,score[:,score[0].argmax()].round(3),pair.cpu(),flush=True)
    pool = np.asarray(pool)
    costs = np.mean([trial(items,play,sim,pool,s) for s in (-6,-3,0,3,6)],0)
    k = int(costs[0].argmax())
    print("selected",live,k,costs[:,k].round(3),pair.cpu(),flush=True)
    return dict(w=pool[k],pool=pool,costs=costs,k=k)


def main():
    paths = files()
    with runtime() as (play,sim):
        items = [r for r in fit.examples(paths,play,sim) if r[1]%6<4]
        assert len(items)==32
        prepare(items,play,sim)
        fits = {role:fit_one(items,play,sim,role=="live") for role in ("live","time")}
    sessions.base.write(MODEL,dict(**fits,pins=films.src.pins(paths),cpu=pair.cpu()))


if __name__=="__main__":
    main()
