"""CL2002. Practice world, paired pulse response and delayed visual sensor."""
from dataclasses import dataclass
from functools import lru_cache
from time import process_time

import numpy as np
from . import small_excursion_motor as motor, small_excursion_screen as learn
from . import edge_return_fit as earlier
from .small_excursion_setup import ROOT, c, prepare

old = earlier.work
SEED = 200202
STEPS = 42
BANK = ROOT/"teachers.npz"
DONORS = ("reset","desk","quick","constant","moderate","strong","soft","fast")


@lru_cache(maxsize=1)
def selected():
    with np.load(learn.SCREEN) as data:
        return tuple(data["moves"][int(data["chosen"])].tolist())


@lru_cache(maxsize=1)
def steering():
    with np.load(earlier.archive("all")) as data:
        return data["gains"]


def donors():
    result = []
    for name in DONORS:
        if name in ("reset","desk","quick","constant"):
            a = old.prior.player(name).weights()
        else:
            m = old.prior.player("curve")
            info = dict(moderate=(.68,.01,-.9),strong=(.74,.02,-.85),
                        soft=(.575,.01,-.95),fast=(.73,.01,1.05))[name]
            a = m.prior+old.prior.learn.features(np.array([*info,1.]))[0]@m.gains
        result.append(a)
    return np.array(result)


@dataclass(frozen=True)
class Cohort:
    lane: c.Court
    camera: learn.d.Drops
    side_error: np.ndarray
    tilt: np.ndarray
    evidence: np.ndarray
    forecast: np.ndarray
    family: np.ndarray

    def take(self,ix):
        if isinstance(ix,slice):
            ix = np.arange(self.lane.size)[ix]
        return Cohort(self.lane.fork(ix),old.prior.p.old.take(self.camera,ix),
                      self.side_error[ix],self.tilt[ix],self.evidence[ix],self.forecast[ix],
                      self.family[ix])


def cohort(seed=SEED,n=2560,calibrate=True):
    rng = np.random.default_rng(seed)
    p,family = learn.draw(rng,n)
    # Independent material and arm. The arm cannot identify the ball.
    p[:,109] = rng.uniform(.535,.79,n)
    k = rng.random(n)<.31
    p[k,142] = rng.uniform(.20,.54,int(k.sum()))
    p[k,143] = rng.uniform(.006,.03,int(k.sum()))
    errors = rng.normal(0.,1.4,(n,STEPS))
    errors[rng.random(errors.shape)<.035] = np.nan
    obs = learn.d.Drops(p,rng.integers(20,53,n),rng.uniform(.96,1.04,n),errors)
    side_error = rng.normal(0.,.95,errors.shape)
    angles,_,_ = old.ready.draw(rng,p[:,108])
    angles = angles+rng.normal(0.,.003,n)
    qnoise = learn.noise(rng,n)
    if calibrate:
        world,u,q = prepare(p,selected())
        x = learn.signal(q,u,selected(),qnoise)
    else:
        world = c.Court(p)
        x = np.zeros((n,36))
    target = learn.evaluation(world).reshape(n,-1)
    return Cohort(world,obs,side_error,angles,x,target,family)


def play(group,weights,*,history=False):
    n,steps = group.camera.errors.shape
    frame = old.motor.Frame(n,"follow")
    lane = group.lane.fork()
    view = old.Side(group.camera,lane.start,group.side_error)
    current = lane.start
    ref = np.zeros((n,3))
    prev = ref.copy()
    rate = ref.copy()
    application = np.zeros((n,5))
    context = np.broadcast_to([.65,0.,0.,0.],(n,4))
    logs = []
    for i in range(steps):
        gap,v,on,offset,vx,fresh = view.read(i)
        signs = frame.read(group.tilt,offset,vx,on & fresh)
        target = earlier.law.target(steering(),signs,context)
        q = np.rint(current[:,2:5])
        rate = frame.rates(weights,ref,rate,q,q-prev,gap,v,target,on)
        prev = q
        ref = ref+rate
        application[:,1:4] = ref
        state = lane.step(application,dense=True)
        view.record(state)
        current = state[:,-1]
        logs.append((state,application.copy(),on.copy()))
    dense,u,enabled = (np.stack(x,axis=1) for x in zip(*logs))
    grade = old.prior.p.grade(dense,u,enabled)
    if not history:
        return grade
    first = enabled.argmax(axis=1)
    idx = (first[:,None]+np.arange(motor.EARLY)).clip(max=steps-1)
    where = np.arange(n)[:,None]
    usable = enabled[where,idx].all(axis=1)&(first+motor.EARLY<steps)
    x = motor.early(np.rint(dense[where,idx,-1,2:5]),u[where,idx,1:4])
    return grade,x,usable


def run(group,w,size=256,history=False):
    blocks = [play(group.take(slice(i,i+size)),w if w.ndim==1 else w[i:i+size],history=history)
              for i in range(0,group.lane.size,size)]
    if history:
        return tuple(np.concatenate(a) for a in zip(*blocks,strict=True))
    return np.vstack(blocks)


def mapping(predicted,count=7):
    # Three principal response components and equally scaled Euclidean distance.
    center = predicted.mean(axis=0)
    x = predicted-center
    _,s,vh = np.linalg.svd(x,full_matrices=False)
    projection = vh[:3].T*np.sqrt(len(x))/s[:3]
    z = (x@projection).clip(-3.,3.)
    # Deterministic farthest-first initialization.
    knots = z[[np.argmin((z*z).sum(axis=1))]]
    for _ in range(count-1):
        distance = ((z[:,None]-knots[None])**2).sum(axis=2)
        i = np.argmax(distance.min(axis=1))
        knots = np.vstack([knots,z[i]])
    for _ in range(25):
        labels = ((z[:,None]-knots[None])**2).sum(axis=2).argmin(axis=1)
        knots = np.array([z[labels==j].mean(axis=0) for j in range(count)])
    return motor.Map(center,projection,knots)


def build():
    start = process_time()
    batch = cohort()
    baseline = learn.fit(batch.evidence,batch.forecast)
    response = baseline.response(batch.evidence)
    basis = mapping(response)
    grades = []
    hypotheses = donors()
    for label,w in zip(DONORS,hypotheses,strict=True):
        g = run(batch,w)
        grades.append(g)
        print(label,int(g[:,0].sum()),int((g[:,0]>0).sum()),int((g[:,0]>=3).sum()),
              round(process_time()-start,2),flush=True)
    return dict(grades=np.array(grades),donors=hypotheses,features=basis.mixing(response),
                center=baseline.center,mean=baseline.mean,slope=baseline.slope,
                pc=basis.projection,knots=basis.knots,pivot=basis.center,
                signature=np.array(selected()),seed=SEED,cpu=process_time()-start)


if __name__=="__main__":
    results = build()
    with BANK.open("xb") as stream:
        np.savez_compressed(stream,**results)
