"""CL1981. Teacher and direct coefficient practice. No real action."""
import argparse
from dataclasses import dataclass
from time import process_time
import numpy as np

from . import speed_curve_memory as learner, speed_curve_bank as bank
from . import field_court as c, field_rates_train as train, field_rates_score as audit
from . import rebound_error_train as old

ROOT = bank.ROOT
PARENT = bank.old
NAMES = ("reset","desk","quick","fixed","body_fit","carry")
SOURCE = ROOT/"teachers.npz"


def read_public(row):
    return None if row["reading"] is None else bank.public.Reading(**row["reading"])


def samples(rows,mode):
    memory = []
    for item in rows:
        actor = learner.Curve(mode)
        actor.update(read_public(item))
        memory.append(actor.estimate().values())
    return np.stack(memory)


def old_rates(rows,key):
    actor = PARENT.init(key)
    after = actor.weights()
    if key in ("reset","desk","quick","fixed"):
        return np.repeat(after[None],len(rows),axis=0)
    out = []
    for item in rows:
        u = read_public(item)
        if u is not None and u.old is not None:
            x = np.array(u.old)
            if key=="body_fit":
                x[0] = 0.
            out.append(learner.observation.original.modify(actor.prior,actor.change,x[None])[0])
        else:
            out.append(after)
    return np.stack(out)


def offers(rows,seed,steps=42):
    rng = np.random.default_rng(seed)
    p = np.array([x["params"][1:] for x in rows])
    n,reps,_ = p.shape
    delay = rng.integers(20,53,n)
    scale = rng.uniform(.96,1.04,n)
    errors = rng.normal(0.,1.4,(n,reps,steps))
    errors[rng.random(errors.shape)<.035] = np.nan
    return bank.drops.Drops(p.reshape(-1,p.shape[2]),np.repeat(delay,reps),np.repeat(scale,reps),
                            errors.reshape(n*reps,steps))


def grade(dense,cmd,active):
    """Practice score of the observed peaks within activation. Actual tests
    use CL1956 per-offer contacts, separate from this vectorized calculation.
    """
    n,t = active.shape
    present = (dense[:,:,:,c.CLOSING]>0)&active[:,:,None]
    segments = present.reshape(n,-1).copy()
    segments[:,0] = True
    positions = np.flatnonzero(segments)
    height = np.where(active[:,:,None]&(dense[:,:,:,c.LIVE]>0),dense[:,:,:,c.FREE_Z],-np.inf)
    maxima = np.maximum.reduceat(height.ravel(),positions)[present.ravel()[positions]]
    i,j,k = np.nonzero(present)
    hits = dense[i,j,k]
    id0 = hits[:,c.NUMBER].astype(int)
    rise = np.maximum(0.,maxima-hits[:,14])
    lift = hits[:,c.LIFT]
    margin = ((rise-.032)/.022).clip(0.,1.)*((lift-.018)/.08).clip(0.,1.)
    good = np.zeros((3,n,t+2))
    good[0,i,id0] = (rise>=.045)&(lift>.05)
    good[1,i,id0] = (rise>=.050)&(lift>.05)
    good[2,i,id0] = margin
    result = np.cumprod(good[:,:,2:],axis=-1).sum(axis=-1)
    rate = np.diff(cmd[:,:,1:4],axis=1,prepend=0.)
    jerk = np.diff(rate,n=2,axis=1)
    cost = .00005*(rate**2).mean(axis=2).sum(axis=1)+.00018*(jerk**2).mean(axis=2).sum(axis=1)
    return np.column_stack([result.T,cost])


def utility(grade,reset):
    n,strict,margin,cost = np.moveaxis(grade,-1,0)
    value = .44*n+.38*strict+.5*margin-cost
    value += .46*(n>0)+.27*(n>=2)+.38*(n>=3)
    value -= .4*((reset>=3)&(n<3))+.1*((reset>=1)&(n<1))
    return value


def one(batch,w):
    _,trace = train.play(batch,w,trace=True)
    return grade(*trace[:3])


def group(batch,weights,size=224):
    return np.vstack([one(old.take(batch,slice(i,i+size)),weights[i:i+size])
                      for i in range(0,len(weights),size)])


def teachers(rows,seed=198102):
    t0 = process_time()
    batch = offers(rows,seed)
    count = len(rows)
    repeats = len(batch.params)//count
    result,w = [],[]
    for key in NAMES:
        u = old_rates(rows,key)
        score = group(batch,np.repeat(u,repeats,axis=0))
        result.append(score)
        w.append(u)
        print(key,score[:,0].sum(),int((score[:,0]>=3).sum()),round(process_time()-t0,2),flush=True)
    return dict(seed=seed,exposure=len(batch.params),grades=np.stack(result),actions=np.stack(w),
                cpu=process_time()-t0,names=np.asarray(NAMES))


def init(rows,data,kind="curve"):
    state = samples(rows,"flat" if kind=="flat" else "carry")
    x = learner.features(state,kind)
    weights = data["actions"]
    score = data["grades"]
    u = utility(score,score[0,:,0]).reshape(len(NAMES),len(rows),-1).mean(axis=2)
    mass = (x**1.5).T
    mass /= mass.sum(axis=1,keepdims=True)
    choice = (mass@u.T).argmax(axis=1)
    prior = weights[0,0]
    correction = np.einsum("kn,knd->kd",mass,weights[choice]-prior)
    return prior,correction,choice,x


def branch(data,rows,kind,*,epochs=105,cases=56,size=20,sigma=.6,seed=198103):
    t0 = process_time()
    rng = np.random.default_rng(seed)
    batch = offers(rows,int(data["seed"]))
    prior,start,which,x = init(rows,data,kind)
    reps = len(batch.params)//len(rows)
    optimizers = [train.Population(a,np.random.default_rng(seed+23*(i+1)),sigma=sigma,size=size)
                  for i,a in enumerate(start)]
    print(kind,"initial",which.tolist(),flush=True)
    history,waves = [],[]
    for epoch in range(epochs):
        index = rng.integers(0,len(batch.params),cases)
        cohort = old.take(batch,index)
        r = x[index//reps]
        proposals = np.stack([np.vstack((o.mean,o.proposals())) for o in optimizers],axis=1)
        w = prior+np.einsum("nk,pkd->pnd",r,proposals)
        scores = one(cohort.repeat(size+1),w.reshape(-1,len(prior))).reshape(size+1,cases,-1)
        value = utility(scores,data["grades"][0,index,0])
        centered = value-value.mean(axis=0)
        centered /= np.sqrt(.18+value.var(axis=0))
        objective = centered[1:]@r
        similar = r.sum(axis=0)**2/np.maximum(.00001,(r*r).sum(axis=0))
        for j,o in enumerate(optimizers):
            if similar[j]>2 and np.sum(r[:,j])>.22 and objective[:,j].std()>.002:
                o.update(objective[:,j])
        history.append([epoch,value[0].mean(),value[1:].mean(),scores[0,:,0].mean(),
                        np.mean([o.scale for o in optimizers])])
        waves.append(proposals[0].copy())
        if epoch%15==0 or epoch+1==epochs:
            print(epoch,np.round(history[-1][1:],3),round(process_time()-t0,2),flush=True)
    return dict(kind=kind,prior=prior,start=start,gains=np.stack([o.mean for o in optimizers]),
                seeds=which,cpu=process_time()-t0,history=np.array(history),waves=np.array(waves),
                seed=seed,cases=cases,size=size,sigma=sigma)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=("teachers","curve","constant","flat"))
    parser.add_argument("--epochs",type=int,default=105)
    parser.add_argument("--cases",type=int,default=56)
    parser.add_argument("--size",type=int,default=20)
    parser.add_argument("--sigma",type=float,default=.6)
    parser.add_argument("--seed",type=int,default=198103)
    args = parser.parse_args()
    path = SOURCE if args.kind=="teachers" else ROOT/f"{args.kind}-{args.seed}.npz"
    if path.exists():
        raise FileExistsError(path)
    rows = bank.read(bank.PRACTICE)["rows"]
    result = teachers(rows) if args.kind=="teachers" else branch(dict(np.load(SOURCE)),rows,**vars(args))
    with path.open("xb") as stream:
        np.savez_compressed(stream,**result)


if __name__=="__main__":
    main()
