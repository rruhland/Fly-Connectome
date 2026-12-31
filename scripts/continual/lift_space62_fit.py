"""CL2062. Paired flex practice, direct rank selection with no gradients."""
from pathlib import Path
from time import process_time
from hashlib import sha256
import json
import sys
import numpy as np

from . import field_rates_train as search, lift_space62_practice as practice
from .lift_space62_bank import ROOT,COUNT,paths,load

aim = practice.aim
GEN = 160
SIZE = 20
BATCH = 64
ROLES = ("learned","current")
LOCK = ROOT/"practice.sha256"


def pins():
    sources = {ROOT/n for n in ("PROTOCOL.md","PRACTICE.md","pilot.npz")}
    sources.update(p for split in ("practice","screen","pilot") for _,p in paths(split))
    sources.update(Path("scripts/continual")/f for f in ("steer_flight56.py","steer_flight56_practice.py",
        "steer_flight56_bank.py","steer_flight56_fit.py","adaptive_drift52_fit.py","adaptive_drift52.py",
        "adaptive_drift52_bank.py","field_rates_train.py","response_rate39_practice.py"))
    sources.update(Path("scripts/continual")/f for f in ("lift_space62.py","lift_space62_practice.py",
                   "lift_space62_bank.py","lift_space62_fit.py"))
    sources.update((practice.old.LOCK,practice.old.weights("learned")))
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in sorted(sources))


def select(data,rng):
    first = np.arange(0,len(data.seed),COUNT*2)
    paired = []
    for i in range(8):
        choices = first[data.seed[first]%8==i]
        for idx in rng.choice(choices,4,replace=False):
            j = idx+rng.integers(COUNT)
            paired.extend([j,j+COUNT])
    return np.array(paired)


def criterion(values):
    margin,power,strict,_,smooth,_,turns,stop,r2,h2,v2,_,r3,h3,v3,_ = values.transpose(2,0,1)
    def quality(height,speed):
        return np.clip((height-.014)/.042,0.,1.)*np.clip((speed+.01)/.13,0.,1.)
    def center(r):
        return np.clip((.079-r)/.063,0.,1.)
    def launch(height,speed):
        return np.clip((height-.015)/.042,0.,1.)*np.clip((speed+.005)/.23,0.,1.)
    start = quality(h2,v2)
    continuation = start*quality(h3,v3)
    value = (margin+1.45*(power>=2)+.85*(strict>=2)+1.10*(power>=3)+.45*smooth+
             .1*center(r2)+.36*center(r3)*start+.8*continuation+
             .75*launch(h2,v2)+1.3*start*launch(h3,v3)-.06*turns-.024*stop)
    lost = (1.15*((power[:1]>=1)&(power==0))+.96*((power[:1]>=2)&(power<=1))+
            .66*((power[:1]>=3)&(power<=2)))
    difference = (value-value[:1]-lost).reshape(len(value),-1,2)
    both = (power>=2).reshape(len(value),-1,2).all(axis=2).mean(1)
    return .75*difference.mean((1,2))+.25*difference.min(2).mean(1)+.75*(both-both[0])


def weights(role):
    return ROOT/f"rates-{role}.npz"


def fit(role):
    if role not in ROLES:
        raise ValueError(role)
    if LOCK.exists():
        assert LOCK.read_text()==pins()
    else:
        with LOCK.open("x") as f:
            f.write(pins())
    if weights(role).exists():
        return
    data = load("practice")
    zero = np.zeros(aim.DIM)
    start = zero.copy()
    start.reshape(-1,2)[2] = [2.,1.]
    steer = practice.old.models()['learned']
    opt = search.Population(start,np.random.default_rng(620046),sigma=.51,size=SIZE)
    rng = np.random.default_rng(620047)
    draw,metrics,means = [],[],[]
    t = process_time()
    backup = ROOT/f"progress-{role}.npz"
    if backup.exists():
        with np.load(backup,allow_pickle=False) as z:
            opt.rng.bit_generator.state = json.loads(str(z["proposals"]))
            rng.bit_generator.state = json.loads(str(z["samples"]))
            opt.scale = float(z["scale"])
            for k in ("mean","path","motion","cov"):
                setattr(opt,k,z[k])
            draw,metrics,means = (list(z[k]) for k in ("draw","metrics","means"))
            t -= float(z["cpu"])
    for j in range(len(draw),GEN):
        ix = select(data,rng)
        proposal = np.vstack([zero,opt.mean,opt.proposals()])
        samples = data.take(np.tile(ix,len(proposal)))
        context = samples.context[:,1]*(role=="learned")
        y = practice.play(samples,np.repeat(proposal,BATCH,axis=0),context,steer)
        values = y.reshape(len(proposal),BATCH,-1)
        score = criterion(values)
        draw.append(ix)
        means.append(opt.mean.copy())
        metrics.append([score[1],opt.scale,*values[0].mean(0),*values[1].mean(0)])
        opt.update(score[2:])
        if not (j+1)%16:
            part = ROOT/f"partial-{role}.npz"
            with part.open("wb") as f:
                np.savez_compressed(f,mean=opt.mean,path=opt.path,motion=opt.motion,cov=opt.cov,scale=opt.scale,
                    samples=json.dumps(rng.bit_generator.state),proposals=json.dumps(opt.rng.bit_generator.state),
                    draw=draw,metrics=metrics,means=means,cpu=process_time()-t)
            part.replace(backup)
            print(role,j+1,np.mean(metrics[-16:],axis=0)[[0,1,3,19]].round(3),round(process_time()-t,2),flush=True)
    with weights(role).open("xb") as f:
        np.savez_compressed(f,params=opt.mean,draw=draw,metrics=metrics,means=means,cpu=process_time()-t)


def models():
    assert LOCK.read_text()==pins()
    params = {}
    for name in ROLES:
        with np.load(weights(name),allow_pickle=False) as z:
            if params:
                np.testing.assert_array_equal(draw,z["draw"])
            else:
                draw = z["draw"]
            params[name] = z["params"]
    return params


def screen():
    t = process_time()
    params = models()
    data = load("screen")
    results = {}
    steer = practice.old.models()["learned"]
    for k in ("ordinary","lateral","current","learned","zero","reverse"):
        w = np.zeros(aim.DIM) if k in ("ordinary","lateral") else params.get(k,params["learned"])
        x = data.context[:,1]*{"learned":1.,"lateral":1.,"reverse":-1.}.get(k,0.)
        y = practice.play(data,w,x,steer*(k!='ordinary'))
        results[k] = y
        print(k,[(y[:,1]>=n).sum() for n in (1,2,3)],y[:,[8,9,12,13]].mean(0).round(4),flush=True)
    with (ROOT/"screen.npz").open("xb") as f:
        np.savez_compressed(f,**results,cpu=process_time()-t)


if __name__=="__main__":
    for k in sys.argv[1:]:
        if k=="screen":
            screen()
        else:
            fit(k)
