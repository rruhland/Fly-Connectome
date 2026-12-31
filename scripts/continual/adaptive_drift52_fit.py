"""CL2052. Independent practice on delayed optical observations and signed arms."""
from time import process_time
from pathlib import Path
from hashlib import sha256
import json
import sys

import numpy as np

from . import field_rates_train as search, response_rate39_practice as previous
from .response_rate39_practice import fast,steering,rate,c
from .adaptive_drift52_bank import policy,delivery,live,TICKS,ROOT,original,load,paths

GENERATIONS = 192
BATCH = 40
POPULATION = 24
WEIGHTS = ROOT/"weights.npz"
LOCK = ROOT/"practice.sha256"


def play(data,parameters,context,trace=False):
    n = len(data.params)
    plant = delivery.sim.Court(data.params,data.law)
    view = fast.Side(fast.d.Drops(data.params,data.delay,data.scale,data.vertical),plant.start,data.horizontal)
    frame = fast.motor.Frame(n,"follow","side")
    evaluator = previous.Grade(n,TICKS)
    ref = np.zeros((n,3))
    step = ref.copy()
    q = np.zeros((n,TICKS+1,3))
    tape = np.zeros((n,TICKS+1,5))
    gain = policy.gains(parameters,context)
    goals = live.coefficients("side")[0]
    records = []
    ended = np.zeros(n,bool)
    for k in range(TICKS):
        gap,speed,_,offset,vx,fresh = view.read(k)
        started = k>=data.start
        ended |= started & (view.since>5)
        on = started & ~ended
        obs = frame.read(np.zeros(n),offset,vx,on & fresh)
        goal = steering.target(goals,obs,data.state)
        actual = np.rint(q[:,k])
        delta = actual-np.rint(q[:,max(0,k-1)])
        old = policy.adapt(gain,data.weights,actual,delta,gap,speed,offset)
        w = rate.modify(original(),np.zeros(n),old,ref,step,actual,delta,gap,speed)
        step = frame.rates(w,ref,step,actual,delta,gap,speed,goal,on)
        ref = ref+step
        tape[:,k+1,1:4] = ref
        dense = plant.step(tape[:,k+1],dense=True)
        view.record(dense)
        evaluator.add(dense,on)
        q[:,k+1] = dense[:,-1,2:5]
        if trace:
            records.append((dense,on.copy()))
    result = evaluator.finish(tape[:,:,1:4],q)
    v = np.diff(q,axis=1)
    turns = ((v[:,1:]*v[:,:-1]<0.)&(abs(v[:,1:])>.65)&(abs(v[:,:-1])>.65)).sum(axis=(1,2))
    future = plant.advance(np.repeat(tape[:,[-1]],11,axis=1))[:,:,2:5]
    coast = np.linalg.norm(np.diff(future,axis=1,prepend=q[:,[-1]]),axis=2).sum(axis=1)
    result = np.column_stack([result,turns,coast])
    if trace:
        return result,tape,tuple(np.stack(x,axis=1) for x in zip(*records))
    return result


def criterion(out):
    margin,series,strict,_,smooth,_,turns,stop = out.transpose(2,0,1)
    value = (margin+.75*(series>=2)+1.3*(series>=3)+.35*(strict>=2)+.48*smooth
             -.036*turns-.013*stop)
    lost = .73*((series[:1]>=1)&(series==0))+.57*((series[:1]>=2)&(series<=1))
    return (value-value[:1]-lost).mean(axis=1)


def check():
    t = process_time()
    data = load("develop").take(np.arange(48))
    test = np.random.default_rng(520066).normal(0.,.35,policy.DIM)
    result,tape,(dense,on) = play(data,test,data.context,True)
    old = delivery.sim.Court(data.params,data.law)
    np.testing.assert_array_equal(old.advance(tape[:,1:],dense=True),dense)
    from . import pitch_field
    for j,flag in enumerate(on):
        end = max((k+1 for k,v in enumerate(flag) if v),default=0)
        scene = dense[j,:end]
        h = c.contacts(scene)
        peaks = pitch_field.common_heights(scene,c)
        assert pitch_field.streak(h,peaks,.045)==result[j,1]
        assert pitch_field.streak(h,peaks,.050)==result[j,2]
    baseline = np.zeros(policy.DIM)
    a = play(data,test,data.context*0.,True)[1]
    b = play(data,baseline,data.context,True)[1]
    np.testing.assert_array_equal(a,b)
    print("Pilot",len(result),result.mean(0),process_time()-t,flush=True)


def pins():
    files = [ROOT/k for k in ("PROTOCOL.md","BANK.md","PRACTICE.md")]
    files += [p for name in ("develop","screen") for _,p in paths(name)]
    files += [Path(f).resolve().relative_to(Path.cwd()) for f in
              (Path(__file__),Path(policy.__file__),Path(__file__).with_name("adaptive_drift52_bank.py"))]
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in sorted(files))


def fit():
    if LOCK.exists():
        assert LOCK.read_text()==pins()
    else:
        with LOCK.open("x") as f:
            f.write(pins())
    data = load("develop")
    sets = [np.flatnonzero((data.seed%4==i)&(data.context[:,0]>0)) for i in range(4)]
    zero = np.zeros(policy.DIM)
    opt = search.Population(zero,np.random.default_rng(520061),sigma=.245,size=POPULATION)
    rng = np.random.default_rng(520062)
    metrics,means,draws = [],[],[]
    start = process_time()
    backup = ROOT/"progress.npz"
    if backup.exists():
        with np.load(backup,allow_pickle=False) as prior:
            for k in ("mean","motion","path","cov"):
                setattr(opt,k,prior[k])
            opt.scale = float(prior["scale"])
            opt.rng.bit_generator.state = json.loads(str(prior["optimizer"]))
            rng.bit_generator.state = json.loads(str(prior["batch"]))
            metrics,means,draws = [list(prior[k]) for k in ("metrics","means","draws")]
            start -= float(prior["cpu"])
    for epoch in range(len(means),GENERATIONS):
        ix = np.concatenate([rng.choice(v,BATCH//4,replace=False) for v in sets])
        proposals = np.vstack([zero,opt.mean,opt.proposals()])
        sample = data.take(np.tile(ix,len(proposals)))
        out = play(sample,np.repeat(proposals,BATCH,axis=0),sample.context)
        out = out.reshape(len(proposals),BATCH,-1)
        scores = criterion(out)
        draws.append(ix)
        means.append(opt.mean.copy())
        metrics.append([scores[1],opt.scale,*out[0].mean(0),*out[1].mean(0)])
        opt.update(scores[2:])
        if not (epoch+1)%16:
            partial = ROOT/"working.npz"
            with partial.open("wb") as f:
                np.savez_compressed(f,mean=opt.mean,scale=opt.scale,motion=opt.motion,path=opt.path,cov=opt.cov,
                    batch=json.dumps(rng.bit_generator.state),optimizer=json.dumps(opt.rng.bit_generator.state),
                    means=means,metrics=metrics,draws=draws,cpu=process_time()-start)
            partial.replace(backup)
            print(epoch+1,np.array(metrics[-16:]).mean(0)[[0,1,3,11]].round(3),
                  round(process_time()-start,2),flush=True)
    with WEIGHTS.open("xb") as f:
        np.savez_compressed(f,params=opt.mean,means=means,draws=draws,metrics=metrics,cpu=process_time()-start)


def screen():
    assert LOCK.read_text()==pins()
    start = process_time()
    data = load("screen")
    params = np.load(WEIGHTS)["params"]
    results = {}
    for key,signal in (("ordinary",data.context*0.),("learned",data.context),
                       ("reversed",data.context*[1.,-1.,1.,1.])):
        row = play(data,params,signal)
        print(key,len(row),np.mean(row,axis=0).round(3),
              [(row[:,1]>=v).sum() for v in (1,2,3,4)],flush=True)
        results[key] = row
    with (ROOT/"screen.npz").open("xb") as f:
        np.savez_compressed(f,**results,cpu=process_time()-start)


if __name__=="__main__":
    for k in sys.argv[1:]:
        {"check":check,"fit":fit,"screen":screen}[k]()
