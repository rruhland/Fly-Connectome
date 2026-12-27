"""CL1770. Learn intrinsic timing correction from disturbed practice flights."""
from contextlib import contextmanager
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import resource
from time import process_time
from unittest.mock import patch

import numpy as np

ROOT = Path("artifacts/cl1770_bounce_alternative")
PROTOCOL = ROOT/"PROTOCOL.md"
LOCK = "4d678449e8ea058b9b95ce42c58cb0d929f694164ec0878dcf163c1af5f61a92"
FIT = ROOT/"fit.json"
DELTA = .050
DIM = (2,5,3)


def cpu():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+children.ru_utime+children.ru_stime


def rates(x, h, gains):
    """Current optical lead, per-axis bias, estimated response, issued and
    measured rate and lag. The public joint signals enter in CL1608 decision().
    """
    x, h, gains = map(np.asarray, (x,h,gains))
    if x.shape != (len(h),35) or gains.shape != (len(gains),*DIM):
        raise ValueError("Expected CL1608 inputs and two sets of five gains per pitch axis")
    t = (h[:,None]-[3.5,0.])/1.9
    b = np.exp(-.5*t*t)
    b /= np.maximum(1.,b.sum(axis=1,keepdims=True))
    z = np.broadcast_to(x,(len(gains),*x.shape)).copy()
    y = (b @ gains.reshape(len(gains),2,15)).reshape(len(gains),len(h),5,3)
    for i, slot in enumerate((2,3,5,8,7)):
        z[:,:,slot::11] += y[:,:,i]
    return z


def fork_source(src):
    """Evaluator only. Reuse two *unused* slots under the constant law."""
    # The outer interface takes nonnegative damping and ratio. Repurpose
    # them as positive and negative disturbance magnitudes after zeroing
    # both on their sole uses in the original constant restitution law.
    for key, value in (
        ("b=-approach*s.damping;", "b=0.;"),
        ("q=s.ratio*(1+4*r*r/(.076*.076));", "q=0.;"),
        ("auto hit=hits+7*count++;",
         "if(count==0) v[2]+=s.damping-s.ratio;\n                    auto hit=hits+7*count++;"),
        ("hit[6]=apparent;", "hit[6]=v[2];"),
    ):
        if src.count(key) != 1:
            raise ValueError("Unexpected impact source at "+key)
        src = src.replace(key,value)
    return src


@contextmanager
def runtime(base):
    motor = base.fit.motor
    modified = fork_source(motor.source())
    with (base.fit.runtime() as (play,original),
          patch.object(base.fit.law,"source",return_value=modified),
          base.fit.law.runtime(base.fit.fork) as changed):
        def triplet(p,u,setup):
            if tuple(setup) != (p[109],0.,0.):
                raise ValueError("Only constant material")
            return np.stack([changed(p,u,(p[109],max(0.,d),max(0.,-d)))
                             for d in (-DELTA,0.,DELTA)])
        yield play,original,triplet


def spans(h):
    """Continuous equal-height return times in ms. Caller masks missing hits."""
    if h.ndim != 4 or h.shape[0] != 3 or h.shape[-1] != 7:
        raise ValueError("Expected minus, nominal, plus by motor and collision")
    c = h[:,:,1]
    arrived = (c[:,:,3]>0).all(axis=0)
    stamp = c[:,:,3]
    incoming = np.ptp(stamp,axis=0)*1000.
    returned = np.ptp(stamp+2*c[:,:,6]/9.81,axis=0)*1000.
    return arrived,incoming,returned


def grades(base,h,deadline):
    count = base.run.fit.prev.count
    return np.stack([[count(y,deadline,mm) for y in h] for mm in (45,50)])


def cost(h,n):
    arrived,_,returned = spans(h)
    valid = arrived & (n.min(axis=0)>0)
    return np.where(valid,np.minimum(returned/60.,1.),1.)


def objective(n,high,motion,span,gains,weight):
    """Each datum is an attempt, shared equally across all proposals."""
    value = n+.8*high+.6*(n>0)+.4*(n>1)+.6*(n>2)
    score = .35*value[:,1]+.30*value.mean(axis=1)+.35*value.min(axis=1)
    delta = score-score[:,:1]
    utility = (delta+.85*delta.clip(max=0)-.50*(motion-motion[:,:1])
               -weight*(span-span[:,:1]))
    return utility.mean(axis=0)-.0015*(gains*gains).mean(axis=(1,2,3))


def cases(previous,files,train):
    base = previous.base
    examples = previous.episodes(files)
    lo,hi = (0,72) if train else (72,160)
    for e,data,old in islice(examples,lo,hi):
        assert (data["panel"]<=1693) == train
        x = base.fit.baseline(e)
        h = np.array([t["choice"]["originalH"] for t in e["frames"]])
        state = base.run.start(1)[0]
        state[:24] = data["initial"][0]
        yield e,x,h,state,old


def evaluate(previous,engines,sample,gains,weight,verify):
    play,original,triplet = engines
    base = previous.base
    records = []
    for e,x,h,state,old in sample:
        p, = e["p"]
        features = rates(x,h,gains)
        cmd,pos = play(p,e,features,np.repeat(state[None],len(gains),axis=0))
        previous.validate(e,cmd)
        hits = triplet(p,cmd,e["setup"])
        n,high = grades(base,hits,e["deadline"])
        if verify:
            expected = original(p,cmd,e["setup"])
            np.testing.assert_array_equal(hits[1,:,:,:6],expected[:,:,:6])
            np.testing.assert_array_equal(cmd[0,:,1:4],old["active"]["pitch"][0])
            assert n[1,0] == old["active"]["hits"][0]
            assert high[1,0] == old["active"]["high"][0]
        motion = base.motion.motion(e,pos,cmd)[0]
        records.append((n,high,motion,cost(hits,n)))
    n,high,motion,penalty = map(np.stack,zip(*records,strict=True))
    scores = objective(n,high,motion,penalty,gains,weight)
    assert scores[0] == 0 and np.isfinite(scores).all()
    return scores,n[:,1].sum(0),n.min(1).sum(0),penalty.mean(0)


def search(previous,engines,sample,weight):
    rng = np.random.default_rng(177000)
    mean = best = np.zeros(DIM)
    std = np.full(DIM,1.1)
    trace = []
    for j in range(16):
        noise = .7*(rng.normal(size=(24,*DIM))+rng.normal(size=(24,2,5,1)))*std
        gains = np.concatenate(([np.zeros(DIM),best,mean],mean+noise,mean-noise)).clip(-5.,5.)
        score,hits,floor,loss = evaluate(previous,engines,sample,gains,weight,j==0)
        order = np.argsort(-score,kind="stable")
        i = order[0]
        best = gains[i]
        elite = gains[order[:8]]
        mean = .7*elite.mean(0)+.3*mean
        std = np.maximum(.12,.60*std+.40*elite.std(0))
        trace.append(dict(round=j+1,score=score[i],hits=hits[[0,i]],floor=floor[[0,i]],
                          loss=loss[[0,i]],cpu=cpu()))
        print(weight,trace[-1],flush=True)
    return dict(gains=best,weight=weight,trace=trace)


def inputs(previous):
    assert sha256(PROTOCOL.read_bytes()).hexdigest() == LOCK
    return [Path(__file__),PROTOCOL,Path(previous.__file__),*previous.inputs(),
            Path(previous.base.fit.prior.__file__),Path(previous.base.motion.fit.__file__)]


def main():
    from . import strike_revision as previous
    files = inputs(previous)
    all_cases = list(cases(previous,files,True))
    assert len(all_cases) == 72
    sample = [row for row in all_cases if len(row[1])]
    with runtime(previous.base) as engines:
        fits = {name:search(previous,engines,sample,w)
                for name,w in (("contraction",1.5),("score",0.))}
    out = dict(attempts=len(all_cases),active=len(sample),fits=fits,
               pins=previous.base.src.pins(files),cpu=cpu())
    with FIT.open("x") as file:
        json.dump(out,file,allow_nan=False,default=lambda v:v.tolist())
        file.write("\n")
    print(cpu())


if __name__ == "__main__":
    main()
