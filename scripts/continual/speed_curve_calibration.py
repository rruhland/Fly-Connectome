"""CL1981. Accuracy diagnostics on practice data only."""
from pathlib import Path
from time import process_time
import argparse
import numpy as np

from . import speed_curve as observe, rebound_error_transfer as previous
from . import rebound_error_panels as earlier, field_rates_score as score

ROOT = Path("artifacts/cl1981_speed_curve")
GROUPS = ("weak","lively","nonlinear","dissipative","delayed","historical","mixed","quick")


def draw(rng,k,n):
    group = GROUPS[k]
    old = ("desk","elastic","damped","damped","delay","ordinary","broad","quick")[k]
    p = earlier.draw(rng,old,n)
    if group=="dissipative":
        p[:,142] = rng.uniform(.38,.66)
        p[:,143] = rng.uniform(.007,.035)
    return p


def evaluate(p,u,seed,scene,changed):
    row,history,_ = previous.trial(u,p,seed,scene,changed=changed,details=True,normalized=True)
    trace = observe.Trace()
    for args in history:
        trace.observe(*args)
    value = trace.reading()
    pairs = np.zeros((observe.TURN_COUNT,10))
    teacher = np.zeros((observe.TURN_COUNT,3))
    for j,hit in enumerate(row["hits"][:observe.TURN_COUNT]):
        teacher[j] = hit[3],hit[5],hit[6]
    if value is not None:
        pairs[:,:6] = value.arcs
        for j,a in enumerate(value.arcs):
            if a[2] and row["hits"]:
                h = min(row["hits"],key=lambda x:abs(x[3]+.04-a[3]))
                if abs(h[3]+.04-a[3])<.035:
                    pairs[j,6:] = [h[3],h[5],h[6],h[0]]
    return pairs,teacher,row["power"],row["active"]


def summarize(out,truth=None):
    for k,a in enumerate(np.moveaxis(out,-2,0)):
        seen = a[:,2]>0.
        y = a[a[:,6]>0.]
        if len(y)<2:
            print(k,"usable",len(y))
            continue
        print(k,"seen",seen.sum(),"matched",len(y),"clean",round(y[:,2].mean(),3),
              "mae speed,ratio,lift",np.mean(abs(y[:,[0,1,4]]-y[:,[7,8,9]]),axis=0).round(3),
              "ratio bias",round(np.mean(y[:,1]-y[:,8]),3),
              "ratio r",round(np.corrcoef(y[:,1],y[:,8])[0,1],3))


def calibrate(seed=198100,count=384):
    t0 = process_time()
    rng = np.random.default_rng(seed)
    w = [np.load(score.MOTORS[k])["weights"] for k in ("broad","desk","quick")]
    tests = []
    for i in range(count):
        p = draw(rng,i%len(GROUPS),1)[0]
        x = w[0 if i<count//2 else int(rng.integers(3))]
        key = 100*seed+10000+i
        tests.append(evaluate(p,x,key,key,i//len(GROUPS)%3==2))
    a,b,n,ok = map(np.array,zip(*tests,strict=True))
    print("activated",ok.sum(),"returns",n.sum())
    summarize(a)
    return dict(turns=a,teacher=b,power=n,active=ok,cpu=process_time()-t0,seed=seed)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=198100)
    p.add_argument("--count",type=int,default=384)
    args = p.parse_args()
    out = calibrate(args.seed,args.count)
    with (ROOT/f"calibration-{args.seed}.npz").open("xb") as stream:
        np.savez_compressed(stream,**out)
