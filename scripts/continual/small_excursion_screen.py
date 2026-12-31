"""CL2002. Cost and prediction of an independent continuation after calibration."""
from time import process_time
import numpy as np

from . import field_drops as d, field_rates_score as audit
from . import small_excursion_setup as setup, small_excursion_predict as public
from .small_excursion_setup import ROOT, c

SEED = 200200
MOVES = [(0,0,0)]
for a in (1,2,3,4):
    for s in (-a,a):
        MOVES.extend(((s,0,0),(s,0,-s),(s,-s,0)))
        if a<=2:
            MOVES.append((s,-2*s,s))
SCREEN = ROOT/"screen.npz"


def delay(p,beta):
    for at,width in ((31,9),(144,8),(168,8)):
        gains = p[:,at:at+3*width].reshape(len(p),3,width)
        before = np.pad(gains[:,:,:7],((0,0),(0,0),(1,0)))
        gains[:,:,:8] += beta*(before-gains[:,:,:8])


def draw(rng,n):
    kind = rng.choice(4,size=n,p=[.53,.16,.16,.15])
    p = np.empty((n,192))
    for j,name in enumerate(("desk","broad","lively","quick")):
        index = np.flatnonzero(kind==j)
        if len(index):
            p[index] = d.draw(rng,len(index),1,name).params
    beta = rng.uniform(.10,.42,(n,3,1))*(rng.random((n,1,1))<.27)
    delay(p,beta)
    return p,kind


def noise(rng,n,*,phase=.49,sigma=.10):
    drift = rng.uniform(-phase,phase,(n,1,3))
    return drift+rng.normal(0.,sigma,(n,public.INTERVALS+1,3))


def signal(trace,u,move,error):
    q = np.pad(trace[:,:public.INTERVALS,2:5],((0,0),(1,0),(0,0)))
    return public.evidence(np.rint(q+error),u[:,:public.INTERVALS,1:4],move)


def evaluation(world):
    """Disjoint teacher targets. Each larger motion starts after the prefix."""
    rate = np.array([4,8,8,8,4,0,-4,-8,-8,-8,-4,0])
    refs = np.cumsum(rate)
    x = np.zeros((world.size,12,5))
    x[:,:,1:4] = refs[None,:,None]
    samples = []
    for s in (-1.,1.):
        lane = world.fork()
        setup.blank(lane)
        q = lane.advance(x*s)[:,:,2:5]
        samples.append(q)
    return np.stack(samples,axis=1)


def fit(x,y):
    x0,y0 = x.mean(axis=0),y.mean(axis=0)
    center = x-x0
    cov = center.T@center+4.*np.eye(x.shape[1])
    return public.Forecast(x0,y0,np.linalg.solve(cov,center.T@(y-y0)))


def prepare_values(p,step,errors):
    world,u,q = setup.prepare(p,step)
    x = signal(q,u,step,errors)
    target = evaluation(world)
    q = np.pad(q,((0,0),(1,0),(0,0)))
    path = abs(np.diff(q[:,:,2:5],axis=1)).sum(axis=(1,2))
    radius = 1.e3*np.linalg.norm(q[:,:,c.FACE],axis=2)
    cost = np.column_stack([path,radius.max(axis=1),radius[:,-1]])
    return x,target,cost


def measure(x,y,train):
    shape = y.shape
    reg = fit(x[:train],y[:train].reshape(train,-1))
    truth = y[train:]
    model = reg.response(x[train:]).reshape(-1,*shape[1:])
    mean = reg.mean.reshape(shape[1:])
    def describe(t):
        a = abs(t-truth)
        return np.column_stack([a.mean(axis=(1,2,3)),a[:,:,:5].mean(axis=(1,2,3)),
                                a.mean(axis=(1,2))])
    return describe(model),describe(mean)


def main():
    start = process_time()
    rng = np.random.default_rng(SEED)
    n,train = 1440,960
    p,kind = draw(rng,n)
    errors = noise(rng,n)
    scores,costs = [],[]
    for step in MOVES:
        x,y,path = prepare_values(p,step,errors)
        future,base = measure(x,y,train)
        scores.append(np.stack([future,base],axis=1))
        costs.append(path[train:])
    score = np.array(scores)
    cost = np.array(costs)
    means = score.mean(axis=1)
    drop = means[:,1,0]-means[:,0,0]
    useful = (drop>=.85*drop.max())&(drop>.10*means[:,1,0])
    if not useful.any():
        raise RuntimeError("No short pulse met the screening criterion")
    choose = min(np.flatnonzero(useful),key=lambda i:(sum(abs(x) for x in MOVES[i]),
                 cost[i,:,0].mean(),cost[i,:,2].mean()))
    for i,step in enumerate(MOVES):
        print(step,np.round([*means[i,:,0],drop[i],*cost[i].mean(axis=0)],4),
              "chosen" if i==choose else "",flush=True)
    cpu = process_time()-start
    with SCREEN.open("xb") as stream:
        np.savez_compressed(stream,cpu=cpu,train=train,moves=MOVES,chosen=choose,
                            metric=score,cost=cost,kind=kind[train:],seed=SEED)
    print("cpu",round(cpu,2),flush=True)


if __name__=="__main__":
    main()
