"""CL1699. Learn one feedback law across unobserved spin."""
import json
from pathlib import Path
import sys

import numpy as np

from . import spin_options as grid
from .spin_options import run, src, fit, ref, motor, timing, film

ROOT = Path('artifacts/cl1699_paired_spin_drive')
MODES = ('paired','original')
N,ROUNDS = 48,12
SHOULDER = np.zeros((4,3))
SHOULDER[0] = grid.EARLY[6]


def design(e):
    # The first observation after positive vz is the earliest new cue.
    z = np.zeros((len(e['frames']),4))
    i,s = fit.evidence(e['frames'])
    z[:i,0] = 1.
    if s is not None:
        for t in range(i,len(z)):
            f = e['frames'][t]
            c = f['choice']
            strong = c['ratio']>.71 if c['ratio']!=.55 else s>.68
            if strong:
                z[t,1:] = grid.prior.basis([t-i],[0.,3.,6.])[0]
    return z


def motion(e,q,u):
    k,t = e['r']['start'],e['stop']
    actual = q[:,k:t+1]
    issued = u[:,k-1:t,1:4]*run.STEP
    a,b = fit.turns(actual),fit.turns(issued)
    tail = np.linalg.norm(np.diff(q[:,t:t+16],axis=1),axis=2).sum(1)
    jerk = np.diff(issued,n=3,axis=1)
    cost = .38*a+.20*b+.14*tail+.20*np.maximum(0.,tail-1.4)**2
    if jerk.shape[1]:
        cost += 1.2*np.mean(jerk**2,axis=(1,2))
    return cost,a,b,tail


def score(y,e):
    n = run.fit.prev.count(y,e['deadline'])
    high = run.fit.prev.count(y,e['deadline'],50)
    return n+1.5*(n>0)+.6*high+.35*(n>=2)


def correct(w,e):
    return fit.rates(e['baseline'],e['design'],w)


def prepare(e):
    e['baseline'] = fit.baseline(e)
    e['design'] = design(e)
    return e


def worlds(p,mode):
    assert mode in MODES
    for s in ((None,*grid.SPINS) if mode=='paired' else (None,)):
        for t in grid.TIMES:
            pp = timing.desynchronize(p,t)
            if s is not None:
                pp[138] = s
            yield pp


def evaluate(play,sim,batch,mode,w):
    advantages = []
    for hist in batch:
        states = run.start(len(w))
        for e in hist:
            p = e['p'][0]
            u,q = play(p,e,correct(w,e),states)
            np.testing.assert_array_equal(u[0],e['tape'])
            motor.check_commands(e,u)
            y = np.stack([score(sim(alt,u,e['setup']),e) for alt in worlds(p,mode)])
            gain = y-y[:,:1]
            net = gain+.8*gain.clip(max=0)
            cost = motion(e,q,u)[0]
            v = .5*net.mean(0)+.25*net[0]+.25*(y.min(0)-y[:,0].min())-cost
            advantages.append(v-v[0])
    return np.mean(advantages,axis=0)-.0005*np.mean(w*w,axis=(1,2))


def learn(mode):
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(grid.__file__),Path(fit.__file__),
             grid.ROOT/'results.json.gz',Path(grid.prior.__file__),Path(motor.__file__),
             Path(timing.__file__),fit.FIT,*run.sources()]
    batch = [[prepare(e) for e in hist if e['frames']]
             for panel in film.PANELS for hist in film.histories(files,panel)]
    rng = np.random.default_rng(169900)
    trace = []
    best = mean = zero = np.zeros_like(SHOULDER)
    spread = np.full_like(mean,4.)
    with fit.runtime() as (play,sim):
        for j in range(ROUNDS):
            d = rng.normal(size=(N//2,*mean.shape))*spread
            w = np.concatenate(([zero,SHOULDER,best,mean],mean+d,mean-d)).clip(-14,14)
            value = evaluate(play,sim,batch,mode,w)
            elite = np.argsort(-value,kind='stable')[:8]
            best = w[elite[0]]
            assert value[0]==0 and np.isfinite(value).all()
            trace.append(dict(value=float(value.max()),shoulder=float(value[1]),w=best.tolist()))
            mean = .2*mean+.8*w[elite].mean(0)
            spread = np.maximum(.3,.45*spread+.55*w[elite].std(0))
            print(mode,j,value.max(),value[1],ref.job.cpu(),flush=True)
    with (ROOT/f'{mode}.json').open('x') as f:
        json.dump(dict(mode=mode,weights=best.tolist(),trace=trace,cpu=ref.job.cpu(),
                       pins=src.pins(files)),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    learn(sys.argv[1])
