"""CL1992. Population search over active displacement, power motor fixed."""
import argparse
from dataclasses import replace
from time import process_time
import numpy as np

from . import edge_return_practice as work, edge_return_shift as law
from .edge_return_practice import ROOT, prior

SEED = 199203
FITS = ("all","tilt","side")


def archive(label):
    return ROOT/f"fit-{label}-{SEED}.npz"


def qualities(g, original):
    n,strict,margin,effort = np.moveaxis(g,-1,0)
    a,b = original[:,0],original[:,1]
    points = .55*n+.34*strict+.55*margin-1.5*effort
    for k,p,penalty in ((1,1.1,2.4),(2,.45,.56),(3,.95,.6),(4,.35,.4)):
        points += p*(n>=k)-penalty*((a>=k)&(n<k))
    points -= .6*((b>0)&(strict<1))
    return points


def run(batch,params,mode):
    def target(obs,gap,speed,ref,q,state):
        return law.target(params,obs,state)
    return work.play(batch,"follow",target,mode)


def fit(mode,epochs=128,shots=50,size=20,seed=SEED):
    start = process_time()
    rng = np.random.default_rng(seed)
    data = work.pool("practice",seed+1)
    base = prior.player("curve").weights()
    n = len(data.tilt)
    cold = rng.random(n)<.18
    data.weights[cold] = base
    data.state[cold] = [.65,0.,0.,0.]
    # Perturb the idle angle once per simulated installation.
    data.tilt[:] += np.repeat(rng.normal(0.,.004,n//5),5)
    # An independent optimizer RNG keeps the chronological offers paired.
    search = prior.p.train.Population(law.initialize(),np.random.default_rng(seed+2),
                                      sigma=.82,size=size)
    history,means = [],[]
    for j in range(epochs):
        # All proposals see the same 50 lanes, including the zero-displacement control.
        candidates = np.vstack([np.zeros(law.DIM),search.mean,search.proposals()])
        count = len(candidates)
        ix = rng.integers(0,n,shots)
        batch = data.take(np.tile(ix,count))
        scores = run(batch,np.repeat(candidates,shots,axis=0),mode).reshape(count,shots,4)
        val = qualities(scores,scores[0])
        diff = val[2:]-val[0]
        score = (diff/np.sqrt(3.+.08*val[2:].var(axis=0))).mean(axis=1)
        means.append(search.mean.copy())
        search.update(score)
        gain = (val[1]-val[0]).mean()
        trip = np.sum(scores[:2,:,0]>=3,axis=1)
        history.append([gain,score.mean(),score.max(),search.scale,*trip])
        if j%20==0 or j+1==epochs:
            print(mode,j,np.round(history[-1],3),round(process_time()-start,1),flush=True)
    return dict(cpu=process_time()-start,history=np.array(history),gains=search.mean,
                means=np.array(means),init=law.initialize(),seed=seed,shots=shots,size=size,
                mode=mode,epochs=epochs)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=FITS)
    args = parser.parse_args()
    path = archive(args.mode)
    if path.exists():
        raise FileExistsError(path)
    result = fit(args.mode)
    with path.open("xb") as out:
        np.savez_compressed(out,**result)
