"""Learn recurrent coefficients by population search on responsive drops."""
from pathlib import Path
import argparse
from time import process_time
import numpy as np

from . import field_drops as d, field_rates as motor, field_court as c

ROOT = Path("artifacts/cl1956_field_rates")
DT = 1/30.


def play(drops,weights,*,mode="normal",trace=False):
    n,total = drops.errors.shape
    w = np.broadcast_to(weights,(n,motor.DIM))
    world = c.Court(drops.params)
    camera = d.Side(drops,world.start)
    prev_q = np.zeros((n,3))
    sample = world.start
    ref = np.zeros((n,3))
    rate = ref.copy()
    cmd = np.zeros((n,5))
    score = np.zeros(n)
    weight = np.ones(n)
    bonus = np.ones(n)
    effort = np.zeros(n)
    logs = [] if trace else None
    for t in range(total):
        gap,speed,active = camera.read(t)
        q = np.rint(sample[:,2:5])
        if mode=="no_body":
            q = ref
        if mode=="no_ball":
            gap,speed = np.full(n,.065),np.zeros(n)
        step = motor.rates(w,ref,rate,q,q-prev_q,gap,speed)
        prev_q = q
        if mode=="stationary":
            step.fill(0.)
        step[~active] = 0.
        effort += .00028*((step-rate)**2).mean(axis=1)+.000065*(step**2).mean(axis=1)
        rate = step
        ref = ref+rate
        cmd[:,1:4] = ref
        samples = world.step(cmd,dense=True)
        if trace:
            logs.append((samples,cmd.copy(),active.copy(),gap.copy(),speed.copy()))
        sample = samples[:,-1]
        camera.record(samples)
        ix,k = np.nonzero(samples[:,:,c.CLOSING]>0)
        if len(ix):
            hit = samples[ix,k]
            # Smooth training surrogate only. Score observed peak separately.
            rise = np.maximum(hit[:,17],0.)**2/(2*9.81)
            height = np.clip(rise/.055,0.,1.35)
            near = np.clip(1.-(hit[:,c.RADIUS]/.076)**2,0.,1.)
            power = np.clip((hit[:,c.LIFT]+.01)/.21,0.,1.)
            credit = np.clip((rise-.030)/.021,0.,1.)*np.clip(hit[:,c.LIFT]/.08,0.,1.)
            value = .38*height+.30*power+.17*near+.55*credit
            first = hit[:,c.NUMBER]==1
            eligible = hit[:,c.NUMBER]<=6
            score[ix] += np.where(first,.15*value,
                                  np.where(eligible,value*weight[ix]+bonus[ix]*credit,0.))
            bonus[ix] *= np.where(first,1.,.1+.9*credit)
            weight[ix] *= np.where(first,1.,.48+.42*credit)
    if not trace:
        return score-effort
    return score-effort,tuple(np.stack(a,axis=1) for a in zip(*logs))


class Population:
    """Full-covariance evolution strategy with rank selection on common drops."""
    def __init__(self,initial,rng,sigma=.95,size=32):
        self.mean = initial.copy()
        self.scale = sigma
        self.n = size
        self.rng = rng
        self.dim = dim = len(initial)
        self.cov = np.eye(dim)
        ranks = np.log((size//2+.5)/np.arange(1,size//2+1))
        self.rank = ranks/ranks.sum()
        mass = 1./(self.rank@self.rank)
        self.mass = mass
        self.cs = (mass+2)/(dim+mass+5)
        self.cc = (4.+mass/dim)/(dim+4.+2.*mass/dim)
        self.c1 = 2./((dim+1.3)**2+mass)
        self.cm = min(1.-self.c1,2.*(mass-2.+1./mass)/((dim+2.)**2+mass))
        self.damp = 1+self.cs+2*max(0.,np.sqrt((mass-1)/(dim+1))-1)
        self.chi = np.sqrt(dim)*(1.-1./(4*dim)+1./(21*dim**2))
        self.path = np.zeros(dim)
        self.motion = np.zeros(dim)

    def proposals(self):
        vals,basis = np.linalg.eigh(self.cov)
        diag = np.sqrt(vals.clip(1.e-8))
        x = self.rng.normal(size=(self.n,self.dim))
        self.noise = x@basis.T
        self.y = (x*diag)@basis.T
        return self.mean+self.scale*self.y

    def update(self,score):
        pick = np.argsort(-score)[:len(self.rank)]
        y = self.y[pick]
        delta = self.rank@y
        self.mean += self.scale*delta
        self.motion *= 1.-self.cs
        self.motion += np.sqrt(self.cs*(2-self.cs)*self.mass)*(self.rank@self.noise[pick])
        self.path *= 1.-self.cc
        self.path += np.sqrt(self.cc*(2-self.cc)*self.mass)*delta
        self.cov *= 1.-self.c1-self.cm
        self.cov += self.c1*np.outer(self.path,self.path)+self.cm*(y.T*self.rank)@y
        self.scale = float(np.clip(self.scale*np.exp(
            self.cs/self.damp*(np.linalg.norm(self.motion)/self.chi-1)),.09,2.5))


def start():
    # Weak damping, initially no push at a stationary center.
    return np.tile([0., 2., -.5, 0., 0., -1.7, 3.4, -.7, -.3, -.7, .5, -.1],3)


def train(seed,group,iters,count=24,steps=32,start_from=None,size=32):
    a0 = process_time()
    rng = np.random.default_rng(seed)
    prior = start() if start_from is None else start_from
    es = Population(prior,rng,sigma=1.2 if start_from is None else .75,size=size)
    history,waves = [], []
    for epoch in range(iters):
        shots = d.draw(rng,count,steps,group).repeat(size+1)
        arms = np.vstack((es.mean,es.proposals()))
        scores = play(shots,np.repeat(arms,count,axis=0)).reshape(-1,count)
        # Penalize high variance weak tails, reward progress throughout the batch.
        quality = .8*scores.mean(axis=1)+.2*np.quantile(scores,.25,axis=1)
        waves.append(es.mean.copy())
        history.append([epoch,quality[0],np.mean(quality[1:]),np.max(quality),es.scale])
        es.update(quality[1:])
        if epoch%10==0 or epoch==iters-1:
            print("%03d mean %.3f population %.3f max %.3f sigma %.2f cpu %.2f" %
                  (*history[-1],process_time()-a0),flush=True)
    return dict(history=np.array(history),weights=es.mean,waves=np.array(waves),cpu=process_time()-a0,
                seed=seed,group=group,count=count,steps=steps,population=size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group")
    parser.add_argument("seed",type=int)
    parser.add_argument("--init",type=Path)
    parser.add_argument("--iters",type=int,default=80)
    parser.add_argument("--n",type=int,default=24)
    parser.add_argument("--steps",type=int,default=32)
    parser.add_argument("--size",type=int,default=32)
    parser.add_argument("--out",type=Path,default=ROOT)
    args = parser.parse_args()
    init = None if args.init is None else np.load(args.init)["weights"]
    path = args.out/f"{args.group}-{args.seed}.npz"
    if path.exists():
        raise FileExistsError(path)
    result = train(args.seed,args.group,args.iters,args.n,args.steps,init,args.size)
    with path.open("xb") as stream:
        np.savez_compressed(stream,**result)


if __name__=="__main__":
    main()
