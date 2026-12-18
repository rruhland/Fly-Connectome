"""CL577. Learn a joint readout directly from inequality margins in practice."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import body_revision as prior, rolling_cuts as cuts
from .body_revision import worker,digest,teacher
from .late_axis import native as engine

ROOT = Path('artifacts/cl577_margin_readout')
ROLES = ('rolling','margin','constant','imitation')


def margins(hits):
    """Approximate outgoing flight only in the teacher. No correction for spin."""
    p = np.array([h['position'] for h in hits],float)
    v = np.array([h['exit'] for h in hits],float)
    edge = .075-np.array([h['radial'] for h in hits])
    net = np.full(len(p),-.5)
    landing = np.full((len(p),2),np.nan)
    h = 1/120.
    for _ in range(180):
        v *= 1-.13*h*np.linalg.norm(v,axis=1,keepdims=True)
        v[:,2] -= 9.81*h
        q = p+h*v
        i = (p[:,1]<0)&(q[:,1]>=0)
        net[i] = p[i,2]-p[i,1]*v[i,2]/v[i,1]-.9325
        i = (p[:,2]>=.78)&(q[:,2]<.78)
        landing[i] = p[i,:2] + (.78-p[i,2,None])*v[i,:2]/v[i,2,None]
        p = q
    x,y = np.nan_to_num(landing,nan=-1.).T
    return np.column_stack((net,.7625-x,.7625+x,y,1.37-y,edge))/[.12,.25,.25,.3,.3,.025]


def examples(warm):
    items = [(a,np.flatnonzero([o['hit'] for o in a['row']['outcomes']])) for a in warm]
    hits = [a['row']['outcomes'][i] for a,index in items for i in index]
    values = margins(hits)
    seen = 0
    rows = []
    for a,index in items:
        y = values[seen:seen+len(index)]
        seen += len(index)
        if len(index)<4 or index[0]!=0:
            continue
        # Estimate how a small change to each available axis affects each margin.
        x = teacher.DESIGN[index]
        jac = np.linalg.solve(x.T@x+.25*np.eye(10),x.T@(y-y[0]))
        baseline = a['row']['outcomes'][0]
        if baseline['side']:
            # When the approximate model disagrees, protect against further loss.
            goal = np.minimum(y[0],np.minimum(.5,.5*y[0]))
        else:
            goal = np.full(6,.5)
        rows.append((a['row']['id'],a['features'][1],jac.T,goal-y[0],bool(baseline['side'])))
    return rows


def hinge(a,b,penalty=2.):
    """Squared positive-part constraints, shrinking toward the acquired policy."""
    w = np.zeros(a.shape[1])
    eye = penalty*np.eye(len(w))
    def loss(x):
        return np.square(np.maximum(b-a@x,0)).sum()+penalty*(x@x)
    for _ in range(16):
        active = b>a@w
        k = a[active]
        solution = np.linalg.solve(k.T@k+eye,k.T@b[active])
        old = loss(w)
        for power in range(12):
            proposal = w+(solution-w)*(.5**power)
            if loss(proposal)<old-1.e-10:
                w = proposal
                break
        else:
            break
    return w


class Readout:
    def __init__(self,rows,omit):
        uid,x,j,b,y = map(np.asarray,zip(*(r for r in rows if r[0]!=omit)))
        assert omit not in uid
        self.center = x.mean(0)
        self.scale = np.maximum(.005,x.std(0))*np.sqrt(x.shape[1])
        features = self.features(x)
        # Give protecting a win twice the total squared weight.
        weight = np.sqrt(1.+y.astype(float))[:,None]
        a = np.einsum('nd,nmj->nmdj',features,j*weight[:,:,None]).reshape(b.size,-1)
        self.matrix = hinge(a,(b*weight).ravel()).reshape(-1,10)
        self.fixed = hinge(a[:,:10],(b*weight).ravel())

    def features(self,x):
        return np.column_stack([np.ones(len(x)),(x-self.center)/self.scale])

    def read(self,x,imitate):
        z = self.features(x[None])[0]@self.matrix
        val = np.stack([z,self.fixed,imitate.read(x)])
        return val/np.maximum(1.,np.linalg.norm(val,axis=1,keepdims=True))


class Bank:
    def __init__(self,files):
        files.update(Path(m.__file__) for m in (sys.modules[__name__],prior,teacher,cuts,cuts.revise,worker))
        self.train = worker.training(files)
        self.warm = prior.prepare(files)
        self.rows = examples(self.warm)
        self.models = {}

    def issue(self,p,t,r,limits):
        uid = p['card']['id']
        if uid not in self.models:
            self.models[uid] = Readout(self.rows,uid),prior.fit(self.warm,uid)[0]
        policy,imitate = self.models[uid]
        u = cuts.command(self.train,p,t,r)
        stop = round(r['clock'])-14
        assert stop>=cuts.revise.K
        x = prior.features(r,u,p['obs'][:t+stop+1],t,limits)[1]
        z = policy.read(x,imitate)
        moves = teacher.movement(u,r['clock'],limits[0,:5],z)
        assert (moves[:,:stop]==u[:stop]).all()
        return moves,z


def run(slot):
    files = {Path(__file__)}
    bank = Bank(files)
    data = iter(cuts.cases(slot,files))
    def requests(*args):
        return next(data)
    def commands(player,h,case):
        _,p,t,_,r,_ = case
        return bank.issue(p,t,r,player.limits)[0]
    def save(path,d):
        assert next(data,None) is None
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        worker._write(path,d)
    with patch.multiple(engine,source=cuts,ROOT=ROOT,requests=requests,commands=commands,_write=save):
        engine.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
