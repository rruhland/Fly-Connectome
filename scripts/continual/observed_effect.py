"""CL411. Regress the effects of motor variation and the profile of visible wins."""
import numpy as np
from . import random_credit as policy


def features(query):
    k = policy.key(query)
    return np.r_[k[0],k[1:]*.5]


def action(r):
    return np.asarray(r['fraction'])*(.45*np.array(r['before'])+.55*np.array(r['draw']))


class Linear:
    def __init__(self,n):
        self.a = np.eye(n)
        self.a[0,0] = .01
        self.a[8:,8:] *= 20.
        self.b = np.zeros((n,3))

    def predict(self,v):
        return np.linalg.solve(self.a,v)@self.b

    def update(self,v,y):
        self.a += np.outer(v,v)
        self.b += np.outer(v,y)


class Readout:
    def __init__(self):
        self.context = Linear(8)
        self.real = Linear(18)
        self.broken = Linear(18)
        self.wins = Linear(8)

    def observe(self,q,variation,wrong,y,win):
        x = features(q)
        rows = ((self.context,x),(self.real,np.r_[x,variation]),(self.broken,np.r_[x,wrong]))
        estimates = np.stack([m.predict(z) for m,z in rows])
        for m,z in rows:
            m.update(z,y)
        if win:
            self.wins.update(x,y)
        return estimates

    def compile(self,broken=False):
        source = self.broken if broken else self.real
        w = np.linalg.solve(source.a,source.b)
        fit = np.linalg.solve(self.wins.a,self.wins.b)
        # Compile a fixed linear correction for test inputs.
        h = w[8:]
        return (fit-w[:8])@np.linalg.solve(h.T@h+.02*np.eye(3),h.T)


def learn(records):
    rng = np.random.default_rng(411)
    model = Readout()
    predictions = []
    for r,y in records:
        wrong = np.asarray(r['fraction'])*(.45*np.array(r['before'])+.55*policy.draw(rng))
        if y is None:
            continue
        v = model.observe(r['query'],action(r),wrong,y,r['legal'])
        predictions.append(dict(i=r['i'],leg=r['leg'],id=r['id'],y=y,pred=v.tolist()))
    return model,predictions


def score(rows):
    errors = np.array([np.subtract(r['pred'],r['y']) for r in rows])
    return dict(n=len(rows),mse=(errors**2).sum(axis=2).mean(axis=0).tolist())
