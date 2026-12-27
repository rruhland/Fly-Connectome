"""CL1701. Test measured support of pitch commands and encoder increments."""
from dataclasses import dataclass
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from . import response_shape as shape

LIMITS = (0., 1., 2.)
TOL = 1.e-6
STEP = 360./4096


@dataclass
class Intervals:
    name: str
    command: np.ndarray
    basis: np.ndarray
    measured: np.ndarray

    def __post_init__(self):
        n = len(self.command)
        if (self.command.shape!=(n,3) or self.basis.shape!=(n,27) or self.measured.shape!=(n,3)
                or not np.isfinite(self.matrix()).all()):
            raise ValueError('Invalid pitch intervals')

    def matrix(self):
        return np.hstack((self.command,self.basis,self.measured))

    @classmethod
    def active(cls,name,u,q,read=None,ack=None):
        x = shape.basis(u,read,ack).reshape(len(u),27)
        return cls(name, np.diff(u,axis=0,prepend=np.zeros((1,3)))[:-1],
                   np.diff(x,axis=0), np.diff(q,axis=0))


def periodic(name,u,gains):
    """Evaluate differences through the wrap with at least ten initial writes."""
    n = len(u)
    if n < 6:
        raise ValueError('Too short for this burn-in')
    tiled = np.tile(u,(4,1))
    x = shape.basis(tiled).reshape(len(tiled),27)
    basis = np.diff(x,axis=0)[2*n:3*n]
    du = u-np.roll(u,1,axis=0)
    dq = np.einsum('ijk,jk->ij',basis.reshape(n,3,9),gains)
    # Independent CL1277 convolution. Each read ends after .04 of the new response.
    b = sum(np.roll(du,j,axis=0)*g for j,g in
            enumerate(np.diff(gains,axis=1,prepend=np.zeros((3,1))).T))
    np.testing.assert_allclose(dq,.96*np.roll(b,1,axis=0)+.04*b,rtol=0,atol=1.e-8)
    return Intervals(name,du,basis,dq)


def envelope(u):
    du = np.diff(u,axis=0,prepend=np.zeros((1,3)))
    delta = np.diff(du,axis=0,prepend=np.zeros((1,3)))
    exceeds = (abs(u)>34)|(abs(du)>8)|(abs(delta)>4)
    return dict(n=len(u), maxOffset=float(abs(u).max()), first=float(abs(du[0]).max()),
                maxStep=float(abs(du).max()), maxChange=float(abs(delta).max()),
                compatible=int((~exceeds.any(axis=1)).sum()))


class Hull:
    """L-infinity distance by LP dual. Check the recovered primal combination too."""

    def __init__(self, donors):
        self.data = np.unique(np.asarray(donors,float),axis=0)
        n,d = self.data.shape
        # max v . target - b, b >= v . donor for all donors, ||v||_1 <= 1.
        self.a = np.vstack([np.column_stack((self.data,-self.data,-np.ones(n))),
                           np.r_[np.ones(2*d),0.]])
        self.b = np.r_[np.zeros(n),1.]
        self.bounds = [(0.,None)]*(2*d)+[(None,None)]
        self.memo = {}

    def distance(self, query):
        key = tuple(query)
        if key in self.memo:
            return self.memo[key]
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options.*',category=OptimizeWarning)
            sol = linprog(np.r_[-query,query,1.],A_ub=self.a,b_ub=self.b,bounds=self.bounds,
                          method='highs-ds',options={'threads':1,'presolve':False})
        if not sol.success:
            raise ValueError(sol.message)
        weights = -sol.ineqlin.marginals[:-1]
        distance = max(0.,float(-sol.fun))
        err = np.max(np.abs(weights@self.data-query))
        if min(weights)<-TOL or abs(weights.sum()-1)>TOL or abs(distance-err)>TOL:
            raise ArithmeticError('Primal distance mismatch')
        self.memo[key] = distance
        return distance


class Support:
    """Use a single set of donors, possibly drawn from several histories."""

    def __init__(self,histories):
        x = np.vstack([c.matrix() for c in histories])
        self.groups = dict(step=slice(0,3),history=slice(3,30),joint=slice(3,33))
        self.hulls = {k:Hull(x[:,s]) for k,s in self.groups.items()}
        self.lo,self.hi = x.min(0)[3:30],x.max(0)[3:30]

    def assess(self,case):
        rows = []
        for x in case.matrix():
            record = {k:self.hulls[k].distance(x[s]) for k,s in self.groups.items()}
            record['box'] = max(0.,float(np.max(x[3:30]-self.hi)),float(np.max(self.lo-x[3:30])))
            if not record['joint']+TOL>=record['history']>=record['box']-TOL:
                raise ArithmeticError('Set inclusion failed')
            rows.append(record)
        return dict(id=case.name,rows=rows)


def score(rows):
    if not rows:
        return dict(n=0)
    out = dict(n=len(rows))
    for k in rows[0]:
        z = np.array([r[k] for r in rows])
        out[k] = dict(median=float(np.median(z)), max=float(z.max()),
                      supported=[int(sum(z<=c+TOL)) for c in LIMITS])
    return out


def summarize(records):
    return dict(all=score([s for r in records for s in r['rows']]),
                contact=score([r['rows'][0] for r in records if r['rows']]),
                complete=score([{k:max(t[k] for t in r['rows']) for k in r['rows'][0]}
                                for r in records if r['rows']]))
