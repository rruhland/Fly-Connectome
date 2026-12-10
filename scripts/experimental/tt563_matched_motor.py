"""Instantaneous signed joint readout learned from attained public-view lessons."""
from pathlib import Path
from time import process_time
from functools import lru_cache
import numpy as np

from . import tt553_preference_fit as F
from .tt4_transfer_trial import _read

WIDTH=128
RIDGE=.035
SEED=563149
DIM=33


@lru_cache(maxsize=1)
def basis():
    rng=np.random.default_rng(SEED)
    return rng.normal(size=(DIM,WIDTH))/(np.sqrt(DIM)*.61),rng.uniform(0,2*np.pi,WIDTH)


def design(x):
    x=np.atleast_2d(x);omega,bias=basis()
    return np.c_[np.ones(len(x)),x/np.sqrt(DIM),np.sqrt(2/WIDTH)*np.cos(x@omega+bias)]


def feature(x,q,ref,u,previous,phase,sample_age):
    one=np.zeros(6);one[0 if phase<0 else phase+1]=1.
    age=3. if sample_age is None else np.clip(sample_age/(1./30),0.,3.)
    return np.r_[F.R.features(x,q,ref,u,previous),one,age]


class Player:
    """All action inputs are current public optics/body/ref and causal history."""
    def __init__(self,role='base',package=None):
        self.base=F.Player('learned');self.role=role;self.previous=None;self.entered=False
        self.package=package;self.key=None;self.nominal=None;self.delta=np.zeros(5)
        self.phase=-1;self.calls=0;self.cpu=0.

    def command(self,x,q,ref,stride,lo,hi,sample_age=None):
        start=process_time();u=self.base.command(x,q,ref,stride,lo,hi);self.nominal=u.copy()
        self.phase=self.base.prior.age;self.key=None;self.delta=np.zeros(5)
        if x is not None and x[4]>.88:self.entered=False
        if x is not None and self.phase==0:self.entered=True
        if self.entered and x is not None and x[4]<-.70:
            self.key=feature(x,q,ref,u,q if self.previous is None else self.previous,self.phase,sample_age)
            if self.package is not None:
                self.delta=np.clip((design(self.key)@self.package[self.role])[0],
                    -self.package['cap'],self.package['cap'])
                if np.any(self.delta):
                    u=u.copy();u[:5]=F.R.rails.limit_signed(u[:5]+self.delta,ref[:5],stride[:5],lo[:5],hi[:5])
        self.previous=q.copy();self.calls+=1;self.cpu+=process_time()-start
        return u


def fit(paths):
    features={k:[] for k in ('old','dual')};labels={k:[] for k in features};weights={k:[] for k in features}
    cap=np.zeros(5);counts=[]
    for path in paths:
        row=_read(Path(path));eligible=[z for z in row['public'] if z['label_window']]
        byview={view:[z for z in eligible if z[f'key_{view}'] is not None] for view in ('30','60')}
        counts.append(dict(id=row['id'],old=len(byview['30']),dense=len(byview['60']),positive=row['positive']))
        for view in ('30','60'):
            z=byview[view]
            if not z:raise ValueError('No actual owned motor lessons in a view')
            x=np.asarray([v[f'key_{view}'] for v in z]);y=np.asarray([np.asarray(v['u'])[:5]-np.asarray(v[f'base_{view}'])[:5] for v in z])
            cap=np.maximum(cap,np.max(abs(y),axis=0))
            features['dual'].extend(x);labels['dual'].extend(y);weights['dual'].extend([.5/len(z)]*len(z))
            if view=='30':
                features['old'].extend(x);labels['old'].extend(y);weights['old'].extend([1./len(z)]*len(z))
    package=dict(cap=cap);audit={}
    for role in ('old','dual'):
        x=np.asarray(features[role]);y=np.asarray(labels[role]);w=np.asarray(weights[role]);a=design(x)
        gram=a.T@(w[:,None]*a);gram.flat[::len(gram)+1]+=RIDGE
        coef=np.linalg.solve(gram,a.T@(w[:,None]*y));package[role]=coef
        audit[role]=dict(clocks=len(x),effective_weight=float(w.sum()),
            weighted_train_rmse=float(np.sqrt(np.sum(w[:,None]*(a@coef-y)**2)/(5*w.sum()))))
    if not np.isclose(sum(weights['old']),sum(weights['dual'])):raise ValueError('Unequal physical lesson weight')
    return package,dict(counts=counts,fit=audit,cap=cap.tolist(),feature_dimension=DIM,basis_width=WIDTH,ridge=RIDGE,
        note='Matched physical command labels, differing sensor training views. Training RMSE is not a native payoff.')
