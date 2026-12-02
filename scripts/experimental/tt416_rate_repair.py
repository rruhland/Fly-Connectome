"""Preserve exact sensory-actuation correspondences while diagnosing outgoing feedback transfer."""
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from . import tt416_intent_policy as old, tt416_intent_practice as t
from .tt4_transfer_trial import _hash,_read,_write

MODEL=t.ROOT/'state-rate-interpolant.npz'
FIT=t.ROOT/'state-rate-fit.json'
DIMS=27+len(old.GOAL_SCALE)+1+1+5


class Sense:
    """Strictly causal state including lost-image duration and last actual signed command."""
    def __init__(self,home):self.home=home;self.begin()
    def begin(self):self.q1=self.last=self.last_inform=None;self.age=0;self.u1=np.zeros(5)
    def key(self,x,q,ref,g):
        if x is not None:
            v=np.asarray(x);self.age=0
        else:
            self.age+=1;v=np.zeros(6) if self.last_inform is None else self.last_inform
        q1=q if self.q1 is None else self.q1;x1=v if self.last is None else self.last
        raw=old.primitive(v,q,ref,q1,x1,self.home)
        key=np.r_[raw,g,float(x is None),min(self.age,5)*.40,self.u1/.48]
        self.q1=q.copy();self.last=v.copy()
        if x is not None:self.last_inform=v.copy()
        return key


def build_interp(archives):
    names=(t.ROOT/'acquisition-0.json.gz',t.ROOT/'acquisition-1.json.gz')
    if MODEL.exists():
        f=_read(FIT)
        if _hash(MODEL)!=f['model_sha256'] or any(_hash(t.ROOT/p)!=v for p,v in f['acquisition'].items()):
            raise ValueError('Altered instructor history')
        with np.load(MODEL) as z:return dict(z)
    home=np.asarray(archives[0]['ready']);items=[];n=Counter()
    for path in names:
        for r in _read(path)['batches']:
            for s in r['cases']:
                for lesson in s['branches']:
                    outcome=lesson['achieved_optical_departure'];g=old.descriptor(outcome)
                    if not (lesson['actual_powered_reply'] and g is not None and lesson['same_ball_with_tolerance']):continue
                    g=g/old.GOAL_SCALE;field=Sense(home); stop=outcome['clock']+2
                    for tick,x,q,ref,u in lesson['commands']:
                        if tick>stop:break
                        k=field.key(x,np.array(q),np.array(ref),g);u=np.asarray(u)
                        items.append((k,u,r['id']));field.u1=u[:5].copy()
                        n['frames']+=1;n['blind']+=x is None;n['not_inward']+=x is not None and x[4]>=-.9
                    n['branches']+=1
    x,y,r=map(np.asarray,zip(*items,strict=True))
    if x.shape[1]!=DIMS or not np.isfinite(x).all():raise ValueError('Bad actual feature labels')
    stable={}
    for j,k in enumerate(x):
        key=k.tobytes()
        if key in stable and not np.allclose(y[j],stable[key],rtol=0.,atol=1e-12):n['training_key_actuator_alias']+=1
        stable[key]=y[j]
    np.savez_compressed(MODEL,keys=x,actions=y,releases=r,home=home)
    _write(FIT,dict(model_sha256=_hash(MODEL),counts=dict(n),acquisition={p.name:_hash(p) for p in names},
                    scope='Causal action regression only. Exact on-source diagnostic, no held tuning or new assessment. '
                          'Retain short observed/missing state, last actually issued command and motion direction. '
                          'Remove broad joint-reference averages precisely at matched state and goal.'))
    with np.load(MODEL) as z:return dict(z)


def rate_at(tree,model,key):
    d,j=tree.query(key,k=16)
    if d[0]<1e-10:
        return model['actions'][j[0]].copy(),float(d[0])
    if d[0]>1.85:
        return None,float(d[0])
    # Interpolate on the measured motor manifold (no nearest action tape).
    # Concentrate near the current public feedback including actual signed history.
    w=(d*d+1e-6)**-1.50;w*=np.exp(-.5*(d/max(.22,d[4]))**2);w/=w.sum()
    return w@model['actions'][j],float(d[0])


class Repaired:
    def __init__(self,model):
        self.model=model;self.tree=cKDTree(model['keys']);self.sense=Sense(model['home'])
        self.base=t.direct_center.Carried(t.ORIGIN);self.calls=Counter();self.dist=[];self.policy_hash=_hash(MODEL)
        self.begin()
    def begin(self):
        self.base.begin();self.sense.begin();self.calls.clear();self.dist.clear()
        self.receiving=False;self.selected=None;self.outward=0;self.chosen=[]
    def command(self,x,q,ref,stride,lo,hi):
        u,key,sign=self.base.command(x,q,ref,stride,lo,hi)
        if self.selected is not None:
            k=self.sense.key(x,q,ref,self.selected);v,d=rate_at(self.tree,self.model,k)
            self.dist.append(d)
            if v is not None:
                self.calls['exact_training_state']+=d<1e-10
                self.calls['interpolated_rate']+=d>=1e-10
                # Exact stored rates are already physically attained under these
                # rails. Only interpolated states need a fresh reference limit.
                if d<1e-10:u=v
                else:
                    level=float(np.clip((1.85-d)/.45,0.,1.));out=(1.-level)*u+level*v
                    u=np.clip((np.clip(ref+stride*out,lo,hi)-ref)/stride,-.8,.8)
            else:self.calls['outside_support']+=1
            self.outward=self.outward+1 if x is not None and x[4]>.9 else 0
            if self.outward>=2 or self.sense.age>=8:self.selected=None;self.receiving=False
        self.sense.u1=u[:5].copy()
        return u,key,sign
