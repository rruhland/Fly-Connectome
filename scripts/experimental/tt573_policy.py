"""Compact outcome-trained public-feedback control; all physical search is offline."""
from functools import lru_cache
from time import process_time

import numpy as np

from . import tt573_motor_practice as T,tt573_effect_choice as F
from .tt4_transfer_trial import _read

A=T.A


class PublicFeatures:
    """Share constant maps and current Jacobian across thirteen legal requests."""
    def __init__(self):
        self.bounds=F.bounds();self.old=_read(A.skill.MODEL)

    def rows(self,cut):
        x,q,ref,u,prev=[np.asarray(cut[k])for k in ('x','q','ref','u','prev')]
        stride,lo,hi=self.bounds
        D=np.column_stack([A.skill.direct(self.old[k],x,q,ref,stride,lo,hi,u,prev)[:5]-u[:5]
                           for k in ('paired','absolute')])
        U,sv,_=np.linalg.svd(D,full_matrices=True);rank=int(sum(sv>1e-5))
        P=np.eye(5)-U[:,:rank]@U[:,:rank].T
        mapper,dyn=T.geometry.body.body();center,n,Jp,Jn=T.geometry.geometry(mapper,q)
        if n@(-x[3:6])<0:n=-n;Jn=-Jn
        up=np.array([0.,0.,1.])-n*n[2];up/=max(.10,np.linalg.norm(up))
        G=np.vstack((Jp[1]/.25,Jp[2]/.25,up@Jn,Jp[0]/.25))@dyn;H=G@P
        gap=float(n@(x[:3]-center))
        strength=float(T.geometry.smooth((.95-gap)/.35)*T.geometry.smooth((gap+.08)/.18))
        ans=[]
        for theta in T.INTENTS:
            d=P@H.T@np.linalg.solve(H@H.T+.12*np.eye(4),theta)
            d*=T.BUDGET/max(1e-8,np.linalg.norm(d))
            issued=A.receipts.rails.limit_signed(u[:5]+d*strength,ref[:5],stride[:5],lo[:5],hi[:5]);actual=issued-u[:5]
            ans.append(np.r_[cut['feature'],theta,np.abs(theta),actual,G@actual])
        return np.asarray(ans)


class Player:
    """One current motor-effect request, continuous true encoder/optical feedback."""
    def __init__(self,model):
        self.model=model;self.base=A.skill.P.Player('learned');self.clock=None if model is None else A.phase_player()
        self.public=None if model is None else PublicFeatures();self.past=None;self.armed=True
        self.motor=None;self.current=0;self.tick=0;self.windows=[];self.changed=0;self.extra_cpu=0.

    @property
    def onsets(self):return self.base.onsets
    @property
    def fallback(self):return self.base.fallback
    @property
    def cpu(self):return self.base.cpu+self.extra_cpu

    def select(self,cut):
        scores=F.predict(self.model['trees'],self.public.rows(cut));scores[0]=0.
        return int(np.argmax(scores)),scores.tolist()

    def command(self,x,q,ref,stride,lo,hi):
        u=self.base.command(x,q,ref,stride,lo,hi)
        if self.model is None:return u
        now=process_time();self.clock.command(x,q,ref,stride,lo,hi)
        if x is not None and x[4]>.85:
            self.armed=True;self.current=0;self.motor=None
        previous=q if self.past is None else self.past
        if self.armed and x is not None and x[4]<-.85 and self.clock.prior.age==0:
            cut=dict(t=self.tick,x=np.asarray(x).tolist(),q=np.asarray(q).tolist(),ref=np.asarray(ref).tolist(),
                u=np.asarray(u).tolist(),prev=np.asarray(previous).tolist(),
                feature=A.public_feature(x,q,ref,u,previous).tolist())
            self.current,scores=self.select(cut);self.armed=False
            self.motor=None if self.current==0 else T.Motor(dict(cut=cut),T.INTENTS[self.current],self.public.old)
            self.windows.append(dict(t=self.tick,mode=str(self.current),intent=T.INTENTS[self.current].tolist(),
                feature=cut['feature'],public_cut=cut,scores=scores,explore=False,departure=[]))
        v=u if self.motor is None else self.motor(None,x,q,ref,stride,lo,hi,u,previous)
        if self.windows and x is not None and x[4]>.65 and -1.65<x[1]<-.70:
            self.windows[-1]['departure'].append(np.asarray(x[3:6]).tolist())
        self.past=np.asarray(q).copy();self.tick+=1;self.changed+=int(max(abs(v-u))>=.025)
        self.extra_cpu+=process_time()-now
        return v
