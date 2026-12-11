"""A continuous direct body/flight feedback law for actual paid continuations."""
from time import process_time

import numpy as np

from . import tt588_earn_once as E
from . import tt584_population_motor as M
from .tt4_transfer_trial import _read

A=E.A
N=M.COLS+3
MAX=.27


def public(x,q,ref,last,blade):
    if x is None:return None
    x=np.asarray(x)
    h=M.envelope(x)
    if h==0:return None
    b=blade.center_at(q)
    last_b=None if last is None else blade.center_at(last)
    z=M.fields(x,b,last_b,q,ref)
    depth=np.tanh((x[1]+1.22)/.24)
    pace=np.tanh((x[4]+3.4)/.90)
    angle=np.tanh((q[2]-ref[2]+.35*(q[0]-ref[0]))/.080)
    return h,np.r_[z,depth,pace,angle]


class Motor:
    def __init__(self,w):
        self.w=np.asarray(w).reshape(N,5)
        self.blade=M.body.Blade()
        self.energy=0.
        self.changed=0
        self.peak=0.
        self.eligible=0
        self.probe_rows=[]

    def direct(self,x,q,ref,stride,lo,hi,u,prev,probe=None):
        z=public(x,q,ref,prev,self.blade)
        if z is None:return u
        h,f=z
        limit=lambda v:A.receipts.rails.limit_signed(v,ref[:5],stride[:5],lo[:5],hi[:5])
        raw=MAX*np.tanh((f@self.w)/MAX)
        ordinary=u.copy()
        if np.any(raw):ordinary[:5]=limit(u[:5]+h*raw)
        actual=ordinary
        if probe is not None:
            mix=np.clip((-x[1]-.60)/.90,0.,1.)
            requested=(1.-mix)*probe[0]+mix*probe[1]
            actual=u.copy();actual[:5]=limit(ordinary[:5]+h*requested)
            if h>.20:
                self.probe_rows.append(dict(x=f.tolist(),h=h,delta=(actual[:5]-ordinary[:5]).tolist()))
        d=actual[:5]-u[:5]
        peak=float(max(abs(d)))
        self.eligible+=1;self.energy+=float(d@d);self.changed+=int(peak>=.025)
        self.peak=max(self.peak,peak)
        return actual

    def audit(self):
        return dict(eligible=self.eligible,energy=self.energy,material=self.changed,peak=self.peak,
            first=None,rms=float(np.sqrt(self.energy/max(1,5*self.eligible))))


class Play:
    def __init__(self,w,opener,basis,carried):
        self.first=M.Player(opener,basis)
        self.skill=Motor(w)if np.any(w)else None
        self.public=E.PublicAward(carried)
        self.t=0;self.last_q=None;self.windows=[]
        self.compute=0.

    @property
    def onsets(self):return self.first.onsets
    @property
    def fallback(self):return self.first.fallback
    @property
    def cpu(self):return self.first.cpu+self.compute
    @property
    def changed(self):return self.first.changed+(self.skill.changed if self.skill else 0)

    def command(self,x,q,ref,stride,lo,hi):
        t0=process_time()
        self.t+=1
        if not self.public.released:
            u=self.first.command(x,q,ref,stride,lo,hi)
        else:
            u=self.first.fixed.command(x,q,ref,stride,lo,hi)
            if self.skill:u=self.skill.direct(x,q,ref,stride,lo,hi,u,self.last_q)
        self.last_q=q.copy();self.compute+=process_time()-t0
        return u

    def audit(self):
        b=self.skill.audit()if self.skill else MotorBlank()
        return dict(b,postaward_clocks=self.t-(self.public.settle_clock+1)if self.public.settle_clock is not None
            else self.t if self.public.prior else 0,first_opener=self.first.audit(),release=self.public.settle_clock,
            same_incumbent=self.first.fixed.t==self.t)


def MotorBlank():
    return dict(eligible=0,energy=0.,material=0,peak=0.,first=None,rms=0.)


def point(card,shot,n,count,actor):
    arena=A.roster.H.live.S.M.WORLD[0][0];exchange=arena.exchange
    from unittest.mock import patch
    def relay(*args,**kw):
        result=exchange(*args,**kw)
        actor.public.hear([int(e['side'])for e in result[-1]['events']if e['kind']=='legal_return'],actor.t-1)
        return result
    with patch.object(arena,'exchange',relay):
        q=E.C.episode(card,shot,n,count,actor)
    q['motor']=actor.audit()
    if not q['motor']['same_incumbent']or (not count and q['reason']!='timeout' and
                bool(q['counted_times'])!=(q['motor']['release'] is not None)):
        raise ValueError('Public referee paid-state or continuous incumbent did not agree')
    return q
