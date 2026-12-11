"""An immediately updated, multi-horizon direct continuation learner."""
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt592_continuation_policy as F, tt592_live_continuation as archive
from . import tt590_continuation_course as T, tt588_earn_once as E
from .tt4_transfer_trial import _read,_hash
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt595_every_receive')
A=F.A;S=F.S
SEED=5958062
CHANNELS=('legal','next','effect')
ZERO='zero'


def prior():
    skeleton=_read(archive.BANK)
    law=skeleton['choices'];ident={F.key(v['law']):k for k,v in law.items()}
    learned=[]
    source=[]
    b=T.check();blade=T.J.M.body.Blade()
    for c in b['train']:
        for k in ('zero','plus','minus'):
            p=T.ROOT/f'pass1-{c["slot"]:02}-{k}.json.gz'
            if not p.exists():continue
            z=_read(p)
            if not z['target']:continue
            arm=ZERO if k==ZERO else ident.get(F.key(np.asarray(z['probe_plus'])*(1. if k=='plus'else -1.)))
            if arm is None:continue
            step=z['cut']
            x=F.context(np.asarray(step['x']),np.asarray(step['q']),np.asarray(step['ref']),np.asarray(step['prev']),blade)
            if x is None:continue
            learned.append(dict(arm=arm,x=x.tolist(),legal=float(z['target']['legal']),
                                next=z['target']['next_legal'],effect=None,w=.65,source=c['parent']))
            source.append(p)
    for i in range(archive.N):
        p=archive.output('live',i,'carry')
        old=_read(p)
        if not old['complete']:raise ValueError('Warm prior requires already completely settled comparable live course')
        for q in old['points']:
            z=q['settled']
            if z is None:continue
            learned.append(dict(arm=z['arm'],x=z['public'],legal=float(z['legal']),
                                next=z['next_legal'],effect=z['optical_quality'],w=.72,
                                source=q['card']['id']))
            source.append(p)
    rows=np.asarray([z['x']for z in learned])
    first=int(np.argmin(np.sum(np.square(rows),axis=1)));seeds=[first]
    sep=np.full(len(rows),np.inf)
    for _ in range(1,14):
        sep=np.minimum(sep,np.mean(np.square(rows-rows[seeds[-1]]),axis=1))
        seeds.append(int(np.argmax(sep)))
    model=dict(arms=law,centers=rows[seeds].tolist(),records=learned,
               public_effect_reference=skeleton['effect_reference'],source=[str(p)for p in sorted(set(source))])
    return model


class Readout:
    """Independent regularized recursive outcome fits for each unchanged motor action."""
    def __init__(self,p,updates=True):
        self.centers=np.asarray(p['centers'])
        self.ident=[ZERO,*p['arms']]
        self.which={k:i for i,k in enumerate(self.ident)}
        self.shape={k:np.asarray(v['law'])for k,v in p['arms'].items()}
        self.d=1+1+8+len(self.centers)
        self.P=np.tile(np.diag(np.r_[.45,1.,np.full(8,.68),np.full(len(self.centers),1.2)]),
                       (len(self.ident),3,1,1))
        self.theta=np.zeros((len(self.ident),3,self.d))
        self.theta[:,:,0]=[.69,.65,.51]
        self.n=np.zeros((len(self.ident),3),int)
        self.effect=p['public_effect_reference']
        self.updates=True
        self.history=[]
        for z in p['records']:
            for c in CHANNELS:
                if z[c]is not None:self.ingest(dict(arm=z['arm'],x=z['x'],channel=c,value=float(z[c])),weight=z['w'],save=False)
        self.updates=updates
        self.n[:]=0

    def clone(self,updates=True):
        o=Readout.__new__(Readout)
        o.__dict__.update(self.__dict__)
        o.P=self.P.copy();o.theta=self.theta.copy();o.n=self.n.copy();o.history=[]
        o.updates=updates
        return o

    def vector(self,x):
        if x is None:return np.r_[1.,1.,np.zeros(self.d-2)]
        t=np.asarray(x)
        h=np.exp(-np.mean(np.square(self.centers-t),axis=1)/.43)
        return np.r_[1.,0.,.60*t,.40*h]

    def ingest(self,z,weight=1.,save=True):
        if not self.updates:return
        k=self.which[z['arm']];j=CHANNELS.index(z['channel']);f=self.vector(z['x'])
        p=self.P[k,j];w=self.theta[k,j];a=p@f;c=weight/(1.+weight*float(f@a))
        self.theta[k,j]=w+c*a*(z['value']-float(f@w))
        self.P[k,j]=p-c*np.outer(a,a)
        if save:self.n[k,j]+=1;self.history.append(z)

    def estimate(self,x):
        f=self.vector(x)
        raw=np.clip(self.theta@f,.015,.985)
        variance=np.sqrt(np.maximum(0,np.einsum('d,abde,e->ab',f,self.P,f)))
        legal,nxt,ef=raw.T
        u=legal*(1.+.49*nxt+.04*ef)
        # Conservative update within the same physically attainable alternatives.
        # Effects reshape a small tie break; absent optical evidence is not a fault.
        shy=.051*variance[:,0]+.022*variance[:,1]
        return u-shy,raw,variance

    def decision(self,x,e,r):
        v,p,g=self.estimate(x)
        k=int(np.argmax(v))
        if v[k] < v[0]+.045:k=0
        exploit=self.ident[k]
        if e:
            # Preassigned neutral controls and explicitly distributed full-dose
            # actuator alternatives, independent of the evolving outcome estimates.
            k=0 if r<.30 else 1+min(len(self.ident)-2,int((r-.30)/.70*(len(self.ident)-1)))
        return self.ident[k],dict(explore=bool(e),exploit=exploit,used=self.ident[k],
                 value=v.tolist(),predictions=p.tolist(),uncertainty=g.tolist(),own_counts=self.n.tolist())

    def physical_quality(self,values):
        if len(values)<2:return None
        q=np.median(np.asarray(values),axis=0)-self.effect['center']
        i=np.asarray(self.effect['precision'])
        return float(1./(1.+np.sqrt(max(0.,float(q@i@q)))))

    def stamp(self):
        return digest_json(dict(theta=self.theta.tolist(),posterior=self.P.tolist(),n=self.n.tolist()))


class Actor:
    def __init__(self,book,point,carried,ordinal,ticket,blind=False):
        self.fixed=T.J.M.C.A.skill.P.Player('learned')
        self.phase=A.phase_player()
        self.body=T.J.M.body.Blade()
        self.book=book;self.ticket=ticket;self.blind=blind
        self.point=point;self.count=carried;self.ordinal=ordinal
        self.t=0;self.prev=None;self.latest=None
        self.waiting=False;self.active=None;self.awaiting=None;self.next_exists=False
        self.credit=[];self.visits=[];self.windows=[]
        self.changed=0;self.compute=0.;self.energy=0.;self.eligible=0;self.peak=0.
        self.captures=0
        self.live_at_creation=self.book.n.copy()

    @property
    def onsets(self):return self.fixed.onsets
    @property
    def fallback(self):return self.fixed.fallback
    @property
    def cpu(self):return self.fixed.cpu+self.compute

    def select(self,x,force_neutral=False):
        ordinal=self.ordinal
        if ordinal>=len(self.ticket):raise ValueError('Actual physical game exceeds sealed exploration draws')
        e,r=self.ticket[ordinal]
        if x is None or force_neutral or self.blind:k=ZERO;notes=dict(explore=False,exploit=ZERO,used=ZERO)
        else:k,notes=self.book.decision(x,e,r)
        self.active=dict(arm=k,x=x,t=self.t,ordinal=ordinal,offered=False,returned=False,
            before=self.count,choice=notes,no_optics=x is None,forced_neutral=force_neutral,
            observed=[],motion=0,energy=0.,active_clocks=0,point=self.point)

    def log(self,v,channel,label,next_arm=None):
        z=dict(arm=v['arm'],x=v['x'],channel=channel,value=float(label),point=self.point,
               ordinal=v['ordinal'],at=self.t-1,next_arm=next_arm)
        if channel=='next'and next_arm is None:raise ValueError('Actual-next signal must record the intervening action')
        self.credit.append(z);self.book.ingest(z)

    def offer(self):
        self.waiting=True
        if self.awaiting is not None:self.next_exists=True
        if self.count==0:return
        if self.active is None:self.select(self.latest,force_neutral=self.latest is None)
        if self.active['offered']:raise ValueError('Duplicate actual opponent receipt')
        self.active['offered']=True
        self.ordinal+=1

    def confirm(self,paid):
        visit=self.active
        if self.awaiting is not None and self.next_exists:
            self.log(self.awaiting,'next',float(paid),visit['arm']if visit else ZERO)
            self.awaiting['actual_next']=bool(paid)
            self.awaiting['next_arm']=visit['arm']if visit else ZERO
        self.awaiting=None;self.next_exists=False
        if visit is not None and visit['offered']:
            visit['legal']=bool(paid);visit['settled_at']=self.t-1
            optical=self.book.physical_quality(visit['observed'])
            self.log(visit,'legal',float(paid))
            if optical is not None:
                # A visible departure may rank similarly useful paid motions.
                # Measured failed departures remain diagnostic, not fictive pay.
                visit['observed_quality']=optical
                if paid:self.log(visit,'effect',optical)
            self.visits.append(visit)
            if paid:self.awaiting=visit
        self.active=None

    def hear(self,sides):
        for k in sides:
            if k==-1:self.offer()
            elif k==1 and self.waiting:
                self.confirm(True)
                self.waiting=False;self.count+=1

    def command(self,x,q,ref,stride,lo,hi):
        at=process_time();u=self.fixed.command(x,q,ref,stride,lo,hi)
        self.phase.command(x,q,ref,stride,lo,hi)
        z=F.context(x,q,ref,self.prev,self.body)if self.count else None
        self.latest=z.tolist()if z is not None else None
        if z is not None:self.captures+=1
        if self.count and self.active is None and z is not None and self.phase.prior.age==0 and x[4]<-.85:
            self.select(z.tolist())
        v=self.active
        if v is not None and x is not None and x[4]>.85:
            v['returned']=True
            if -1.75<x[1]<-.55 and len(v['observed'])<3:v['observed'].append(np.asarray(x)[3:6].tolist())
        if v is not None and not v['returned'] and z is not None and v['arm']!=ZERO:
            h=T.J.M.envelope(x);drift=np.clip((-x[1]-.60)/.90,0.,1.);w=self.book.shape[v['arm']]
            a=u.copy()
            a[:5]=A.receipts.rails.limit_signed(u[:5]+h*((1.-drift)*w[0]+drift*w[1]),ref[:5],stride[:5],lo[:5],hi[:5])
            df=a[:5]-u[:5];qmax=float(max(abs(df)));changed=int(qmax>=.025)
            v['motion']+=changed;v['energy']+=float(df@df);v['active_clocks']+=1
            self.changed+=changed;self.peak=max(self.peak,qmax);self.energy+=float(df@df);self.eligible+=1
            u=a
        self.prev=q.copy();self.t+=1;self.compute+=process_time()-at
        return u

    def settle(self,reason):
        if reason=='arm_fault'and self.waiting:self.confirm(False)
        pending=None if self.active is None else dict(self.active)
        # If no further genuine opponent delivery, the last paid action does
        # not acquire a negative next label. A subsequent serve starts anew.
        self.awaiting=None
        return pending


def point(card,shot,n,count,book,ordinal,tickets,dry=False):
    arena=A.roster.H.live.S.M.WORLD[0][0];exchange=arena.exchange
    c=Actor(book,n,count,ordinal,tickets,dry)
    def relay(*a,**kw):
        z=exchange(*a,**kw)
        c.hear([int(v['side'])for v in z[-1]['events']if v['kind']=='legal_return'])
        return z
    with patch.object(arena,'exchange',relay):
        x=E.C.episode(card,shot,n,count,c)
    pending=c.settle(x['reason'])
    x.update(feedback=c.credit,visits=c.visits,pending=pending,next_index=c.ordinal,
        motor=dict(material=c.changed,eligible=c.eligible,energy=c.energy,peak=c.peak,first=None,
            same_incumbent=c.t==c.fixed.t,live_initial_counts=c.live_at_creation.tolist(),captures=c.captures))
    if not x['motor']['same_incumbent']or (x['closing_count']is not None and c.count!=x['closing_count']):
        raise ValueError('TT595 public score observer is not equivalent to the referee')
    return x
