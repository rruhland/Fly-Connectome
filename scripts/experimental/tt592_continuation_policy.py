"""Maintain distinct enacted post-opening motor fields using one's own public outcomes."""
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt590_continuation_course as T, tt588_earn_once as E
from . import tt576_prospective_effect as optics
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read,_hash

A=T.A;S=A.S
ZERO='zero'
OPTICS=optics.ROOT/'held-camera.json'
ROOT=Path('artifacts/tt592_live_continuation')
SEED=5924201
NLAW=6


def context(x,q,ref,prev,blade):
    z=T.J.public(x,q,ref,prev,blade)
    if z is None:return None
    # Body-relative geometry and measured motion at the operational decision,
    # not launch ID, actual/reply seed, release number, or assigned width.
    _,f=z
    return np.asarray(f)[[1,2,3,4,5,6,7,10]]


def key(a):return digest_json(np.round(np.asarray(a),9).tolist())


def utility(legal,next_pay,tail,effect=None):
    # Official earned landing is primary. Missing optics and unavailable replies
    # do not become negative labels. Motion quality may break comparably paid ties.
    v=float(legal)+.27*(next_pay is True)+.17*min(4,max(0,tail))
    if legal and effect is not None:v+=.08*effect
    return v


def prep():
    rows=[];ratings={};laws={};paths=[]
    p=T.check();report=_read(T.RESULT)
    if report['independent']is not None:raise ValueError('Source bank was expected to precede all new TT592 assignments')
    blade=T.J.M.body.Blade()
    for c in p['train']:
        prior=c['leg']+_read(Path(c['origin']))['points'][c['point']]['opening_count']
        val={}
        for k in ('zero','plus','minus'):
            f=T.ROOT/f'pass1-{c["slot"]:02d}-{k}.json.gz'
            if not f.exists():continue
            z=_read(f);paths.append(f)
            if not z['target']:continue
            f=z['cut'];x=context(f['x'],np.asarray(f['q']),np.asarray(f['ref']),np.asarray(f['prev']),blade)
            if x is None:continue
            u=utility(z['target']['legal'],z['target']['next_legal'],z['total']-prior-int(z['target']['legal']))
            mat=sum(int(max(abs(np.asarray(row['delta'])))>=.025)for row in z['physical_delta'])
            law=ZERO
            if k!=ZERO:
                signed=np.asarray(z['probe_plus'])*(1. if k=='plus'else -1.)
                law=key(signed);laws[law]=signed.tolist()
            val[k]=dict(arm=law,public=x.tolist(),u=u,legal=z['target']['legal'],material=mat,
                        total=z['total'],parent=c['parent'],source=c['id'])
        if set(val)!=set(('zero','plus','minus')):continue
        for k,obs in val.items():
            obs['contrast']=obs['u']-val['zero']['u'];rows.append(obs)
            if obs['arm']!=ZERO and obs['legal']and obs['material']>=4 and obs['contrast']>.08:
                ratings.setdefault(obs['arm'],[]).append((obs['contrast'],obs['source']))
    usable=sorted(ratings,key=lambda a:(-len(ratings[a]),-sum(v[0]for v in ratings[a]),a))[:NLAW]
    if len(usable)<4:raise ValueError('Need distinct successful enacted continuous motor fields')
    alias={k:str(i+1)for i,k in enumerate(usable)}
    archive=[dict(r,arm=alias.get(r['arm'],ZERO))for r in rows if r['arm']==ZERO or r['arm']in alias]
    choices={alias[k]:dict(law=laws[k],attained_source=[a[1]for a in ratings[k]])for k in usable}
    return dict(choices=choices,prior=archive,law_sources=[str(f)for f in sorted(set(paths))])


def nbh(x,rows,bw=.51):
    if not rows:return np.array([])
    y=np.asarray([r['public']for r in rows])
    d=np.mean(np.square((y-np.asarray(x))/np.array([1.,1.,1.,.85,1.,.9,.68,.63])),axis=1)
    return np.exp(-.5*d/bw**2)*(d<1.30)


class Memory:
    def __init__(self,bank,current=None,blind=False):
        self.arch=bank['prior'];self.choices=bank['choices']
        self.live=list(current or [])
        self.blind=blind
        self.clean=bank['effect_reference']
        self.model={k:np.asarray(v['law'])for k,v in self.choices.items()}

    def value(self,x,live=True):
        q=nbh(x,self.arch)*.65
        z=nbh(x,self.live)*1.75 if live else np.zeros(len(self.live))
        base=.64
        support={};estimated={};rehearsal={}
        for k in (ZERO,*self.choices):
            a=np.array([r['arm']==k for r in self.arch],bool)
            b=np.array([r['arm']==k for r in self.live],bool)
            w=q[a];v=z[b]
            est=float((.65*base+sum(i*c['u']for i,c in zip(w,(r for r in self.arch if r['arm']==k),strict=True))
                    +sum(i*c['u']for i,c in zip(v,(r for r in self.live if r['arm']==k),strict=True)))/(.65+w.sum()+v.sum()))
            diffs=[r for r in self.arch if r['arm']==k]
            pos=sum(i*(r['contrast']>.08 and r['legal'])for i,r in zip(w,diffs,strict=True))
            # Past matched actual direction deltas enter as an advantage, not
            # as an unconditioned prediction of ordinary fault propensity.
            a0=float(sum(i*r['contrast']for i,r in zip(w,diffs,strict=True))/(1.+w.sum()))
            rehearsal[k]=pos
            support[k]=float(w.sum()+v.sum());estimated[k]=est+.30*a0
        return estimated,support,rehearsal

    def choose(self,x,explore,keyvalue):
        v,s,r=self.value(x)
        order=sorted(self.choices,key=lambda k:(-v[k],k))
        winner=order[0]
        if s[winner]<.6 or (r[winner]<.23 and s[winner]<1.45) or v[winner]<v[ZERO]+.075:
            winner=ZERO
        exploit=winner
        if self.blind:
            winner=ZERO;explore=False
        if explore:
            a,_,_=self.value(x,live=False)
            nearest=sorted(self.choices,key=lambda k:(-a[k],k))[:3]
            choices=(ZERO,*nearest)
            winner=choices[min(len(choices)-1,int(keyvalue*len(choices)))]
        return winner,dict(explore=bool(explore),exploit=exploit,score=v,support=s,
                           past_counts={k:sum(q['arm']==k for q in self.live)for k in (ZERO,*self.choices)})


class Actor:
    def __init__(self,memory,tickets,point,n,prior_visits):
        self.fixed=T.J.M.C.A.skill.P.Player('learned')
        self.clock=A.phase_player()
        self.blade=T.J.M.body.Blade()
        self.mem=memory;self.tickets=tickets;self.point=point;self.opening=n
        self.prize=E.PublicAward(n);self.waiting=False;self.t=0;self.last=None;self.public_count=n
        self.started=None;self.released=False;self.sample=None;self.credit_offer=False
        self.changed=0;self.peak=0.;self.energy=0.;self.eligible=0;self.compute=0.
        self.step_thr=.025;self.windows=[];self.ix=prior_visits

    @property
    def onsets(self):return self.fixed.onsets
    @property
    def fallback(self):return self.fixed.fallback
    @property
    def cpu(self):return self.fixed.cpu+self.compute

    def command(self,x,q,ref,stride,lo,hi):
        mark=process_time()
        u=self.fixed.command(x,q,ref,stride,lo,hi)
        self.clock.command(x,q,ref,stride,lo,hi)
        f=context(x,q,ref,self.last,self.blade)if self.prize.released else None
        if self.started is None and self.prize.released and f is not None and self.last is not None and (
                x[4]<-.85 and self.clock.prior.age==0):
            q0,q1=self.tickets[min(self.ix,len(self.tickets)-1)]
            who, meta=self.mem.choose(f,bool(q0),q1)
            self.started=self.t
            self.credit_offer=self.waiting
            self.sample=dict(t=self.t,arm=who,public=f.tolist(),seen_delivery=self.waiting,legal=None,before_count=self.public_count,
                             next_offered=False,next_legal=None,observed=[],choice=meta,point=self.point)
        if self.started is not None and self.sample['legal']is None and x is not None and x[4]>.85:
            self.released=True
            if -1.72<x[1]<-.59 and len(self.sample['observed'])<3:
                self.sample['observed'].append(np.asarray(x)[3:6].tolist())
        if self.started is not None and not self.released and self.sample['arm']!=ZERO and f is not None:
            shape=self.mem.model[self.sample['arm']]
            mix=np.clip((-x[1]-.60)/.90,0.,1.)
            h=T.J.M.envelope(x)
            delta=h*((1.-mix)*shape[0]+mix*shape[1])
            z=u.copy();z[:5]=A.receipts.rails.limit_signed(u[:5]+delta,ref[:5],stride[:5],lo[:5],hi[:5])
            d=z[:5]-u[:5]
            self.energy+=float(d@d);self.eligible+=1;self.peak=max(self.peak,float(max(abs(d))))
            self.changed+=int(max(abs(d))>=self.step_thr)
            u=z
        self.t+=1;self.last=q.copy();self.compute+=process_time()-mark
        return u

    def hear(self,sides):
        # The observer receives only new public official award sides. It never
        # reads contact, bounce, planes or a simulator timing signal.
        self.prize.hear(sides,self.t-1)
        for k in sides:
            if k==-1:
                self.waiting=True
                if self.sample is not None:
                    if self.sample['legal']is True:
                        self.sample['next_offered']=True
                    elif self.sample['legal']is None:
                        self.credit_offer=True;self.sample['seen_delivery']=True
            elif k==1 and self.waiting:
                self.waiting=False
                self.public_count+=1
                if self.sample is None:continue
                if self.sample['legal']is None and self.credit_offer:
                    self.sample['legal']=True;self.sample['award_clock']=self.t-1
                    self.released=True
                elif self.sample['legal']is True and self.sample['next_offered'] and self.sample['next_legal']is None:
                    self.sample['next_legal']=True

    def settled(self,reason,closing,start):
        a=self.sample
        if a is None or not a['seen_delivery']or reason=='timeout':return None
        if a['legal']is None:
            if reason!='arm_fault':return None
            a['legal']=False
        if a['next_offered'] and a['next_legal']is None and reason=='arm_fault':a['next_legal']=False
        # Score chronology not native contact times estimates remaining actual
        # earned returns. There are no other actions after this visit.
        difference=max(0,int(closing)-int(a['before_count'])-int(a['legal']))
        v=np.asarray(a['observed'])
        fit=self.mem.clean
        if len(v)>=2:
            r=np.median(v,axis=0)-fit['center']
            fit=np.asarray(fit['precision'])
            curve=1./(1.+np.sqrt(max(0.,float(r@fit@r))))
        else:curve=None
        a.update(u=utility(a['legal'],a['next_legal'],difference,curve),
                 optical_quality=curve,earned_after=difference,material=self.changed,
                 physical_rms=float(np.sqrt(self.energy/max(1,5*self.eligible))))
        return a


def point(card,shot,n,count,memory,tickets,prior_visits,current_count_before_point=None):
    arena=A.roster.H.live.S.M.WORLD[0][0];exchange=arena.exchange
    actor=Actor(memory,tickets,n,count,prior_visits)
    def relay(*args,**kw):
        r=exchange(*args,**kw)
        actor.hear([int(e['side'])for e in r[-1]['events']if e['kind']=='legal_return'])
        return r
    with patch.object(arena,'exchange',relay):
        q=E.C.episode(card,shot,n,count,actor)
    q['visit']=actor.sample
    q['settled']=actor.settled(q['reason'],q['closing_count'],q['opening_count'])
    q['motor']=dict(material=actor.changed,eligible=actor.eligible,energy=actor.energy,peak=actor.peak,first=actor.started,
                   continuous=actor.t==actor.fixed.t)
    return q
