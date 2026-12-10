"""Physical central-to-ordinary practice with one genuinely online direct actor."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt537_dense_streaks as S, tt537_streak_report as R
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt551_rally_curriculum')
ORIGINAL=ROOT/'protocol.json';PLAN=ROOT/'protocol-visual-only.json'
HISTORICAL=ROOT/'pre-visual-only/registered-runner.py.txt'
GATE=ROOT/'commission.json';RESULT=ROOT/'results.json'
SEED=5511209
CENTER=np.array([0., -1.2875, 1.0655, 3.585])
EASY=.16
CURVE=(EASY, .55, 1.)
ORD=S.C.plan.DRAW
BASE=S.C.servo.phase.Player
ROLES=('curriculum','ordinary')
PRACTICE=12
HELD=8
LIMIT=.19
NOISE=.115


def law(c,leg,width):
    request=ORD(c,leg)
    return request if width==1. else tuple(CENTER+width*(np.asarray(request)-CENTER))


def seal():
    previous=_read(ORIGINAL)
    archive=previous['pins'].copy()
    expected=archive.pop(str(Path(__file__)))
    if _hash(HISTORICAL)!=expected or any(_hash(Path(k))!=v for k,v in archive.items()):
        raise ValueError('Changed registered original assignment or stock comparator')
    if _read(GATE)['protocol_sha256']!=_hash(ORIGINAL):
        raise ValueError('Need original sealed, stock-only commission')
    paths=[Path(__file__),HISTORICAL,ORIGINAL,GATE]
    p=dict(**{k:v for k,v in previous.items() if k not in ('schema','learner','pins')},
           schema='tt551-strict-optical-body-actuation-revision',
           pins=archive | {str(f):_hash(f) for f in paths},
           learner=previous['learner']+' An actually observed outward packet followed by a fresh inward passage '
             'is the only new-episode trigger. No native referee dispatch, score counters or time of award '
             'enter the learner. At the end of each point attach independent native outcomes to eligible '
             'recorded optical window times. Keep all unresolvable and multiply noticed receives in the ledger '
             'and exclude their ambiguous outcomes from the fit. Re-run all learning roles and use no results '
             'from the old practice wrapper. Keep every original practice and test assignment unchanged.')
    if PLAN.exists():
        if _read(PLAN)!=p:
            raise ValueError('Changed revised registered curriculum')
    else:_write(PLAN,p)
    return p


def cue(x):
    return np.array([1.,np.tanh(x[0]/.30),np.tanh((abs(x[4])-4.)/1.20),np.tanh(x[5]/2.8)])


def feature(phi, z):
    return np.r_[phi,(z[:,None]*phi[None,:]).ravel()/NOISE]


class Readout:
    def __init__(self, data=()):
        self.records=list(data)
        self.params=np.zeros(12)
        if self.records:
            X=np.asarray([feature(np.asarray(r['cue']),np.asarray(r['gain'])) for r in self.records])
            y=np.asarray([r['objective'] for r in self.records])
            self.params=np.linalg.solve(X.T@X+np.diag([2.]*4+[7.]*8),X.T@(y-.75))

    def mean(self,phi):
        return np.clip(.58*(self.params[4:].reshape(2,4)@phi),-.13,.13)


def smooth(z):
    u=min(1.,max(0.,z));return u*u*(3.-2.*u)


class Learner:
    def __init__(self,model,rng,practice):
        self.actor=BASE('phased')
        self.model=model;self.rng=rng;self.practice=practice
        self.tick=0;self.rows=[];self.current=None;self.previous_q=None
        self.saw_outward=False

    def command(self,x,q,ref,stride,lo,hi):
        u=self.actor.command(x,q,ref,stride,lo,hi)
        prev=self.previous_q;self.previous_q=q.copy();t=self.tick;self.tick+=1
        if x is None or x[4]>=-1.10:
            if self.current is not None and x is not None and x[4]>.9:
                self.current['closed']=True
                self.saw_outward=True
            return u
        if self.saw_outward:
            self.current=None;self.saw_outward=False
        if self.current is None and -1.23<x[1]<.15:
            f=cue(x);center=self.model.mean(f)
            noise=self.rng.uniform(-NOISE,NOISE,2) if self.practice else np.zeros(2)
            z=np.clip(center+noise,-LIMIT,LIMIT)
            self.current=dict(t=t,optical_epoch=len(self.rows),cue=f.tolist(),center=center.tolist(),
                              noise=noise.tolist(),gain=z.tolist(),applied=0,material=0,closed=False,
                              packet=x.tolist())
            self.rows.append(self.current)
        a=self.current
        if a is None or prev is None or a['closed']:
            return u
        w=smooth((.15-x[1])/.46)*smooth((x[1]+1.73)/.26)
        if not w or not any(a['gain']):return u
        # Both channels act on the original continuously recalculated command,
        # not a stroke direction inferred from any external pose or ball target.
        tracking=np.clip(u[:5]-(q[:5]-prev[:5])/stride[:5],-.8,.8)
        v=u.copy();d=w*(a['gain'][0]*u[:5]+a['gain'][1]*tracking)
        v[:5]=np.clip(u[:5]+d,np.maximum(-.8,(lo-ref)[:5]/stride[:5]),np.minimum(.8,(hi-ref)[:5]/stride[:5]))
        a['applied']+=int(np.any(v!=u));a['material']+=int(np.max(abs(v-u))>.02)
        return v


def receipt_credit(point,choices):
    P=point['placements']['delivered'];D=rally_outcomes(point['events'])
    A={}
    for r in choices:
        t=r['t']/60.
        r.update(objective=None,legal=None,powered=None,next_legal=None,disposition='no-causal-delivery-match')
        j=next((i for i in range(len(P)-1,-1,-1) if P[i]['far_contact']['time']<=t+1.e-9),None)
        if j is None:continue
        h=P[j]['near_contact']
        if h is not None and h['time']<=t:continue
        if D[j]['reward'] is None:
            r['disposition']='unresolved';continue
        r['credited_receipt']=j
        A.setdefault(j,[]).append(r)
    for i,rs in A.items():
        if len(rs)!=1:
            for r in rs:r['disposition']='multiple-optical-choices-at-one-actual-receipt'
            continue
        r=rs[0];legal,power=D[i]['legal'],D[i]['powered']
        later=bool(power and i+1<len(D) and D[i+1]['legal'])
        r.update(legal=legal,powered=power,next_legal=later,objective=float(legal)+.40*later,disposition='actual')
    return choices


def play(c,stock,spread,model=None,rng=None,practice=False):
    ct=lambda card,leg:law(card,leg,spread)
    if model is None:
        with patch.object(S.C.plan,'DRAW',ct):
            q=S.point('stock',c,stock,0,0)
        return q
    actor=Learner(model,rng,practice)
    with patch.object(S.C.plan,'DRAW',ct), patch.object(S.C.servo.phase,'Player',lambda *args:actor):
        q=S.point('stock',c,stock,0,0)
    q['experiences']=receipt_credit(q,actor.rows);q['frozen_coefficients']=model.params.tolist()
    return q


def file(stage,role,i):
    return ROOT/f'{stage}-{role}-{i:02d}.json.gz'


def summary(T):
    g=[z['point'] for z in T]
    paid=[len(z['counted_times']) for z in g]
    outcomes=[r for z in g for r in rally_outcomes(z['events'])]
    return dict(returns=paid,median=median(paid),legal=sum(paid),total_offers=sum(z['offers'] for z in g),
                capped5=sum(min(5,n) for n in paid),powers=sum(r['powered'] for r in outcomes),
                zeroes=paid.count(0),five=sum(n>=5 for n in paid),ten=sum(n>=10 for n in paid),
                opening_no_feed=sum(not z['offers'] for z in g),best=max(paid),
                endings=dict(Counter(z['reason'] for z in g)),cpu_s=sum(z['point_cpu_s'] for z in g))


def verify(f):
    d=_read(f)
    expected=ORIGINAL if f.name.startswith('commission-') else PLAN
    if d['protocol_sha256']!=_hash(expected):raise ValueError('Different saved chronology')
    return d


def train(p,role,eligible):
    D=[];data=[]
    for j,c in enumerate(p['practice'][:PRACTICE if eligible else 6]):
        spread=CURVE[j//4] if role=='curriculum' else 1.
        model=Readout(data);f=file('practice',role,j)
        if f.exists():
            z=verify(f)
            if model.params.tolist()!=z['point']['frozen_coefficients'] or z['spread']!=spread:
                raise ValueError('Changed chronological online experience')
        else:
            rng=np.random.default_rng([SEED,17,j])
            q=play(c,p['shots'][str(c['id'])],spread,model,rng,True)
            z=dict(protocol_sha256=_hash(PLAN),point=q,spread=spread);_write(f,z)
        D.append(z);data.extend(r for r in z['point']['experiences'] if r['objective'] is not None)
        print('TT551 practice',role,j,c['id'],spread,len(z['point']['counted_times']),len(data),flush=True)
    W=Readout(data)
    _write(ROOT/f'endpoint-{role}.json',dict(protocol_sha256=_hash(PLAN),rows=data,coefficients=W.params.tolist()))
    return W,D


def assess(p,fit):
    H={role:[] for role in fit}
    for j,c in enumerate(p['held']):
        roles=tuple(fit)
        for role in roles[j%len(roles):]+roles[:j%len(roles)]:
            f=file('held',role,j)
            if f.exists():z=verify(f)
            else:
                x=play(c,p['shots'][str(c['id'])],1.,fit[role])
                z=dict(protocol_sha256=_hash(PLAN),point=x);_write(f,z)
            H[role].append(z)
            print('TT551 ordinary held',j,c['id'],role,len(z['point']['counted_times']),flush=True)
    return H


def pair(a,b):
    rows=[];matches=Counter()
    for x,y in zip(a,b,strict=True):
        P,Q=x['point'],y['point']
        first=next((i for i,(u,v) in enumerate(zip(P['actions'],Q['actions'])) if u!=v),None)
        end=float('inf') if first is None else first/60.+1.e-9
        if [r for r in P['events'] if r['time']<=end]!=[r for r in Q['events'] if r['time']<=end]:
            raise ValueError('Physics changed before direct action changed')
        if [r for r in P['even'] if r['t']/60.<=end]!=[r for r in Q['even'] if r['t']/60.<=end]:
            raise ValueError('Optical input differs before direct action changed')
        d=dict(id=P['card']['id'],width=P['card']['exposure'],scores=[len(v['counted_times']) for v in (P,Q)],
               first_different_issued=first,matched=[])
        for i,(u,v) in enumerate(zip(P['placements']['delivered'],Q['placements']['delivered'])):
            if not u['near_bounce'] or not v['near_bounce']:continue
            h=S.V.T.origin.arrival(P['events'],u);g=S.V.T.origin.arrival(Q['events'],v)
            if h!=g or P['actions'][:u['far_contact']['step']]!=Q['actions'][:v['far_contact']['step']]:continue
            z=[u['near_landed'],v['near_landed']]
            matches[(i==0,tuple(z))]+=1
            d['matched'].append(dict(leg=i,legal=z,arrival=h))
        rows.append(d)
    dif=[x['scores'][1]-x['scores'][0] for x in rows]
    return dict(gains=sum(v>0 for v in dif),losses=sum(v<0 for v in dif),ties=dif.count(0),
                common_physical={f'{int(a)}:{int(t[0])}>{int(t[1])}':n for (a,t),n in matches.items()},rows=rows)


def run(stage,core):
    p=seal()
    if stage=='seal':return
    S.C.worker([core])
    e=_read(GATE)
    if e['protocol_sha256']!=_hash(ORIGINAL):raise ValueError('Need original easy commissioning')
    approved=e['advance'];trained={'stock':None};course={}
    for role in ROLES if approved else ['ordinary']:
        learn,B=train(p,role,approved);trained[role]=learn;course[role]=summary(B)
    H=assess(p,trained)
    out=dict(protocol_sha256=_hash(PLAN),narrow_commission=e,course=course,
        held={r:dict(all=summary(v),compact=summary(v[::2]),lateral=summary(v[1::2])) for r,v in H.items()},
        paired={r:pair(H['stock'],v) for r,v in H.items() if r!='stock'})
    if approved:out['direct_equal_budget']=pair(H['ordinary'],H['curriculum'])
    _write(RESULT,out)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','course'))
    p.add_argument('--core',type=int,default=4);a=p.parse_args();run(a.stage,a.core)
