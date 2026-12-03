"""Learn achieved-departure-conditioned corrections to live recurrent joint feedback."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import (tt416_optical_departure as optics, tt423_state_history as history,
               tt399_central_report as grade)
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt426_achieved_history')
PLAN=ROOT/'protocol.json'
MODEL=ROOT/'readout.npz'
FIT=ROOT/'fit.json'
TRAIN=ROOT/'observed-departures.json.gz'
A=history.assay
C,G,MP,D,L=A.center,A.G,A.MP,A.center.direct,A.center.mixed
SEED=4261203
N=16
DT=history.DT
GOAL_COUNT=8
AUTHORITY=.68
CLIP=.32
PROJ_IDX=np.r_[np.arange(23),np.arange(25,23+history.WIDTH,6)]
CUE_SCALE=np.r_[.23,.28,.16,1.45,1.9,1.9, np.full(5,.60),np.full(5,.20),np.full(5,.12)]
ADDITIONAL=tuple(Path('artifacts')/s for s in ('tt411_central_course/held-final.json.gz',
    'tt412_combined_course/stock/held-trained.json.gz','tt423_state_history/fresh/assessment-history.json.gz',
    'tt423_state_history/mixed/history.json.gz','tt418_wider_recovery/fresh/held-entry.json.gz',
    'tt419_signed_motor/held-zero.json.gz'))


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Frozen acquisition input or implementation changed')
        return p
    pool=L.h.old.base.low.pool;raw=pool.measured_launches(G.FEEDS)
    _,_,seen,deny,bounds,_=pool.reference.candidate_pool()
    sources=tuple(history.sources())+ADDITIONAL
    for p in G.manifests(before=426):
        for q in G.fresh.records(_read(p)):
            i=q.get('id',q.get('release'))
            if isinstance(i,int):deny.add(i)
            seen.update(q[k] for k in ('seed','reply_seed') if isinstance(q.get(k),int))
    for p in sources:
        text=_read(p)
        for q in text['cards']:
            deny.add(q['id']);seen.update(q[k] for k in ('seed','reply_seed') if isinstance(q.get(k),int))
    fingerprint=lambda i:digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    old={fingerprint(i) for i in deny if i in raw}; allids=[]
    for i in sorted([i for i in pool.eligible(raw,deny,bounds) if i%16==4],key=lambda i:pool.rotate(raw[i])['pos_x']):
        key=fingerprint(i)
        if key not in old:allids.append(i);old.add(key)
    rng=np.random.default_rng(SEED); ids={k:[] for k in ('wider','mixed')}
    for q in np.array_split(allids,4):
        values=list(map(int,rng.choice(q,2*N//4,replace=False)))
        ids['wider'].extend(values[:N//4]);ids['mixed'].extend(values[N//4:])
    def rs():
        while (x:=int(rng.integers(1,2**30))) in seen:continue
        seen.add(x);return x
    ROOT.mkdir(parents=True,exist_ok=True); decks={}
    for law,i in ids.items():
        rng.shuffle(i);cards=[dict(pool.card(j,'full',k,rs()),opening='random',profile='reach',reply_seed=rs()) for k,j in enumerate(i)]
        decks[law]=dict(assessment=cards,shots={str(j):pool.rotate(raw[j]) for j in i},cap=G.CAP)
        _write(ROOT/f'{law}-plan.json',decks[law])
    _write(ROOT/'active-plan.json',decks['mixed'])
    files=(*sources,Path(__file__),Path(optics.__file__),Path(history.__file__),history.MODEL,history.PLAN,A.wider.MODEL,
           G.FEEDS,G.COURSE.OPTIC,A.lesson.SOURCE,G.weights(A.lesson.SOURCE),L.SOURCE,G.weights(L.SOURCE),
           Path(L.__file__),C.core.ATLAS,ROOT/'active-plan.json',*(ROOT/f'{k}-plan.json' for k in ids))
    p=dict(schema='tt426-actual-departure-conditioned-causal-motor-history', pins={str(f):_hash(f) for f in files},
           source=[str(f) for f in sources], decks=decks, seed=SEED, authority=AUTHORITY, max_motor_delta=CLIP,
           method='Compute TT416 two-plane achieved flight descriptors on archived causal stereo positions after actual completed '
           'receipts. Preserve measured incomplete crossings and positive-range masks on short real faults and do not turn '
           'unobserved/missing exits into zero-height labels. Train on actually issued pre-contact signed rates, both on good '
           'and measured short or illegal flights, using TT423 fixed recurrent public memory plus goal cross-terms and '
           'non-backpropagating ridge. Native contact and awards delimit offline labels only.',
           acting='Pick one specific previously paid two-plane goal supported by the current public incoming flight and achieved '
           'body context; use measured faults as counterevidence, and compare the chosen goal to the local measured departure '
           'expectation. Only that goal-conditioned difference adjusts the real TT423 feedback rate. No near action rollouts, '
           'network backpropagation, supplied target, teacher, clock-based stroke, native input, or queue. '
           'Unsupported states and observed departure use unmodified TT423.',
           held='One preassigned new 16-point wider TT256 panel and one independent 16-point full height-mixed TT381 panel, '
           'both paired whole TT423 vs the sole conditioned variant, include no-feeds and faults. No refit after held.')
    _write(PLAN,p);print('TT426 reserved',ids,flush=True)
    return p


def visible_incoming(x,last):
    return (x is not None and last is not None and -1.67<x[1]<-.72 and x[4]<-1.15
            and last[4]<-1.05 and last[1]<-.58 and x[1]<last[1]+.02)


def context(x,q,ref,last,home):
    return np.r_[np.asarray(x)-np.array([0.,-.80,1.,0.,0.,0.]),q[:5]-home[:5],ref[:5]-q[:5],(q-last)[:5]]/CUE_SCALE


def readings(row):
    if 'tt408' in row:
        return [(v['tick'],v['camera'],v['q'],v['ref']) for v in row['tt408']['sensor']]
    return [tuple(v[:4]) for v in row['tt386']['sensor']]


def descriptor(o):
    """Masked near/far crossings and observed travel, not a landing prediction."""
    if o['status']!='observed_outward':return None
    a,b=o['crossings']
    g=np.array([a[1]/.24 if a else 0.,(a[2]-1.18)/.22 if a else 0.,
                b[1]/.24 if b else 0.,(b[2]-1.20)/.23 if b else 0.,
                (b[0]-a[0]-6.)/4. if a and b else 0.,
                (o['observed_forward_m']-.68)/.52,float(a is not None),float(b is not None)])
    return np.clip(g,-3.,3.)


def interact(h,g):
    return np.r_[h,np.outer(h[PROJ_IDX],g).ravel()]


def acquire(plan):
    releases=set(); X=[]; y=[]; weights=[]; contexts=[]; goals=[]; pay=[]; answer=[]; groups=[]; cases=[]; tallies=Counter()
    for f in plan['source']:
        d=_read(Path(f)); home=np.asarray(d['ready']);mem=history.Memory(home)
        for r in d['rows']:
            release=r['shot']['id']
            if release in releases:raise ValueError('Duplicate archived practice release')
            releases.add(release);mem.reset(); seq=readings(r); u=np.asarray(r['actions'])
            if len(seq)!=len(u) or any(v[0]!=i for i,v in enumerate(seq)):raise ValueError('Misaligned recorded public sensors/commands')
            h=[mem.observe(x,np.array(q),np.array(ref)) for _,x,q,ref in seq]
            samples=[(t,None if x is None else x[:3]) for t,x,_,_ in seq]
            offers={o['leg']:o for o in r['placements']['delivered']}
            for leg,o in offers.items():
                paid=bool(o['near_landed']);answered=paid and leg+1 in offers; c=o['near_contact']
                a=int(np.ceil(o['near_bounce']['time']/DT-1e-8)); stop=int(c['time']/DT) if c else min(a+29,len(seq)-1)
                gate=next((j for j in range(max(1,a-2),min(stop+1,len(seq))) if visible_incoming(seq[j][1],seq[j-1][1])),None)
                v=optics.describe(samples[max(0,gate or a):min(len(samples),(gate or a)+66)],gate or a) if gate is not None else None
                g=descriptor(v) if v is not None else None
                observed=bool(c and g is not None and -.010<=v['clock']*DT-c['time']<=.240)
                part=dict(id=release,leg=leg,source=f,paid=paid,answered=answered,touched=bool(c),cue=gate,
                          optical=v,accepted_observed=observed,labels=0)
                cases.append(part)
                typ='paid' if paid else 'unpaid'; tallies[typ]+=1
                if not observed or gate is None:continue
                take=[j for j in range(gate,min(len(seq),stop+1)) if seq[j][1] is not None and seq[j][1][4]<-.8]
                if len(take)<2:continue
                part['labels']=len(take);tallies[typ+'_observed']+=1
                tallies[typ+'_complete_planes']+=bool(g[-2] and g[-1]);tallies[typ+'_partial_planes']+=not(bool(g[-2]) and bool(g[-1]))
                q=np.asarray(seq[gate][2]);ref=np.asarray(seq[gate][3]);last=np.asarray(seq[gate-1][2])
                contexts.append(context(seq[gate][1],q,ref,last,home))
                goals.append(g);groups.append(release);pay.append(paid);answer.append(answered)
                for j in take:
                    X.append(interact(h[j],g));y.append(u[j,:5]);weights.append((1.+.16*answered)/np.sqrt(len(take)/10.))
    exam={c['id'] for d in plan['decks'].values() for c in d['assessment']}
    if releases&exam:raise ValueError('A fresh held release entered the archive learner')
    _write(TRAIN,dict(protocol=_hash(PLAN),accepted_receipts=tallies,old_releases=len(releases),receipts=cases))
    return tuple(map(np.asarray,(X,y,weights,contexts,goals,pay,answer,groups))),tallies


def fit():
    plan=seal()
    if FIT.exists():
        p=_read(FIT)
        if p['model']!=_hash(MODEL) or p['training_ledger']!=_hash(TRAIN):raise ValueError('TT426 fit changed')
        return p
    (x,y,w,k,g,p,a,group),tallies=acquire(plan)
    n=23+history.WIDTH
    reg=np.r_[np.full(n,5.),np.full(len(x[0])-n,14.)]
    coef=np.linalg.solve(x.T@(w[:,None]*x)+np.diag(reg),x.T@(w[:,None]*y))
    goalblock=coef[n:].reshape(len(PROJ_IDX),GOAL_COUNT,5)
    candidates=p & (g[:,-1]>.9) & (g[:,-2]>.9)
    if not np.any(candidates) or not np.any(~p):raise ValueError('No measured paid/failed acquisition contrast')
    # Setting the support radius by cross-release neighborhoods, not near-duplicate ticks.
    minimum=[]
    for v,id_ in zip(k,group,strict=True):
        d=np.linalg.norm(k[candidates & (group!=id_)]-v,axis=1)/np.sqrt(len(CUE_SCALE))
        minimum.append(float(d.min()))
    support=float(np.quantile(minimum,.94)+.16)
    np.savez_compressed(MODEL,motor=goalblock,context=k,goal=g,paid=p,answered=a,groups=group,support=support)
    m=dict(protocol=_hash(PLAN),training_ledger=_hash(TRAIN),model=_hash(MODEL),tallies=dict(tallies),samples=len(x),
           grouped_releases=int(len(set(group))),support=support,weighted_issued_fit_rmse=float(np.sqrt(np.average(np.mean((x@coef-y)**2,axis=1),weights=w))))
    _write(FIT,m);print('TT426 fitted',m,flush=True)
    return m


def select(model,k):
    X,g,p,a=model['context'],model['goal'],model['paid'],model['answered']
    d=np.linalg.norm(X-k,axis=1)/np.sqrt(len(CUE_SCALE));good=np.flatnonzero(p & (g[:,-1]>.9) & (g[:,-2]>.9))
    close=good[np.argsort(d[good],kind='stable')[:16]]
    if not len(close) or d[close[0]]>float(model['support']):return None
    band=float(np.clip(d[close[0]]+.19,.29,.64));w=np.exp(-.5*(d/band)**2)
    # A long point must not swamp independent trajectories in the goal library.
    _,ir=np.unique(model['groups'],return_inverse=True); denom=np.bincount(ir,weights=w)
    w/=np.maximum(1.,denom[ir])
    distance=np.linalg.norm(g[close,None,:]-g[None,:,:],axis=2)
    affinity=np.exp(-.5*(distance/1.28)**2)*w
    pos=affinity@(p*(1.+.20*a));neg=affinity@(~p)
    reliability=pos/(pos+neg+.57); selection=int(close[np.argmax(reliability-.18*d[close])])
    neutral=w@g/max(1e-9,w.sum())
    conf=float(np.clip((float(model['support'])+.02-d[selection])/.26,.32,1.))
    return selection,g[selection].copy(),neutral,conf,float(d[selection])


class Pupil(history.Pupil):
    def __init__(self,mod,receipt):
        super().__init__()
        self.goal_model=mod;self.goal_memory=history.Memory(self.home);self.begin();self.policy_hash=receipt
    def begin(self):
        super().begin()
        if hasattr(self,'goal_memory'):self.goal_memory.reset()
        self.wanted=self.last_x=self.last_q=None;self.calls_goal=Counter();self.selections=[];self.clock=-1
    def command(self,x,q,ref,stride,lo,hi):
        self.clock+=1
        u,z,phase=super().command(x,q,ref,stride,lo,hi)
        h=self.goal_memory.observe(x,q,ref)
        if x is not None and (x[4]>.9 or x[1]>.16 or x[1]<-1.79):
            self.wanted=None
        if self.wanted is None and self.last_q is not None and phase==-1 and visible_incoming(x,self.last_x):
            pick=select(self.goal_model,context(x,q,ref,self.last_q,self.home))
            if pick is None:self.calls_goal['unsupported_clock']+=1
            else:
                i,g0,ref_goal,w,d=pick
                self.wanted=(g0,ref_goal,w)
                self.selections.append(dict(clock=self.clock,id=int(self.goal_model['groups'][i]),goal=g0.tolist(),
                                            model_distance=d,authority=w,paid_only=True))
        self.last_x=x;self.last_q=q.copy()
        if self.wanted is not None and x is not None and phase==-1 and -1.76<x[1]<-.72 and x[4]<-1.:
            desired,neutral,w=self.wanted
            delta=np.einsum('i,j,ijk->k',h[PROJ_IDX],desired-neutral,self.goal_model['motor'])
            gate=float(np.clip((-.72-x[1])/.21,0.,1.))
            u0=u.copy();u0[:5]+=AUTHORITY*w*gate*np.clip(delta,-CLIP,CLIP)
            u0=np.clip((np.clip(ref+np.clip(u0,-.8,.8)*stride,lo,hi)-ref)/stride,-.8,.8)
            self.calls_goal['correction_clock']+=bool(np.max(np.abs(u0-u))>1e-8)
            u=u0
        return u,z,phase


@contextmanager
def assign_mixed(p):
    with (patch.object(L,'seal',lambda:dict(full_active=p['decks']['mixed'])),
          patch.object(L,'ROOT',ROOT),patch.object(L,'N',N)):
        yield


def held(law,role):
    p=seal();m=fit();deck=p['decks'][law];plan=ROOT/f'{law}-plan.json';dest=ROOT/f'{law}-{role}.json.gz'
    if _read(plan)!=deck:raise ValueError('Held physical launch assignment changed')
    if role=='history':r=history.Pupil()
    else:
        with np.load(MODEL) as z:r=Pupil(dict(z),_hash(MODEL))
    if dest.exists():
        d=_read(dest)
        if d['cards']!=deck['assessment'] or any(x['tt386']['policy_sha256']!=r.policy_hash for x in d['rows']):
            raise ValueError('Would resume different motor or physics')
        if len(d['rows'])==N:return L.h.finished(dest,N)
    loop=D.play(r)
    def play(*a,**kw):
        row=loop(*a,**kw)
        row['tt426']=dict(learner=role,goals=getattr(r,'selections',[]),authority=dict(getattr(r,'calls_goal',{})))
        return row
    def records(f):
        if Path(f)!=G.FEEDS:raise ValueError('Changed measured launches')
        return {int(k):v for k,v in deck['shots'].items()}
    with patch.object(MP,'play',play),patch.object(MP,'DeepField',lambda *a,**kw:None):
        if law=='wider':
            judge=C.teacher.game
            args=Namespace(n=N,mode='frozen',deck='assessment',cap=deck['cap'],feeds=G.FEEDS,resume=dest.exists())
            with (C.speed.enabled(),patch.object(C.core,'draw',A.wider.wider.STOCK_DRAW),patch.object(judge,'full',C.core),
                  patch.object(MP,'measured_launches',records)):
                judge.evaluate(args,A.lesson.SOURCE,plan,dest,'full',D.Checkpoint)
        else:
            # The TT381 wrapper expects a local measured sidecar under the established filename.
            with assign_mixed(p),patch.object(G,'ContinuePlayer',D.Checkpoint):
                D.benchmark.play(L.SOURCE,dest,'mixed')
    z=L.h.finished(dest,N)
    print('TT426 physical',law,role,[(x['score']['learner'],x['score']['opponent']) for x in z['rows']],flush=True)
    return z


def report():
    p=seal();q=fit(); outputs={}
    for law,deck in p['decks'].items():
        ledger={};states={}
        for role in ('history','learned'):
            f=ROOT/f'{law}-{role}.json.gz';d=L.h.finished(f,N)
            if d['cards']!=deck['assessment']:raise ValueError('Incomplete assessment')
            rows=d['rows']; totals=Counter();receipts=[];scores=[];acts=Counter();novel=[]
            for i,r in enumerate(rows):
                z=r['tt386']
                if z['candidate_rollouts'] or z['runtime_training_only_observer'] or r['searches'] or r['planner']:
                    raise ValueError('Private near-side policy at deployment')
                scores.append([r['score']['learner'],r['score']['opponent']])
                with patch.object(C,'central_draw',A.wider.wider.STOCK_DRAW):
                    row=grade.tally(r,'wide' if law=='mixed' else 'central')
                receipts.append(row.pop('exact_inputs'));totals.update(row['counts'])
                acts.update(r['tt426']['authority']);novel.append(dict(score=scores[-1],physical=row,choices=r['tt426']))
            own=np.array(scores)[:,0]
            states[role]=dict(tape=_hash(f), scores=scores,tallies=dict(totals),median=float(np.median(own)),longest=int(own.max()),
                              ge5=int((own>=5).sum()),zero=int((own==0).sum()),actuated=dict(acts),points=novel)
            ledger[role]=receipts
        exact=[]
        for c,a,b in zip(deck['assessment'],ledger['history'],ledger['learned'],strict=True):
            for i in sorted(a.keys()&b.keys()):
                x,y=a[i],b[i];exact.append(dict(id=c['id'],leg=i[0],fingerprint=i[1],
                    before=x['grade'],after=y['grade'],powered=[x['powered_answer'],y['powered_answer']]))
        delta=np.array(states['learned']['scores'])[:,0]-np.array(states['history']['scores'])[:,0]
        outputs[law]=dict(roles=states,exact=exact, paired=dict(mean=float(np.mean(delta)),better=int(sum(delta>0.)),
                                                             worse=int(sum(delta<0.)),tie=int(sum(delta==0.))))
        print('TT426',law,{k:(sum(x[0] for x in v['scores']),sum(x[1] for x in v['scores']),v['median'],v['ge5'])
                           for k,v in states.items()},outputs[law]['paired'],flush=True)
    _write(ROOT/'results.json',dict(protocol=_hash(PLAN),fit=q,exam=outputs))
    return outputs


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','fit','wider','mixed','report'))
    a=parser.parse_args()
    if a.stage in ('seal','fit','report'):globals()[a.stage]()
    else:
        for r in ('history','learned'):held(a.stage,r)
