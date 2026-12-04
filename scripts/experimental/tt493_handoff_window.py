"""Determine whether a late observed raw stroke can still be corrected physically."""
from argparse import ArgumentParser
from collections import deque
from multiprocessing import get_context
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt490_deep_reward as p, tt490_reward_fit as lesson
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt493_handoff_window');PLAN=ROOT/'protocol.json';BASE=ROOT/'direct-points.json.gz'
W=p.W; SEED=4931204;N={'practice':16,'held':16,'reserve':8};OPTIONS=[[-1.05,0.],[1.05,0.],[0.,-1.05]]
EARLY='early';LATE='observed'


def seal():
    if PLAN.exists():
        q=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in q['pins'].items()):raise ValueError('Different sealed body or source controller')
        return q
    pool,raw=p.match.measured();_,_,seeds,deny,bounds,_=pool.reference.candidate_pool();paths=set(W.G.manifests(before=493))
    for d in ROOT.parent.glob('tt4[3456789][0-9]_*'):
        if d==ROOT:continue
        for k in ('*plan.json','**/protocol.json','native.protocol.json','*starts.json','*allocation.json','**/streak-*.json.gz','**/witness.json.gz'):
            paths.update(d.glob(k))
    paths.add(p.raw.source.MP.BANK.with_suffix('.json'))
    for f in paths:
        for r in W.G.fresh.records(_read(f)):
            i=r.get('id',r.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    def checksum(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    used={checksum(i) for i in deny if i in raw};ids=[]
    for i in sorted(pool.eligible(raw,deny,bounds)):
        if i%16==13 and checksum(i) not in used:ids.append(i);used.add(checksum(i))
    rng=np.random.default_rng(SEED);rng.shuffle(ids)
    def rs():
        while (s:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(s);return s
    D={}
    for stage,n in N.items():
        cards=[]
        for width in ('compact','lateral'):
            q,ids=ids[:n//2],ids[n//2:]
            if len(q)!=n//2:raise ValueError('Not enough independent measured seeds')
            cards.extend(dict(pool.card(i,'full',j,rs()),opening='random',profile='reach',exposure=width,reply_seed=rs()) for j,i in enumerate(q))
        rng.shuffle(cards);C=[dict(q,index=j) for j,q in enumerate(cards)];D[stage]=dict(assessment=C,shots={str(c['id']):pool.rotate(raw[c['id']]) for c in C})
    q=dict(schema='tt493-causal-handoff-of-raw-direct-with-qualified-tt478',rounds=D,options=OPTIONS,seed=SEED,
           baseline='Immutable raw DeepField, not the stronger TT487 trained residual and not the unsuccessful TT490 fitted correction.',
           proposal='Only the TT490 physically tested pose response law and signed early-lateral and sagittal options are reused. '
                    'Never repeat any TT490 release. Preserve exact original commands to each intervention. Learn from whether an '
                    'actual fresh receive still permits the same actuator change after observing at least four natural raw controls.',
           timing='The first cue is measured public inward depth. The observed window is the first subsequent visually stable closing '
                  'state with 6–10 expected actuator clocks from current encoder-derived blade separation and camera velocity. '
                  'This is a causal closure descriptor, not native contact time or a rollout. Starting a prescribed branch happens only at '
                  'its observed condition, and only on that public receive. Identically unchanged later actor continues full physics.',
           physical_stop='Test observed-window branches first. If fewer than two distinct newly paid and powered receipts, '
                         'run only the preassigned short early-authority comparison and no held actor. Never tune stage or directions on observed outcomes.',
           pins={str(f):_hash(f) for f in (Path(__file__),Path(p.__file__),p.PLAN,p.raw.PLAN,p.raw.source.MP.BANK,
                 Path(p.raw.local.partner.__file__),p.qual.ROOT/'qualification-results.json',p.plant.PLANT,p.body.actuator.board.MAP,
                 lesson.stage_name('p1','audit'),lesson.stage_name('p2','audit'))})
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,q);print('TT493 assigned',[(k,[z['id'] for z in d['assessment']]) for k,d in D.items()],flush=True);return q


class Watch:
    """Follow raw motion far enough to see body tracking, with actuator time left."""
    def __init__(self):
        self.cue=p.Cue();self.last=None;self.history=deque(maxlen=5);self.launch=None;self.late=False

    def describe(self,x,q,ref,d,t):
        board,_=p.body.body();
        states=[q]+[a['q'] for a in self.history];maps=board.predict(states);pose=maps[0];g=x[:3]-pose[:3];
        elapsed=min(4,len(self.history)); prev=maps[1] if elapsed else pose;
        speed=(pose-prev)*60./max(1,t-self.history[0]['t']) if elapsed else np.zeros(6)
        close=speed[1]-x[4]; horizon=60.*max(0.,g[1]-.036)/max(close,.20)
        # Racket normal is oriented into the other half consistently. Encoder
        # geometry and camera velocity both existed before the current command.
        sign=1. if pose[4]>=0. else -1.;n=pose[3:]*sign;n0=prev[3:]*sign
        motion=pose-prev; ref_shift=d[:5]-q[:5];dv=x[3:]-speed[:3];
        extra=np.r_[g[1]/.55,g[0]/.23,g[2]/.22,dv/[1.4,3.6,1.4],float(n@dv)/3.4,n[[0,2]]/.35,
                    motion[:3]/.075,(n-n0)[[0,2]]/.23,np.max(abs((ref-q)[:5]))/.23,np.max(abs(ref_shift))/.40,
                    horizon/13.]
        return dict(key=np.r_[self.cue.key,np.clip(extra,-4,4)].tolist(),horizon=horizon,normal_speed=float(n@dv),
                    visible_history=elapsed,depth=float(x[1]),tick=t,n=self.cue.number,relative=g.tolist())

    def see(self,x,q,ref,d,t):
        h=self.cue.check(x,q,self.last,ref,d);self.last=q.copy();rows=[]
        if self.cue.key is None:self.history.clear();self.launch=None;self.late=False;return rows
        elif h is not None:self.history.clear();self.launch=t;self.late=False
        visible=x is not None and x[4]<-1.10 and p.RANGE[0]<x[1]<p.RANGE[1]
        if visible:
            x=np.asarray(x);z=self.describe(x,q,ref,d,t)
            if h is not None:rows.append(dict(stage=EARLY,**z))
            if not self.late and self.launch is not None and t-self.launch>=4 and len(self.history)>=4 and 5.5<=z['horizon']<=10.5:
                rows.append(dict(stage=LATE,**z));self.late=True
            self.history.append(dict(q=q.copy(),t=t));
        return rows


class Actor:
    ALL=[];BRANCH=None;RULE=None
    def __init__(self,role):
        self.raw=p.raw.Observation();self.watch=Watch();self.calls=0;self.cpu=0.;self.anchor=[];self.moves=[];self.w=None;self.n=None
        self.ALL.append(self)

    def command(self,x,q,ref,stride,lo,hi):
        t=process_time();d=self.raw.base(x,q).copy();b=np.clip((np.clip(d,lo,hi)-ref)/stride,-.8,.8);p0=self.BRANCH
        q0=self.watch.see(x,q,ref,d,self.calls)
        if self.n!=self.watch.cue.number:self.n=self.watch.cue.number;self.w=None
        for info in q0:
            self.anchor.append(info)
            if p0 is not None and self.n==p0[0] and info['stage']==p0[1]:self.w=np.asarray(p0[2]);
            if p0 is None and self.RULE is not None and info['stage']==LATE:self.w=self.RULE(np.asarray(info['key']));
        if self.w is not None and self.watch.cue.key is not None and np.any(self.w) and x is not None:
            m=p.pose_delta(x,q,self.w);d[:5]+=m
        o=np.clip((np.clip(d,lo,hi)-ref)/stride,-.8,.8)
        if np.max(abs(o-b))>.008:self.moves.append(dict(tick=self.calls,n=self.n,delta=(o-b).tolist(),active=self.w.tolist()))
        self.cpu+=process_time()-t;self.calls+=1;return o


def play(card,shot,choice=None,model=None):
    from .tt493_handoff_fit import Decision
    Actor.ALL=[];Actor.BRANCH=choice;Actor.RULE=staticmethod(Decision(model)) if model is not None else None
    with (patch.object(p.raw.source,'far',p.raw.local.partner),patch.object(p.raw.local.court.actor,'Player',Actor)):
        r=p.raw.local.court.native(card,shot,'raw')
    a=Actor.ALL[0];r['record'].update(cues=a.anchor,adjustment=a.moves);return r


def job(z):
    k,card,shot,a=z;r=play(card,shot,a);return dict(key=k,card=card,row=r)


def batch(file,jobs,cores,signature=None):
    s=seal();d=_read(file) if file.exists() else dict(plan=_hash(PLAN),signature=signature,rows=[])
    if (d['plan'],d['signature'])!=(_hash(PLAN),signature):raise ValueError('Changed acquired points or intervention assignments')
    ready={r['key']:r for r in d['rows']};tasks=[r for r in jobs if r[0] not in ready];
    if tasks:
        with get_context('spawn').Pool(len(cores),initializer=W.worker,initargs=(tuple(cores),)) as w:
            for x in w.imap_unordered(job,tasks,chunksize=1):
                ready[x['key']]=x;d['rows']=[ready[a[0]] for a in jobs if a[0] in ready];_write(file,d);r=x['row']['summary'];
                print('TT493',file.stem,x['key'],r['legal'],r['powered'],r['offers'],flush=True)
    return d


def practice(cores):
    d=seal()['rounds']['practice'];jobs=[(str(q['id']),q,d['shots'][str(q['id'])],None) for q in d['assessment']];return batch(BASE,jobs,cores)


if __name__=='__main__':
    s=ArgumentParser(description=__doc__);s.add_argument('stage',choices=('seal','practice'));s.add_argument('--cores',nargs='+',type=int,default=[2,4]);a=s.parse_args()
    if a.stage=='seal':seal()
    else:practice(a.cores)
