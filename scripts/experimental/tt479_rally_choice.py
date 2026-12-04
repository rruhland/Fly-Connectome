"""Collect actual whole-point suffixes for a causal receive-level direct motor decision."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt475_impact_policy as p475
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes


ROOT=Path('artifacts/tt479_rally_choice');PLAN=ROOT/'protocol.json';BASE=ROOT/'practice.json.gz'
BRANCH=ROOT/'actual-suffixes.json.gz';CUT=ROOT/'roll-in-cuts.json';ASSESS=ROOT/'held-native.json.gz'
MODEL=ROOT/'feedback-choice.json';PREV=p475.ROOT/'held-physical.json.gz';BEFORE=p475.PLAN
SEED=4791203; N={'practice':24,'held':24};ROLES=('trusted','adaptive','always')
M=p475.M


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Changed frozen native actor, experiment, or inputs')
        return p
    bank,raw=p475.match.measured();_,_,seeds,deny,bounds,_=bank.reference.candidate_pool()
    paths=set(M.G.manifests(before=479));
    for f in ROOT.parent.glob('tt4[34567][0-9]_*'):
        for g in ('*plan.json','*starts.json','**/protocol.json','streak-*.json.gz','witness.json.gz'):
            paths.update(f.glob(g))
    for q in sorted(paths):
        for r in M.G.fresh.records(_read(q)):
            i=r.get('id',r.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    def fp(j):return digest_json({k:v for k,v in bank.rotate(raw[j]).items() if k!='id'})
    used={fp(j) for j in deny if j in raw};ids=[]
    for j in sorted(bank.eligible(raw,deny,bounds)):
        if j%16==4 and fp(j) not in used:ids.append(j);used.add(fp(j))
    rng=np.random.default_rng(SEED);rng.shuffle(ids)
    def rs():
        while (n:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(n);return n
    T={}
    for name,n in N.items():
        cards=[]
        for width in ('compact','lateral'):
            if len(ids)<48:raise ValueError('Independent measured pool is exhausted')
            chosen,ids=ids[:48],ids[48:];cs=[dict(bank.card(j,'full',k,rs()),opening='random',profile='reach',exposure=width,reply_seed=rs()) for k,j in enumerate(chosen)]
            cs.sort(key=lambda c:M.draw(c,0)[0]);
            for q in np.array_split(np.arange(len(cs)),4):cards.extend(cs[int(j)] for j in rng.choice(q,n//8,replace=False))
        rng.shuffle(cards);cards=[dict(c,index=i) for i,c in enumerate(cards)]
        T[name]=dict(assessment=cards,shots={str(c['id']):bank.rotate(raw[c['id']]) for c in cards})
    p=dict(schema='tt479-paired-earned-full-suffix-choice',seeds=SEED,
           decks=T,historical_training='Former TT475 16-way held panel becomes explicitly development only. No use of these shots in TT479 held.',
           development='All archived playable opening decisions plus later decisions in the old six most informative supported longer points and '
                       'all new practice playable opening cuts. One later cut per new practice release if eligible. Old later selection uses descending native '
                       'remaining-return count then fixed seeded hash, no outcomes from the offered new action. Native state only verifies identical incoming and score.',
           acquisition='At the exact same visual cue and unchanged actual prior controls, compare keeping the incumbent against the existing TT475 correction '
                       'for this single receive only. Both branches return to the trusted controller for all later decisions, play the full point, and count all '
                       'native official legal returns including wins without answer. Held controller may decide on each visually new receive.',
           evaluation='At all fresh assigned starts compare frozen trusted, learned direct chooser and ungated unchanged TT475 on full native points. '
                      'Report paired typical returns, zeros, exact new and lost openings, real wins and continuations separately, and cell coverage.',
           pins={str(f):_hash(f) for f in (Path(__file__),Path(p475.__file__),Path(M.__file__),p475.MODEL,BEFORE,PREV,
                 Path(p475.rival.__file__),M.G.FEEDS,p475.actuator.board.MAP,p475.BODY,M.continued.ENTRY,p475.raw_policy.lesson.MODEL)})
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print('TT479 prospective IDs',[(k,[x['id'] for x in v['assessment']]) for k,v in T.items()],flush=True);return p


class Receive:
    """Recognize new approaches using public stereo only, not native contact or event clocks."""
    def __init__(self):
        self.armed=True;self.latest=None;self.previous=None;self.n=0;self.selected=False

    def state(self,x,q,past,ref,u):
        if x is None:return None
        x=np.asarray(x); prior=self.latest;self.latest=x.copy();self.previous=prior
        # A seen retreat from the arm/return to the far half releases the prior decision.
        if x[1]>-.55 or (x[4]>.75 and x[1]>-1.13):
            self.armed=True;self.selected=False;return None
        if not self.armed or past is None or not (-.96 < x[1] < -.73 and x[4]<-1.15):return None
        self.armed=False;self.n+=1
        b,_=p475.body();pose,prev=b.predict([q,past]);relative=x[:3]-pose[:3]; rate=(pose-prev)*60.
        # Current public depth and body pose matter. No phase inferred from a referee or native game step.
        key=np.array([x[0]/.24,(x[2]-1.0)/.22,x[3]/1.40,(x[4]+3.6)/1.6,x[5]/1.6,
                      relative[0]/.21,(relative[1]-.75)/.16,relative[2]/.22,pose[3]/.33,pose[5]/.37,
                      rate[0]/1.4,rate[1]/1.6,rate[2]/1.5,np.linalg.norm(u[:5])/.65,
                      (x[5]-(prior[5] if prior is not None else x[5]))/.60])
        return np.clip(key,-4.,4.)


class Actor(p475.BASE):
    LIVE=[]; SELECT=None; FULL=False; BETA=None
    def __init__(self,w,field):
        self.main=not self.LIVE;self.LIVE.append(self);self.hook=Receive();self.choices=[];self.impulse=[]
        super().__init__(w,field)

    def command(self,x,q,ref,stride,lo,hi):
        past=self.prev_q;u,k,p=super().command(x,q,ref,stride,lo,hi)
        if not self.main:return u,k,p
        a=self.hook.state(x,q,past,ref,u)
        if a is not None:
            choose=self.SELECT(a) if self.SELECT is not None else (False,{})
            self.hook.selected,meta=bool(choose[0]),choose[1]
            self.choices.append(dict(tick=self.t,observable_index=self.hook.n,key=a.tolist(),chosen=self.hook.selected,**meta))
        if not self.FULL and not self.hook.selected:return u,k,p
        v,z=p475.physical_rate(x,q,past,ref,u,stride,lo,hi,self.BETA)
        if z is not None and np.max(np.abs(v-u))>.012:
            self.impulse.append(dict(tick=self.t,observable_index=self.hook.n,delta=(v-u).tolist()))
        self.rows[-1][4]=v.tolist();return v,k,p


def physical(card,shot,selector=None,always=False):
    Actor.LIVE=[];Actor.FULL=always;Actor.SELECT=staticmethod(selector) if selector is not None else None;Actor.BETA=_read(p475.MODEL)['beta'];
    player=p475.raw_policy.Player(_read(p475.raw_policy.lesson.MODEL));log=[]
    with p475.rival.enabled(log),patch.object(M,'Actor',Actor):
        r=M.play(M.WORLD[0],card,shot,'proposal',player)
    a=Actor.LIVE[0];r.update(impulse=a.impulse,decision=a.choices,far_fallback_audit=log)
    return r


def archived_decisions(base):
    """Reconstruct exactly the new read-only cue from original public control history."""
    h=Receive();past=None;choices=[]
    for tick,x,q,ref,u in base['public']:
        key=h.state(x,q,past,ref,np.asarray(u));past=q
        if key is not None:choices.append(dict(tick=tick,observable_index=h.n,key=key.tolist(),chosen=False))
    return choices


def native_cue_rows(base):
    old=base['placements']['delivered']; F,_,_=p475.scopes_labels(base['events']);choices=base.get('decision')
    if choices is None:choices=archived_decisions(base)
    if len(F)!=len(old):raise ValueError('Scoring does not match actual declared receipts')
    out=[]
    for j,D in enumerate(old):
        until=F[j+1] if j+1<len(F) else float('inf');a=next((q for q in choices if F[j]<=q['tick']<until),None)
        if a is not None:
            out.append(dict(**a,leg=j,arrival=p475.raw_policy.prior.arrival(base['events'],D)))
    return out


@lru_cache(maxsize=1)
def source():
    p=seal();d=p['decks']['practice'];hist=_read(BEFORE)['rounds']['transfer'];OLD={q['id']:q['game'] for q in _read(PREV)['rows'] if q['role']=='base'}
    f=_read(BASE);NEW={q['id']:q['game'] for q in f['rows']};
    if f['plan']!=_hash(PLAN) or len(NEW)!=N['practice']:raise ValueError('Incomplete actual acquisition base')
    maps=[{q['id']:(q,v['shots'][str(q['id'])],b[q['id']]) for q in v['assessment']} for v,b in ((hist,OLD),(d,NEW))]
    return maps


def cuts():
    s=source()
    if CUT.exists():
        f=_read(CUT)
        if f['base']!=_hash(BASE) or f['previous']!=_hash(PREV):raise ValueError('Changed enrollment')
        return f
    rows=[];skips=[]
    for group,seq in enumerate(s):
        later=[]
        for i,(c,shot,game) in seq.items():
            cues=native_cue_rows(game)
            if not any(q['leg']==0 for q in cues):skips.append(dict(id=i,source=group,offered=game['far'],reason='no public cue' if game['far'] else 'no playable offer'))
            for z in cues:
                if not z['leg']:rows.append(dict(id=i,source=group,**z));continue
                rank=digest_json(dict(id=i,leg=z['leg'],salt=SEED+21));later.append((int(game['own']-z['leg']),rank,dict(id=i,source=group,**z)))
        done=set(); later=sorted(later,key=(lambda q:(-q[0],q[1])) if group==0 else (lambda q:q[1]))
        for _,__,r in later:
            if r['id'] in done:continue
            done.add(r['id']);rows.append(r)
            if group==0 and len(done)==6:break
    f=dict(plan=_hash(PLAN),base=_hash(BASE),previous=_hash(PREV),rows=rows,skipped_openings=skips)
    _write(CUT,f);print('TT479 practice cuts',Counter(('later' if q['leg'] else 'opening',q['source']) for q in rows),'kept blanks',skips,flush=True);return f


def practice_job(job):
    c,shot=job;t=process_time();r=physical(c,shot);return dict(id=c['id'],game=r,cpu_s=process_time()-t)


def branch_job(job):
    z,c,shot,b=job; t=process_time();target=z['observable_index'];i=z['leg'];cue=z['tick'];
    n=0
    def select(key):
        nonlocal n
        n+=1;return n==target,{}
    g=physical(c,shot,select);opts=[v for v in g['decision'] if v['chosen']]
    if len(opts)!=1 or opts[0]['tick']!=cue or not np.allclose(opts[0]['key'],z['key'],atol=1.e-9,rtol=0.) or g['actions'][:cue]!=b['actions'][:cue]:
        raise ValueError('Original causal public roll-in did not match before actual intervention')
    deliveries=g['placements']['delivered'];
    if len(deliveries)<=i or p475.raw_policy.prior.arrival(g['events'],deliveries[i])!=z['arrival']:
        raise ValueError('Not the same actual struck ball on acquired alternatives')
    base=rally_outcomes(b['events']);alternate=rally_outcomes(g['events']);
    if base[:i]!=alternate[:i] or any(q['reward'] is None for q in [*base,*alternate]):raise ValueError('Missing adjudication or altered prior reward')
    changed=[x for x in g['impulse'] if x['observable_index']==target];nonnominal=any(x['observable_index']!=target for x in g['impulse']);
    if nonnominal:raise ValueError('Current practice decision must not alter later arm policy')
    return dict(id=z['id'],leg=i,source=z['source'],key=z['key'],trial=g,prefix_reward=base[:i],roles=[base[i:],alternate[i:]],
                changed=len(changed),held_incoming=z['arrival'],cpu_s=process_time()-t)


def held_job(job):
    card,shot,role,package=job;t=process_time();
    from .tt479_rally_readout import Readout
    r=physical(card,shot,Readout(package) if role=='adaptive' else None,role=='always')
    return dict(id=card['id'],role=role,game=r,cpu_s=process_time()-t)


def batch(stage,cores):
    p=seal();p475.seal();p0=None
    if stage=='practice':
        d=p['decks'][stage];rows=d['assessment'];f=BASE;fn=practice_job
        job=lambda q:(q,d['shots'][str(q['id'])]);key=lambda z:z['id']
    elif stage=='collect':
        d=cuts();rows=d['rows'];f=BRANCH;fn=branch_job;p0=_hash(CUT);s=source()
        job=lambda q:(q,*s[q['source']][q['id']]);key=lambda z:(z['id'],z['leg'])
    else:
        d=p['decks']['held'];rows=[dict(c,role=role) for c in d['assessment'] for role in ROLES];f=ASSESS;fn=held_job;p0=_hash(MODEL);m=_read(MODEL)
        job=lambda q:({k:v for k,v in q.items() if k!='role'},d['shots'][str(q['id'])],q['role'],m);key=lambda z:(z['id'],z['role'])
    a=_read(f) if f.exists() else dict(plan=_hash(PLAN),stage=stage,source=p0,rows=[])
    if a['plan']!=_hash(PLAN) or a['source']!=p0:raise ValueError('Different experiment stream')
    have={key(q):q for q in a['rows']};tasks=[job(q) for q in rows if key(q) not in have]
    if tasks:
        with get_context('spawn').Pool(len(cores),initializer=M.worker,initargs=(tuple(cores),)) as w:
            for z in w.imap_unordered(fn,tasks,chunksize=1):
                have[key(z)]=z;a['rows']=[have[key(q)] for q in rows if key(q) in have];_write(f,a)
                print('TT479',stage,len(have),key(z),([sum(r['legal'] for r in q) for q in z['roles']] if 'roles' in z else
                       (z['game']['own'],z['game']['far'],len(z['game']['impulse']))),flush=True)
    return a


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('seal','practice','collect','held'))
    parser.add_argument('--cores',type=int,nargs='+',default=[4]);cmd=parser.parse_args()
    if cmd.stage=='seal':seal()
    else:batch(cmd.stage,cmd.cores)
