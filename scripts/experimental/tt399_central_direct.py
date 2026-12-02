"""Teach a search-free pupil on actual stochastic central-band regulation rallies."""
from argparse import ArgumentParser, Namespace
from collections import Counter
from contextlib import closing
import math
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import (tt253_native_bounce as speed, tt256_reachable_opponent as core,
               tt257_bound_games as teacher, tt386_direct_rehearsal as direct,
               tt381_joint_height_opponent as mixed)
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt54_training_speedups import enabled

ROOT=Path('artifacts/tt399_central_direct')
PLAN=ROOT/'protocol.json'
MODEL=ROOT/'policy.npz'
FIT=ROOT/'fit.json'
SOURCE=teacher.GAMES/'practice.json.gz'
OLD=direct.POLICY
G,MP=mixed.G,mixed.G.MP
SEED=399061871
N=6
PREFIX_POSITIVE=12
PREFIX_ROWS=4
K=32
DT=1./60.
BOUNDS=((-0.13,0.13),(-1.32,-1.255),(1.035,1.096),(3.30,3.87))


def central_draw(c,leg):
    """Same stock solver and atlas with a more concentrated continuous lottery."""
    rng=np.random.default_rng([c['seed'],SEED] if not leg else [c['reply_seed'],SEED,leg]);lo,hi=np.asarray(BOUNDS).T
    return tuple(rng.uniform(lo,hi))


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in p['pins'].items()):raise ValueError('Changed central curriculum sources')
        return p
    from . import tt388_direct_transfer as reserved
    h=mixed.h; r=h.old.base.low.pool;raw=r.measured_launches(G.FEEDS);_,_,seeds,deny,limits,_=r.reference.candidate_pool()
    for f in G.manifests(before=399):
        for a in G.fresh.records(_read(f)):
            j=a.get('id',a.get('release'))
            if isinstance(j,int):deny.add(j)
            seeds.update(a[k] for k in ('seed','reply_seed') if isinstance(a.get(k),int))
    mentor=_read(SOURCE);deny.update(c['id'] for c in mentor['cards']);
    for deck in reserved.assign()['decks'].values():deny.update(c['id'] for c in deck['assessment'])
    rng=np.random.default_rng(SEED);eligible=[i for i in r.eligible(raw,deny,limits) if i%16==13]
    if len(eligible)<2*N:raise ValueError('Need untested matched central and wide schedules')
    ids=rng.choice(eligible,2*N,replace=False).tolist()
    def rs():
        while (j:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(j);return j
    def deck(indices):
        cards=[dict(r.card(i,'full',j,rs()),opening='random',profile='reach',reply_seed=rs()) for j,i in enumerate(indices)]
        return dict(assessment=cards,shots={str(i):r.rotate(raw[i]) for i in indices},cap=G.CAP)
    stages={'central':deck(ids[:N]),'wide':deck(ids[N:])};pins=(Path(__file__),Path(direct.__file__),Path(core.__file__),core.ATLAS,
        Path(speed.__file__),SOURCE,G.weights(SOURCE),G.FEEDS,mixed.PLAN,Path(mixed.__file__),mixed.SOURCE,G.weights(mixed.SOURCE),OLD)
    p=dict(schema='tt399-one-central-course-frozen-searchfree-pupil',pins={str(f):_hash(f) for f in pins},
        source=[dict(id=c['id'],ordinal=j,deadline_own_return=PREFIX_POSITIVE) for j,c in enumerate(mentor['cards'][:PREFIX_ROWS])],
        request_bounds=BOUNDS,eligible_new=len(eligible),seed=SEED,decks=stages,
        method='Read true camera/encoder history and actually issued goal increments on the first twelve legally earned strokes '
               'of each of the first four old TT257 actual training points (or all of a shorter point). Observe the actual post-contact '
               'return phase without changing the old game tape. Fit a smooth current-state joint target from all earned phases. '
               'No random held screening or case-specific model. Every assessed tick recomputes from live visible ball and body; '
               'no gain switch, received target/ID/reward, planner, action candidate, or queued path.',
        score='Each of six new measured starts plays the exact same concentrated TT256 law for old TT386 and taught pupil. '
              'The same frozen pupil then plays the six independently assigned ordinary TT381 mixed regulation games with unchanged '
              'wider physical partner. Match old pupil there also. Every failure, no-feed, policy miss and native safety censor distinct. '
              'Natural complete points on both. No output-dependent data collection, tuning, or advancement gate on either panel.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p)
    for key,d in stages.items():_write(ROOT/(key+'-plan.json'),d)
    print('TT399 sealed new raw IDs',ids,'teacher oldest',[(v['id'],v['ordinal']) for v in p['source']],flush=True)
    return _read(PLAN)


def reobserve():
    p=seal();old=_read(SOURCE);ready=old['ready'];files=[]
    with (speed.enabled(),enabled(),MP.centered(ready),closing(core.arena()) as a):
        cam,rig,stride,lo,hi=MP.resources(a)
        with closing(cam):
            for spec in p['source']:
                j=spec['ordinal'];c,r=old['cards'][j],old['rows'][j];goal=ROOT/f"source-{c['id']}.npz";files.append(goal)
                if goal.exists():continue
                if spec['id']!=c['id']:raise ValueError('Changed measured mentor history')
                shots=[v['landing'] for v in r['score']['shots'] if v['side']==1]
                count=min(len(r['actions']),math.ceil(shots[PREFIX_POSITIVE-1]/DT)+9) if len(shots)>=PREFIX_POSITIVE else len(r['actions'])
                a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed']); eye=MP.Vision(rig,DT,raw=True);eye.eye=MP.LearnedOptics(eye.eye,G.COURSE.OPTIC)
                qref=np.array(ready); ref=[]; x=[]; q=[]; parity=[]; notes={s['tick']:s for s in r['searches']};start=process_time()
                for i,cmd in enumerate(r['actions'][:count]):
                    joints=a.joints.copy(); sight=MP.observed(eye,i,cam.capture() if i%2==0 else None,joints)
                    if i in notes:parity.append(np.inf if sight is None else np.max(abs(sight[:3]-notes[i]['p'])))
                    q.append(joints); x.append(np.full(6,np.nan) if sight is None else sight);ref.append(qref)
                    a.exchange(np.array(cmd),MP.FAR_COMMAND);qref=np.clip(qref+stride*np.array(cmd),lo,hi)
                events=[v for v in r['events'] if v['time']<=a.data.time+1e-9]
                if digest_json(a.events)!=digest_json(events) or (parity and max(parity)>1e-8):
                    first=next(((i,x,y) for i,(x,y) in enumerate(zip(a.events,events)) if digest_json(x)!=digest_json(y)),None)
                    raise ValueError(f'Archive native/image mismatch {c["id"]}, events {len(a.events)}/{len(events)}, '
                                     f'first={first}, max camera discrepancy {max(parity,default=0.)}')
                result=MP.audit(a.events,opening_side=1); hash_=digest_json(events);tmp=goal.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,x=x,q=q,ref=np.r_[np.asarray(ref),[qref]],u=r['actions'][:count],
                                    landing=shots,taught_pay=result['learner'],taught_far=result['opponent'],
                                    exact_native_digest=hash_,ready=ready,parity=max(parity,default=0.))
                tmp.replace(goal); print('TT399 teacher',c['id'],result['learner'],result['opponent'],'ticks',count,
                                         's',round(process_time()-start,2),flush=True)
    return files


def feature(x,q,ref,prev):
    # Continuous visual phase. It is recomputed from the current physical image,
    # and is not a timer or a target supplied by the opposing arm.
    inward=x[4]<0; tau=np.clip((-1.54-x[1])/min(-.9,x[4]),-.02,.50) if inward else 0.
    mix=np.clip((-.62-x[1])/.87,0.,1.)
    return np.r_[x[1]/.115, (.80*x[0]+.20*(x[0]+tau*x[3]))/.155, x[2]/.12,
        x[3]/.94,x[4]/1.20,x[5]/1.85,tau/.10,
        (.32+.40*mix)*q[:5]/.85,(.26+.43*mix)*(ref-q)[:5]/.25,
        .46*(q-prev)[:5]/(3.8*DT)]


def fit():
    if FIT.exists():
        d=_read(FIT)
        if d['plan']!=_hash(PLAN) or d['policy_sha256']!=_hash(MODEL):raise ValueError('Already seen a different fit')
        return d
    p=seal(); blocks=[];info=[]
    files=[ROOT/f"source-{v['id']}.npz" for v in p['source']]
    if not all(f.exists() for f in files):raise ValueError('Reobserve all prospectively chosen teacher prefixes first')
    for spec,path in zip(p['source'],files,strict=True):
        with np.load(path) as f:x,q,ref,score,ready,taught,past=(f[k] for k in ('x','q','ref','landing','ready','taught_pay','taught_far'))
        used=Counter();near=False; before=-99
        score=score[:int(taught)]
        for t,v in enumerate(x):
            if not np.isfinite(v).all():
                if t-before>7:near=False
                continue
            before=t
            if v[4]<-.9 and v[1]<-.58:near=True
            if v[4]>.9 and v[1]>.46:near=False
            if t<1 or t+2>=len(ref) or not(-1.80<v[1]<.35 and (v[4]<-.9 or near and v[4]>.9)):continue
            sign=-1 if v[4]<0 else 1; j=np.searchsorted(score,t*DT);dt=score[j]-t*DT if j<len(score) else math.inf
            previous=t*DT-score[j-1] if j else math.inf
            if dt>1.46 and not(sign>0 and previous<.24):continue
            y=np.r_[ref[t+2,:5],q[t,:5]]
            blocks.append((feature(v,q[t],ref[t],q[t-1]),y,sign,spec['id']));used[str(sign)]+=1
        info.append(dict(id=spec['id'],real_teacher_paid=int(taught),real_far_paid=int(past),f=str(path),sha256=_hash(path),labels=dict(used)))
    X,Y,S,C=map(np.asarray,zip(*blocks,strict=True)); np.savez_compressed(MODEL,x=X,y=Y,sign=S,groups=C,ready=ready)
    r=dict(plan=_hash(PLAN),policy_sha256=_hash(MODEL),corpus=len(X),sources=info)
    _write(FIT,r);print('TT399 trained',len(X),'synchronized real rows',r['policy_sha256'],flush=True);return r


class PhaseField:
    """One local vector field tracking a moving camera-conditioned target, not a tape."""
    def __init__(self):
        self.policy_hash=_hash(MODEL); f=_read(FIT)
        if f['policy_sha256']!=self.policy_hash or f['plan']!=_hash(PLAN):raise ValueError('Unexpected trained field')
        with np.load(MODEL) as d:
            x,y,s,g=(d[k] for k in ('x','y','sign','groups'));self.home=d['ready'];self.by={}
            for k in (-1,1):
                m=s==k;self.by[k]=(cKDTree(x[m]),x[m],y[m],g[m])
        self.begin()

    def begin(self):
        self.previous=None;self.latest=None;self.stale=99;self.seen_near=False;self.calls=Counter();self.dist=[]

    def command(self,x,q,ref,stride,lower,upper):
        key=None;sgn=0
        if self.previous is None:self.previous=q.copy()
        if x is not None:
            self.latest=np.asarray(x).copy();self.stale=0
        else:
            self.stale+=1
            if self.latest is not None and self.stale<=3 and self.latest[1]<-.70:
                # Brief optical occlusion: extrapolate a sensor estimate, never motor time.
                t=self.stale*DT;x=self.latest.copy();x[:3]+=t*x[3:];x[2]-=4.905*t*t;x[5]-=9.81*t
        goal=self.home.copy()
        if x is not None:
            if x[4]<-.9 and x[1]<-.58:self.seen_near=True
            if x[4]>.9 and x[1]>.46:self.seen_near=False
            if -1.80<x[1]<.35 and (x[4]<-.9 or (self.seen_near and x[4]>.9)):
                sgn=-1 if x[4]<0 else 1;key=feature(x,q,ref,self.previous);tree,a,b,g=self.by[sgn]
                d,i=tree.query(key,k=K);spread=max(.34,d[8]);w=np.exp(-.5*(d/spread)**2)
                # Causal q and reference stay in the local regression. Smoothly
                # avoid averaging dissimilar paid wrist/shoulder configurations.
                _,igroup,n=np.unique(g[i],return_inverse=True,return_counts=True);w/=np.sqrt(n[igroup]);
                w*=np.exp(-.17*np.sum(((b[i,:5]-b[i[0],:5])/.18)**2,axis=1));w/=w.sum()
                v=a[i]-key;mean=w@v;ym=w@b[i];z=v-mean
                fit=np.linalg.solve(z.T@(w[:,None]*z)+.085*np.eye(len(key)),z.T@(w[:,None]*(b[i]-ym)))
                target=ym-np.clip(mean@fit,-.075,.075)
                goal[:5]=target[:5]+.22*np.clip(target[5:]-q[:5],-.09,.09)
                self.calls['visual_inbound' if sgn<0 else 'visual_recovery']+=1;self.dist.append(float(d[0]))
        self.previous=q.copy()
        u=np.clip((np.clip(goal,lower,upper)-ref)/stride,-.8,.8)
        return u,key,sgn


def play(scope,kind):
    p=seal();d=p['decks'][scope];s=ROOT/(scope+'-plan.json');dest=ROOT/f'{scope}-{kind}.json.gz';r=PhaseField() if kind=='taught' else direct.Direct(OLD)
    if _read(s)!=d:raise ValueError('Changed independent physical assignment')
    if dest.exists() and any(x['tt386']['policy_sha256']!=r.policy_hash for x in _read(dest)['rows']):raise ValueError('Different pupil at saved point boundary')
    def records(f):
        if Path(f)!=G.FEEDS:raise ValueError('Changed native measured start archive')
        return {int(k):v for k,v in d['shots'].items()}
    a=Namespace(n=N,mode='frozen',deck='assessment',cap=d['cap'],feeds=G.FEEDS,resume=dest.exists())
    with (patch.object(MP,'play',direct.play(r)),patch.object(MP,'DeepField',lambda *a,**k:None),
          patch.object(MP,'measured_launches',records)):
        if scope=='central':
            with (speed.enabled(),patch.object(core,'draw',central_draw),patch.object(teacher.game,'full',core)):
                teacher.game.evaluate(a,mixed.SOURCE,s,dest,'full',direct.Checkpoint)
        else:
            cache=Counter()
            def annotate(*x,**kw):
                row=drive(*x,**kw); c=x[7]; req=row['placements']['requested'];invitations=[]
                for q in req:
                    j=q['leg'];mode=mixed.draw(c,j);invitations.append(dict(leg=j,mode=mode))
                    if mixed.portfolio(c,j,mode)!=q['portfolio']:raise ValueError('Unchanged wide law violated')
                row['tt381']=dict(role='mixed',invitations=invitations,upper_search=x[0].partner.high_log);return row
            drive=MP.play
            with (mixed.coach(mixed.draw,cache),mixed.h.old.base.native.driver.enabled(),patch.object(G,'checked',lambda:d),
                  patch.object(G,'FORKS',()),patch.object(G,'CAP',d['cap']),patch.object(G,'ContinuePlayer',direct.Checkpoint),
                  patch.object(MP,'play',annotate),patch.object(G.active,'Trace',mixed.Trace)):
                G.evaluate(role='tt399-wide-'+kind,plan=s,path=dest,source=mixed.SOURCE,draw_count=N)
    x=mixed.h.finished(dest,N)
    if any(q['searches'] or q['tt386']['candidate_rollouts'] or q['tt386']['policy_sha256']!=r.policy_hash for q in x['rows']):
        raise ValueError('A different or simulated near action escaped')
    print('TT399 actual',scope,kind,[q['score']['learner'] for q in x['rows']],[q['score']['opponent'] for q in x['rows']],flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('phase',choices=('seal','reobserve','fit','central-base','central-taught','wide-base','wide-taught'))
    s=cli.parse_args().phase
    if '-' in s:play(*s.split('-'))
    else:{'seal':seal,'reobserve':reobserve,'fit':fit}[s]()
