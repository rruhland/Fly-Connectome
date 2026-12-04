"""Acquire sagittal blade-rate feedback from real touched-stroke motor contrasts."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt416_optical_departure as optics, tt429_effect_feedback as actuator
from . import tt458_earned_policy as raw_policy, tt462_streak_match as match
from . import tt463_reactive_repair as rival, tt475_outgoing_census as audit
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

ROOT=audit.ROOT;PLAN=ROOT/'protocol.json';BODY=actuator.ROOT/'prototype.npz';BASELINE=ROOT/'practice-native.json.gz'
CASES=ROOT/'physical-cuts.json';ACTUAL=ROOT/'acquired-effects.json.gz';MODEL=ROOT/'policy.json'
M=match.motor; BASE=M.Actor
SEED=4751203;CARD={'practice':24,'transfer':16};KINDS=('forward_short','reverse_floor','paid','unknown_fault')
# Competence categories are an experiment enrollment/evaluation label only.
PER_KIND={'forward_short':4,'reverse_floor':3,'paid':3,'unknown_fault':1}
MODE_SCALE=np.array([1.12,.95,2.30,.70,2.20]);MAX_RATE=.59
LEG_LIMIT=48


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Sealed learner identity, prior, or input changed')
        return p
    pool,raw=match.measured();_,_,seeds,deny,bounds,_=pool.reference.candidate_pool()
    prior=set(M.G.manifests(before=475));
    for f in ROOT.parent.glob('tt4[34567][0-9]_*'):
        if f==ROOT:continue
        for pat in ('*plan.json','*starts.json','**/protocol.json','streak-*.json.gz','witness.json.gz'):
            prior.update(f.glob(pat))
    for p in sorted(prior):
        for r in M.G.fresh.records(_read(p)):
            i=r.get('id',r.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    def fp(i):return digest_json({j:v for j,v in pool.rotate(raw[i]).items() if j!='id'})
    used={fp(i) for i in deny if i in raw};ids=[]
    for i in sorted(pool.eligible(raw,deny,bounds)):
        f=fp(i)
        if i%16==8 and f not in used:ids.append(i);used.add(f)
    rng=np.random.default_rng(SEED);rng.shuffle(ids)
    def rs():
        while (x:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(x);return x
    rounds={}
    for k,n in CARD.items():
        A=[]
        for width in ('compact','lateral'):
            q=ids[:48];del ids[:48];qa=[dict(pool.card(j,'full',i,rs()),opening='random',profile='reach',exposure=width,reply_seed=rs()) for i,j in enumerate(q)]
            n0=n//8
            qa.sort(key=lambda q:M.draw(q,0)[0]);
            for f in np.array_split(np.arange(len(qa)),4):A.extend(qa[int(i)] for i in rng.choice(f,n0,replace=False))
        rng.shuffle(A);cs=[dict(q,index=i) for i,q in enumerate(A)];
        rounds[k]=dict(assessment=cs,shots={str(c['id']):pool.rotate(raw[c['id']]) for c in cs})
    directions=np.array([[[1.,.60,0.],[.55,.45,0.]],[[0.,.73,.68],[.17,.76,.55]],
                         [[.68,-.35,.40],[.79,.45,-.30]]]);directions/=np.sqrt(np.mean(directions**2,axis=(1,2)))[:,None,None]
    p=dict(schema='tt475-actual-sagittal-impulse-feedback',rounds=rounds,fit_directions=directions.tolist(),
           method='The current optical paddle-rate Jacobian and measured short encoder-response model map an learned '
                  'sagittal rate correction to currently feasible signed joints. Read present relative closure, blade motion '
                  'and ball observation at each tick; there is no target intercept, timed stroke, near search, or native pose. '
                  'Learn the amplitudes from real balanced action contrasts on actually reached receives, retaining all tactile '
                  'deficits, previously legal controls and unavailable public outcomes separately.',
           windows='Only early public measured inward approach cues can enroll a physical branch. Native terminal '
                   'fault/impact are post-play audit labels and cannot enable or time the motor. New baseline games, '
                   'practice target receipts and independent transfer share no measured release. Primary score is +1 for any '
                   'actual legal own hit, even a winner; public visible progress shapes only ties or absent rewards.',
           gates='Start with separate physically measured forward-short and reverse/floor groups, controls and unknowns. '
                 'Require actual signed issued change and distinct attained body directions. Do not open final complete transfer '
                 'unless at least two independent previously missed training cues turn legal for one learned treatment with '
                 'no prior paid loss and meaningful motion authority, then freeze the policy. All full-game endings saved.',
           pins={str(f):_hash(f) for f in (Path(__file__),Path(M.__file__),Path(rival.__file__),Path(match.__file__),
             raw_policy.lesson.MODEL,M.continued.ENTRY,actuator.board.MAP,BODY,actuator.ROOT/'prototype-fit.json',
             M.G.FEEDS,M.C.core.ATLAS,audit.P)})
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print('TT475 independent assignments',[(k,[c['id'] for c in g['assessment']]) for k,g in rounds.items()],flush=True)
    return p


@lru_cache(maxsize=1)
def body():
    with np.load(BODY) as f:dyn=f['effect_act'][:,5:].T/.05
    return actuator.board.BodyMap(),dyn


def smooth(s):
    y=float(np.clip(s,0.,1.));return y*y*(3.-2.*y)


def physical_rate(x,q,past,ref,u,stride,lo,hi,theta):
    """One regularized direct local map from learned impulse dimensions to present rates."""
    if x is None or past is None or x[4]>=-.95 or not -1.61 < x[1] < -.73:return u,None
    optics_map,dyn=body();pose0,pose1=optics_map.predict([q,past]);gap=x[1]-pose0[1]
    # Smoothly operate during current measured closure, before the ball leaves.
    strength=smooth((.82-gap)/.20)*smooth((gap+.12)/.16)*smooth((1.635+x[1])/.16)
    if strength<.018:return u,None
    early=smooth((gap-.15)/.54);E=np.asarray(theta);intent=strength*(early*E[0]+(1.-early)*E[1]);
    if not np.any(intent):return u,None
    J=actuator.blade_jacobian(optics_map,np.asarray(q))[[1,2,4,0,3],:]; response=(J@dyn)/MODE_SCALE[:,None]
    z=np.r_[intent,0.,0.];weight=np.array([1.,1.,.78,.28,.25]);K=response.T@(weight[:,None]*response)+.27*np.eye(5)
    correction=np.linalg.solve(K,response.T@(weight*z))
    l=np.maximum(-MAX_RATE,np.maximum(-.8-u[:5],(lo[:5]-ref[:5])/stride[:5]-u[:5]));
    h=np.minimum(+MAX_RATE,np.minimum(.8-u[:5],(hi[:5]-ref[:5])/stride[:5]-u[:5]))
    q0=np.clip(correction,l,h);v=u.copy();v[:5]+=q0
    return v,dict(gap=gap,public_pose=pose0.tolist(),public_rate=((pose0-pose1)*60.).tolist(),intended=intent.tolist(),
                  estimated_rate_change=(response@q0).tolist(),actually_issued=q0.tolist(),strength=strength)


class Student(BASE):
    ACTUAL=[];PARAM=None;CLOCK=None
    def __init__(self,w,field):
        self.n=len(self.ACTUAL);self.ACTUAL.append(self);self.impulse=[];self.seen_outward=False
        super().__init__(w,field)
    def command(self,x,q,ref,stride,lo,hi):
        past=self.prev_q;u,k,p=super().command(x,q,ref,stride,lo,hi)
        if self.n or self.PARAM is None:return u,k,p
        if self.CLOCK is not None:
            if self.t<self.CLOCK:return u,k,p
            if x is not None and self.t>=self.CLOCK+2 and x[4]>.35:self.seen_outward=True
            if self.seen_outward or self.t>=self.CLOCK+LEG_LIMIT:return u,k,p
        v,z=physical_rate(x,q,past,ref,u,stride,lo,hi,self.PARAM)
        if z is not None and np.max(abs(v-u))>.012:self.impulse.append(dict(tick=self.t,obs=x.tolist(),q=q.tolist(),**z))
        self.rows[-1][4]=v.tolist()
        return v,k,p


def apply(card,shot,beta=None,clock=None):
    Student.ACTUAL=[];Student.PARAM=beta;Student.CLOCK=clock;readout=raw_policy.Player(_read(raw_policy.lesson.MODEL));log=[]
    with rival.enabled(log),patch.object(M,'Actor',Student):
        r=M.play(M.WORLD[0],card,shot,'proposal',readout)
    r['impulse']=Student.ACTUAL[0].impulse;r['far_fallback_audit']=log
    return r


def scan_job(job):
    c,s=job;t=process_time();r=apply(c,s);return dict(id=c['id'],row=r,cpu_s=process_time()-t)


def practice(cores):
    p=seal();d=p['rounds']['practice'];q=_read(BASELINE) if BASELINE.exists() else dict(plan=_hash(PLAN),rows=[])
    if q['plan']!=_hash(PLAN):raise ValueError('Changed force and novice source protocol')
    have={x['id']:x for x in q['rows']};jobs=[(c,d['shots'][str(c['id'])]) for c in d['assessment'] if c['id'] not in have]
    if jobs:
        with get_context('spawn').Pool(len(cores),initializer=M.worker,initargs=(tuple(cores),)) as w:
            for r in w.imap_unordered(scan_job,jobs,chunksize=1):
                have[r['id']]=r;q['rows']=[have[c['id']] for c in d['assessment'] if c['id'] in have];_write(BASELINE,q)
                print('TT475 baseline',len(have),r['id'],r['row']['own'],r['row']['far'],flush=True)
    enroll()


def public_out(row,leg,t):
    f,_,_=scopes_labels(row['events']);e=f[leg+1] if leg+1<len(f) else row['public'][-1][0]+1
    return audit.departure(row['public'],t,e)


def scopes_labels(e):return audit.scopes.full_labels(e)


def enroll():
    p=seal();data=_read(BASELINE)
    if data['plan']!=_hash(PLAN) or len(data['rows'])!=CARD['practice']:raise ValueError('Incomplete original assigned practice')
    if CASES.exists():
        x=_read(CASES)
        if x['archive']!=_hash(BASELINE):raise ValueError('Changed completed native practice')
        return x
    rng=np.random.default_rng(SEED+11);q={k:[] for k in KINDS}
    for row in data['rows']:
        z=row['row'];e=z['events'];term=z['state'];f,_,_=scopes_labels(e)
        end=next(v for v in reversed(e) if v['kind']=='point');T=z['public'];events=rally_outcomes(e)
        for j,a in enumerate(z['placements']['delivered']):
            if not a['near_contact']:continue # offline practice enrollment only
            tip=f[j+1] if j+1<len(f) else end['time']*60.;
            cue=next((r for r in T if f[j]<r[0]<tip and r[1] is not None and -.91<r[1][1]<-.74 and r[1][4]<-1.15),None)
            if cue is None:continue
            t=int(cue[0]);o=public_out(z,j,t);score=events[j]['reward']
            diagnosis='paid' if score==1 else 'forward_short' if end['reason']=='own_half' and o['status']=='observed_outward' else \
                      'reverse_floor' if end['reason']=='floor' and o['status']=='no_confirmed_outward' else 'unknown_fault'
            # A visible floor miss with a measured backward separation is a distinct post-play audit label.
            touch=a['near_contact'];s=next((v for v in e if touch['time']<v['time']<tip/60.+.0001 and v.get('collider')=='learner_racket'),None)
            if score==0 and end['reason']=='floor' and s is not None and s['velocity'][1]<0.:diagnosis='reverse_floor'
            q[diagnosis].append(dict(id=row['id'],leg=j,tick=t,earned=score,classification=diagnosis,public_at_cue=cue,
                    baseline_departs=o,body_inward_before=int(sum(r[1] is not None and r[1][4]<-1.1 for r in T[t:t+11])),
                    source_reason=end['reason'],lat=float(cue[1][0]),arrival=raw_policy.prior.arrival(e,a)))
    xs=[];seen=set()
    for k,m in q.items():
        a=[x for x in m if x['body_inward_before']>=5];rng.shuffle(a)
        # Prioritize genuinely later points when balancing the retained controls.
        if k=='paid':a=sorted(a,key=lambda t:not bool(t['leg']))
        n=0
        for z in a:
            if z['id'] in seen:continue
            seen.add(z['id']);xs.append(z);n+=1
            if n==PER_KIND[k]:break
    p=dict(plan=_hash(PLAN),archive=_hash(BASELINE),cases=xs,available={k:len(x) for k,x in q.items()},
           selected=dict(Counter(x['classification'] for x in xs)))
    _write(CASES,p);print('TT475 new actual reached cases',p['selected'],[(x['id'],x['leg'],x['classification']) for x in xs],flush=True)
    return p


def branches(task):
    case,c,s,base,directions=task;out=[];begin=process_time()
    for j,W in enumerate(directions):
        for sign in (-1,1):
            beta=sign*.62*np.asarray(W);r=apply(c,s,beta,case['tick']);i=case['leg'];D=r['placements']['delivered'];t0=case['tick']
            if r['actions'][:t0]!=base['actions'][:t0] or len(D)<i+1 or raw_policy.prior.arrival(r['events'],D[i])!=case['arrival']:
                raise ValueError('Real practice cut changed the archived actual incoming state')
            pub=rally_outcomes(r['events'])[i];o=public_out(r,i,t0);out.append(dict(direction=j,beta=beta.tolist(),sign=sign,actual=pub,
                outgoing=o,quality=audit.quality(o),game=r,changed=bool(r['impulse'])))
    return dict(id=c['id'],case=case,branches=out,cpu_s=process_time()-begin)


def collect(cores):
    p=seal();x=enroll();b={r['id']:r['row'] for r in _read(BASELINE)['rows']};d=p['rounds']['practice']
    C={r['id']:r for r in d['assessment']};plus=_read(ACTUAL) if ACTUAL.exists() else dict(plan=_hash(PLAN),cases=_hash(CASES),rows=[])
    if plus['plan']!=_hash(PLAN) or plus['cases']!=_hash(CASES):raise ValueError('Changed real acquisition')
    old={r['id']:r for r in plus['rows']};jobs=[(r,C[r['id']],d['shots'][str(r['id'])],b[r['id']],p['fit_directions']) for r in x['cases'] if r['id'] not in old]
    if jobs:
        with get_context('spawn').Pool(len(cores),initializer=M.worker,initargs=(tuple(cores),)) as w:
            for row in w.imap_unordered(branches,jobs,chunksize=1):
                old[row['id']]=row;plus['rows']=[old[r['id']] for r in x['cases'] if r['id'] in old];_write(ACTUAL,plus)
                print('TT475 real alternative',row['id'],row['case']['classification'],[(r['actual']['reward'],r['changed']) for r in row['branches']],flush=True)


if __name__=='__main__':
    cl=ArgumentParser(description=__doc__);cl.add_argument('step',choices=('seal','practice','collect'));cl.add_argument('--cores',type=int,nargs='+',default=[1,4]);a=cl.parse_args()
    if a.step=='seal':seal()
    elif a.step=='practice':practice(a.cores)
    else:collect(a.cores)
