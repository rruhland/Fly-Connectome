"""Carry a causal optical/encoder action-effect learner through a new real series."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from multiprocessing import Value
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt432_multireturn_feedback as t, tt433_local_seed_learning as local
from . import tt429_effect_feedback as earlier, tt405_physical_batch as pool
from . import tt416_optical_departure as optics, tt431_reward_feedback as start
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt435_sequential_effects')
PLAN=ROOT/'protocol.json';ARCHIVE=ROOT/'prior-effects.json.gz'
SEED=4351203
N={'course':16,'held':12}
ROLES=('carried','cold','frozen')
W0=np.zeros(t.SHAPE)
DEPTH=np.array([.72,1.,.86])
B=np.zeros((5,*t.SHAPE))
for j in range(5):B[j,:3,j]=DEPTH
SHORT=152
C,G,MP=t.C,t.G,t.MP
WARM=tuple(start.ROOT/f'generation-{i}.json.gz' for i in range(1,start.GENS+1))
BODY=earlier.ROOT/'pulse-effects.json.gz'


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('TT435 physical assignment or action prior changed')
        return p
    ref=C.mixed.h.old.base.low.pool;raw=ref.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=ref.reference.candidate_pool()
    for f in G.manifests(before=435):
        for z in G.fresh.records(_read(f)):
            j=z.get('id',z.get('release'))
            if isinstance(j,int):deny.add(j)
            seeds.update(z[k] for k in ('seed','reply_seed') if isinstance(z.get(k),int))
    # TT437 reserves an old plan but not fresh allocations; exclude all of it explicitly.
    more=Path('artifacts/tt433_local_seed_learning/normal-plan.json')
    deny.update(c['id'] for c in _read(more)['assessment'])
    def sha(j):return digest_json({k:v for k,v in ref.rotate(raw[j]).items() if k!='id'})
    other={sha(j) for j in deny if j in raw};a=[]
    for j in sorted(ref.eligible(raw,deny,bounds)):
        if j%16!=10 or sha(j) in other:continue
        other.add(sha(j));a.append(j)
    rng=np.random.default_rng(SEED)
    def rs():
        while (x:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(x);return x
    options=[dict(ref.card(j,'full',i,rs()),opening='random',profile='reach',reply_seed=rs())
             for i,j in enumerate(rng.permutation(a).tolist()[:112])]
    options.sort(key=lambda s:C.central_draw(s,0)[0])
    decks={k:[] for k in N}
    for group in np.array_split(np.arange(len(options)),4):
        ix=rng.permutation(group);decks['course'] += [options[i] for i in ix[:4]]
        decks['held'] += [options[i] for i in ix[4:7]]
    for k,d in list(decks.items()):
        rng.shuffle(d);cs=[dict(q,index=i) for i,q in enumerate(d)]
        decks[k]=dict(assessment=cs,shots={str(q['id']):ref.rotate(raw[q['id']]) for q in cs},cap=G.CAP)
    ROOT.mkdir(exist_ok=True,parents=True)
    for k,d in decks.items():_write(ROOT/f'{k}-plan.json',d)
    pins=[Path(__file__),Path(local.__file__),Path(start.__file__),Path(earlier.__file__),start.source.ARCHIVE,
          start.source.BASE,more,C.core.ATLAS,C.MODEL,G.FEEDS,G.COURSE.OPTIC,BODY,*WARM]
    doc=dict(schema='tt435-sequential-native-feedback-effects',seed=SEED,decks=decks,
             pins={str(q):_hash(q) for q in pins},
             roles='One same TT411 fallback actor and one causal direct residual not a cached stroke. Carry real prior TT431 signed '
                   'native deliberation-free map effects and TT429 encoder pulses vs empty vs frozen, then play same 16 newly measured '
                   'compact starts in order. Each learner trains on its own actually reached camera/encoder states; baseline does '
                   'not update. Compare cumulative and per-block acquisition.',
             exploration='At up to two genuinely reached optical approaches per game, restore the exact pre-action native state '
                         'in training-only forks, execute one balanced signed axis around the contemporaneous attained policy and '
                         'keep both outcomes. Never save a miss as a paid effect. Untouched misses and unavailable outbound observations '
                         'still teach actually attained encoder changes. Preserve all native full points and no-feeds.',
             evaluation='After 16 sequential whole games per role, play fresh second 12 completely preassigned measured starts with '
                        'updates off in all three roles. No retuning after any held score. Record typical scores, next far answers, '
                        'outcome dynamics after matched openings, actual command changes and real total/probe acquisition cost.')
    _write(PLAN,doc);print('TT435 sealed',{k:[r['id'] for r in d['assessment']] for k,d in decks.items()},flush=True)
    return doc


def public_key(x,q,f,previous):
    return local.key(x,q,f,previous)


def body_key(home,q,f,previous):
    v=np.zeros(6) if previous is None else (q-previous)/MP.DT
    return earlier.state_key(home,q,v,f)


def measured(optical):
    x=optical['crossings'][1]; clock=optical['clock']
    return [None if x is None else float(x[2]),
            None if x is None or clock is None or x[0]<=clock else float((x[0]-clock)*MP.DT),
            optical['observed_forward_m']]


def effect(x,dw,a,b):
    return dict(key=list(x),dw=np.asarray(dw).reshape(-1).tolist(),
                plus=dict(paid=a['paid'],answer=a['answer'],departure=measured(a['optical'])),
                minus=dict(paid=b['paid'],answer=b['answer'],departure=measured(b['optical'])))


def initial():
    p=seal()
    if ARCHIVE.exists():
        a=_read(ARCHIVE)
        if a['protocol']!=_hash(PLAN):raise ValueError('Wrong original signed experience')
        return a
    src=_read(start.source.ARCHIVE);r=[];b=[]
    for file in WARM:
        d=_read(file)
        for i,cur in enumerate(d['roster']):
            t0=cur['tick'];memo=src['rows'][cur['index']]['tt386']['sensor'];_,x,q,f,*_=memo[t0]
            k=public_key(x,q,f,memo[t0-1][2]);h=cur['input_sha256']
            for j in (1,3,5,7):
                a,c=(d['physical'][j+s][i] for s in (0,1));w=np.asarray(d['weights'][j])-d['weights'][j+1]
                if a['arrival']!=h or c['arrival']!=h:raise ValueError('Archive contrasts are not same physical incoming')
                if a['censored'] or c['censored']:continue
                x0=dict(a,optical=a['outgoing_optical']);x1=dict(c,optical=c['outgoing_optical'])
                r.append(dict(**effect(k,.5*w,x0,x1),provenance=dict(release=cur['id'],leg=cur['leg'],source=file.name,contrast=j)))
    for i in _read(BODY)['cases']:
        for item in i['history']:
            a,c=item['pair'];du=.5*(np.asarray(a['issued_mean'])-c['issued_mean'])
            dy=.5*(np.asarray(a['endpoint'])[:5]-c['endpoint'][:5])
            b.append(dict(key=item['key'],du=du.tolist(),dq=dy.tolist(),release=i['id']))
    a=dict(protocol=_hash(PLAN),outcome=r,body=b)
    _write(ARCHIVE,a)
    print('TT435 actual available prior',len(r),sum(e['plus']['departure'][0] is not None and e['minus']['departure'][0] is not None for e in r),
          len(b),flush=True)
    return a


class Effect:
    """Local ridge slopes from physically randomized differences, not fitted motor labels."""
    def __init__(self,history,body):
        self.k=np.asarray([r['key'] for r in history]);self.w=np.asarray([r['dw'] for r in history])/.22
        self.pay=np.asarray([[(r[key]['paid']+.7*r[key]['answer']) for key in ('plus','minus')] for r in history],float)
        self.o=np.asarray([[r[key]['departure']
                            for key in ('plus','minus')] for r in history],float)
        self.bk=np.asarray([r['key'] for r in body]);self.du=np.asarray([r['du'] for r in body]);self.dy=np.asarray([r['dq'] for r in body])
        self.eye=np.eye(40);self.map=B.reshape(5,40)/.22

    def act(self,k,q,base=None,rails=None):
        if not len(self.k):return np.zeros(5),dict(support=0.,optical=0.,learned_body=False)
        d=np.linalg.norm(self.k-k,axis=1);l=np.exp(-.26*d*d)
        n=float(l.sum())
        dy=.5*(self.pay[:,0]-self.pay[:,1])
        fit=np.linalg.solve(self.w.T@(l[:,None]*self.w)+.95*self.eye,self.w.T@(l*dy))
        optical=0.
        for j,(m,signed,amp) in enumerate(((.20,1.,.14),(.12,-1.,.035),(.75,1.,.06))):
            z=self.o[:,:,j];mask=np.isfinite(z)
            pair=mask.all(1);p=l[:,None]*mask*(self.pay>=1.69)
            if j==0:optical=float(np.sum(l[pair]))
            if np.sum(l[pair])<.10 or p.sum()<.20:continue
            center=float(np.sum(p*np.nan_to_num(z))/p.sum())
            got=np.clip(signed*(z[pair]-center)/m,-1.0,.22)
            diff=.5*(got[:,0]-got[:,1]);u=self.w[pair];f=l[pair]
            fit+=amp*np.linalg.solve(u.T@(f[:,None]*u)+.95*self.eye,u.T@(f*diff))
        f=self.map@fit; regular=np.eye(5);aware=False
        if len(self.bk):
            w=np.exp(-.2*np.sum((self.bk-q)**2,axis=1))
            a=np.linalg.solve(self.du.T@(w[:,None]*self.du)+.025*np.eye(5),self.du.T@(w[:,None]*self.dy))
            regular+=.22*(a@a.T)/(.045**2);aware=float(w.sum())>.10
        trust=1.-np.exp(-n/3.5)
        step=np.clip(.73*trust*np.linalg.solve(regular,f),-.64,.64)
        if base is not None:
            lo,hi=rails
            authority=np.where(step>=0.,hi-base,base-lo)
            # At the current observed body/reference, do not plan a correction
            # directed through an already occupied rail. Only present motor
            # arithmetic is used, never a speculative rollout.
            step=np.sign(step)*np.minimum(abs(step),np.clip(authority/.76,0.,.64))
        if np.linalg.norm(step)<.028:step[:]=0.
        return step,dict(support=n,optical=optical,learned_body=aware)


class Actor(start.Feedback):
    def __init__(self,model):
        self.effect=model
        super().__init__()
    def begin(self):
        super().begin();self.plans=[];self.chosen=np.zeros(5)
    def command(self,x,q,ref,stride,lo,hi):
        if not self.latched and start.can_latch(x):
            k=public_key(x,q,ref,self.prev_q);s=body_key(self.home,q,ref,self.prev_q)
            fixed=self.b.command(x,q,ref,stride,lo,hi)
            rails=(np.maximum(-.8,(lo[:5]-ref[:5])/stride[:5]),np.minimum(.8,(hi[:5]-ref[:5])/stride[:5]))
            if self.effect is None:val,d=np.zeros(5),dict(support=0.,optical=0.,learned_body=False)
            else:val,d=self.effect.act(k,s,fixed[0][:5],rails)
            self.chosen=val;self.w=np.tensordot(val,B,axes=1)
            self.plans.append(dict(clock=self.t+1,key=k.tolist(),body=s.tolist(),amplitude=val.tolist(),
                                  support=d,camera=x.tolist(),q=q.tolist(),body_lag=(ref-q).tolist(),
                                  ordinary_requested=fixed[0][:5].tolist(),rails=[g.tolist() for g in rails]))
            with patch.object(self.b,'command',lambda *_a,**_k:fixed):
                return super().command(x,q,ref,stride,lo,hi)
        return super().command(x,q,ref,stride,lo,hi)


def snapshot(a,eye,rig,actor,clock,x,q,f,leg,op,servo,bstate,prev):
    p=dict(t=clock,x=x.copy(),q=q.copy(),ref=f.copy(),leg=leg,far=op,serve=servo,
           prior=dict(bstate,t=clock,q_previous=prev),cue=actor.plans[-1],index=clock)
    return pool.Snapshot(a,eye,rig,p)


def actual_game(world,card,shot,model,collect):
    a,res,old,_,_=world;cam,rig,stride,lo,hi=res;p=Actor(model)
    a.launch(shot,card=card);a.partner.reset(seed=card['seed'])
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,G.COURSE.OPTIC)
    r=p.home.copy();u=[];poses=[];near=[];state=[0,0,0,False];saves={};begin=process_time()
    for i in range(a.max_steps):
        q=a.joints.copy();x=MP.observed(eye,i,cam.capture() if i%2==0 else None,q)
        prior=local.physical_state(p);prev=p.prev_q;n=len(p.plans)
        y,_,_=p.command(x,q,r,stride,lo,hi)
        j=state[1]
        if collect and len(saves)<2 and j not in saves and n!=len(p.plans) and p.active>.40:
            saves[j]=snapshot(a,eye,rig,p,i,x,q,r,j,state[2],state[0],prior,prev)
        u.append(y.tolist())
        z=a.exchange(y,MP.FAR_COMMAND);r=np.clip(r+y*stride,lo,hi);local.next_flags(z,state)
        if state[3] or z[2] or z[3]:break
    audit=MP.audit(a.events,opening_side=1);P=a.point_placements();d={v['leg']:v for v in P['delivered']}
    if not state[3] or audit['learner']!=state[1] or audit['opponent']!=state[2]:
        raise ValueError('Expected a native complete point with original score')
    accepted={}
    for j,b in saves.items():
        if j in d:
            b.packet['fingerprint']=C.mixed.h.arrival(a.events,d[j]);accepted[j]=b
    fail=Counter()
    for i,v in enumerate(P['requested']):
        if v['leg'] in d:continue
        final=P['requested'][i+1]['time_s'] if i+1<len(P['requested']) else float('inf')
        yes=any(e['kind']=='legal_return' and e['side']==1 and v['time_s']<=e['time']<final for e in a.events)
        fail['eligible' if yes else 'no_feed']+=1
    ans=dict(id=card['id'],own=audit['learner'],far=audit['opponent'],paid_power=sum(v['near_landed'] and j+1 in d for j,v in d.items()),
             opening=C.mixed.h.arrival(a.events,d[0]) if 0 in d else None,opening_paid=bool(0 in d and d[0]['near_landed']),
             opening_answer=bool(0 in d and d[0]['near_landed'] and 1 in d),far_fail=dict(fail),
             decisions=p.plans,actual_changed_ticks=len(p.delta),max_abs_du=max(p.delta,default=0.),
             actual_point_s=a.data.time,physical_cpu_s=process_time()-begin,
             actions=u,events=a.events,placements=P,usable_exact_cues=list(accepted))
    return ans,accepted


def probe(world, snap, amplitude):
    a,res,p,_,_=world;cam,rig,stride,lo,hi=res;eye,s=snap.restore(a,rig);r=s['ref'].copy()
    p.w=np.tensordot(amplitude,B,axes=1);p.restore(s['prior'])
    tr=[s['serve'],s['leg'],s['far'],False]
    j=s['leg'];u=[];xy=[];q3=None;start0=len(a.events);stop='censored'
    for i in range(s['t'],s['t']+SHORT):
        if i==s['t']:q,x=s['q'],s['x']
        else:q=a.joints.copy();x=MP.observed(eye,i,cam.capture() if i%2==0 else None,q)
        if i%2==0:xy.append((i,None if x is None else x[:3].tolist()))
        y,_,_=p.command(x,q,r,stride,lo,hi);u.append(y.tolist())
        z=a.exchange(y,MP.FAR_COMMAND);r=np.clip(r+y*stride,lo,hi);local.next_flags(z,tr)
        if i==s['t']+2:q3=a.joints.copy()
        if tr[3]:stop='point';break
        if tr[1]>j and tr[2]>j+1:stop='answered';break
        if z[2] or z[3]:break
    d={v['leg']:v for v in a.point_placements()['delivered']};o=d.get(j)
    h=C.mixed.h.arrival(a.events,o) if o else None
    if h!=s['fingerprint']:raise ValueError('A signed probe did not preserve its actual camera/ball receipt')
    xy=optics.describe(xy,s['t'])
    return dict(paid=bool(o['near_landed']),answer=bool(o['near_landed'] and j+1 in d),untouched=o['near_contact'] is None,
                clock=s['t'],fingerprint=h,optical=xy,stop=stop,q3=None if q3 is None else q3.tolist(),
                u3=np.mean(np.asarray(u[:3])[:,:5],axis=0).tolist() if len(u)>=3 else None,
                amplitude=np.asarray(amplitude).tolist(),actions=u,native=a.events[start0:])


def experiments(world,c,branches):
    a=[];body=[];raw=[]
    for j,snap in branches.items():
        axis=(c['index']+3*j)%5;s=snap.packet;mid=np.asarray(s['cue']['amplitude'])
        dp=.47*np.eye(5)[axis]
        begin=process_time();p,m=(probe(world,snap,np.clip(mid+sgn*dp,-.95,.95)) for sgn in (1,-1))
        dW=np.tensordot(.5*(np.asarray(p['amplitude'])-m['amplitude']),B,axes=1)
        if p['q3'] is not None and m['q3'] is not None:
            body.append(dict(key=s['cue']['body'],du=(.5*(np.asarray(p['u3'])-m['u3'])).tolist(),
                             dq=(.5*(np.asarray(p['q3'])-m['q3'])).tolist(),release=c['id'],leg=j,
                             untouched=bool(p['untouched'] or m['untouched'])))
        if p['stop']!='censored' and m['stop']!='censored':
            a.append(dict(**effect(s['cue']['key'],dW,p,m),provenance=dict(release=c['id'],leg=j,source='new actual signed pair')))
        raw.append(dict(leg=j,axis=axis,plus=p,minus=m,probe_cpu_s=process_time()-begin))
    return a,body,raw


def session(role,stage,core):
    p=seal();d=p['decks'][stage];f=ROOT/f'{stage}-{role}.json.gz';pin=_hash(PLAN)
    train=stage=='course' and role!='frozen'
    prior=initial() if role=='carried' else dict(outcome=[],body=[])
    carry=list(prior['outcome']);body=list(prior['body'])
    if stage=='held' and role!='frozen':
        q=_read(ROOT/f'course-{role}.json.gz')
        if len(q['rows'])!=N['course']:raise ValueError('Cannot examine before completing actual course')
        for k in q['rows']:carry.extend(k['new']['outcome']);body.extend(k['new']['body'])
    out=_read(f) if f.exists() else dict(protocol=pin,role=role,stage=stage,rows=[])
    if out['protocol']!=pin or [v['id'] for v in out['rows']]!=[c['id'] for c in d['assessment'][:len(out['rows'])]]:
        raise ValueError('Changed policy chronology on resume')
    for k in out['rows']:
        carry.extend(k['new']['outcome']);body.extend(k['new']['body'])
    t.world_init([core],Value('i',0));world=t.WORLD
    for c in d['assessment'][len(out['rows']):]:
        model=Effect(carry,body) if role!='frozen' else None
        shot=d['shots'][str(c['id'])];r,ss=actual_game(world,c,shot,model,train)
        pc,bc=len(carry),len(body)
        e,b,v=experiments(world,c,ss) if train else ([],[],[])
        carry.extend(e);body.extend(b)
        r['before']=dict(outcome=pc,body=bc);r['after']=dict(outcome=len(carry),body=len(body))
        r['new']=dict(outcome=e,body=b,actual_signed_probes=v)
        out['rows'].append(r);_write(f,out)
        print('TT435',stage,role,c['index']+1,c['id'],r['own'],r['far'],r['paid_power'],
              'cmd',r['actual_changed_ticks'],'new',len(e),len(b),flush=True)
    return out


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','prior','course','held'))
    a.add_argument('--role',choices=ROLES);a.add_argument('--core',type=int,default=2);q=a.parse_args()
    if q.stage=='seal':seal()
    elif q.stage=='prior':initial()
    else:session(q.role,q.stage,q.core)
