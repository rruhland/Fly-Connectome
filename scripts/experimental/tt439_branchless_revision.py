"""Learn from one live selected action and its eventual public outcome, without replay."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import (tt437_terminal_learning as old, tt416_optical_departure as optics,
               tt433_local_seed_learning as local)
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt439_branchless_revision')
PLAN=ROOT/'protocol.json'
PRIOR=ROOT/'carried-examples.json'
C,G,MP=old.course.C,old.course.G,old.course.MP
BASE=old.SEED_MAP
PAST=old.ROOT/'practice.json'
PAST_MODEL=old.ROOT/'model.json'
PAST_TAPE=old.ROOT/'learned-2.json.gz'
SOURCE=old.course.old.source.ARCHIVE
SEED=4391203
N={'practice':20,'held':12}
ROLES={'practice':('frozen','warm','cold'),'held':('frozen','prior','warm','cold')}
NAMES=('baseline','yaw+','yaw-','elbow+','elbow-','wrist-flex+','wrist-flex-')
MENU=np.vstack((np.zeros(5),*[s*.42*np.eye(5)[j] for j in (0,2,3) for s in (1.,-1.)]))
SIG_OPT=.90
SIG_BODY=.70
PRIOR_MASS=1.9
LOCAL_MIN=.70
CHANCE_LIMIT=1.22


def draw(card,leg):
    demand=np.array(C.central_draw(card,leg))
    demand[0]*=.18/.13
    return tuple(demand)


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=c for f,c in p['pins'].items()):raise ValueError('A frozen TT439 source changed')
        return p
    pool=C.mixed.h.old.base.low.pool; raw=pool.measured_launches(G.FEEDS)
    _,_,seen,deny,bounds,_=pool.reference.candidate_pool()
    manifests=set(G.manifests(before=439))
    manifests.update(q for d in ('tt435_sequential_effects','tt437_terminal_learning','tt433_local_seed_learning')
                     for pattern in ('*plan.json','protocol.json','*/protocol.json') for q in (Path('artifacts')/d).glob(pattern))
    for f in manifests:
        for r in G.fresh.records(_read(f)):
            j=r.get('id',r.get('release'))
            if isinstance(j,int):deny.add(j)
            seen.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    def ft(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    fprints={ft(i) for i in deny if i in raw}; eligible=[]
    for i in sorted(pool.eligible(raw,deny,bounds)):
        if i%16!=12 or ft(i) in fprints:continue
        fprints.add(ft(i));eligible.append(i)
    rng=np.random.default_rng(SEED);rng.shuffle(eligible)
    def rs():
        while (x:=int(rng.integers(1,2**30))) in seen:continue
        seen.add(x);return x
    decks={}
    for j,(stage,n) in enumerate(N.items()):
        ids=eligible[j*100:(j+1)*100]
        cards=[dict(pool.card(v,'full',i,rs()),opening='random',profile='reach',reply_seed=rs()) for i,v in enumerate(ids)]
        cards.sort(key=lambda q:draw(q,0)[0]);parts=np.array_split(np.arange(len(cards)),4)
        keep=[cards[int(i)] for a in parts for i in rng.choice(a,n//4,replace=False)]
        rng.shuffle(keep);keep=[dict(z,index=i) for i,z in enumerate(keep)]
        decks[stage]=dict(assessment=keep,shots={str(v['id']):pool.rotate(raw[v['id']]) for v in keep},cap=G.CAP)
    ROOT.mkdir(parents=True,exist_ok=True)
    for s,z in decks.items():_write(ROOT/f'{s}-plan.json',z)
    files=(Path(__file__),Path(old.__file__),Path(local.__file__),Path(optics.__file__),Path(old.course.old.__file__),
           BASE,PAST,PAST_MODEL,PAST_TAPE,SOURCE,G.COURSE.OPTIC,G.FEEDS,C.core.ATLAS,
           *(ROOT/f'{s}-plan.json' for s in N))
    p=dict(schema='tt439-one-actuation-per-receipt-causal-credit', seed=SEED, pins={str(f):_hash(f) for f in files},
           decks=decks, roles={k:list(v) for k,v in ROLES.items()}, menu=dict(zip(NAMES,MENU.tolist(),strict=True)),
           law='Original TT399 stochastic central powered law with independent x requests expanded from ±.13 to ±.18 m. '
               'Same measured openings, body, cameras and original physically powered solver in every arm. No substitutions.',
           prior='Three previously acquired TT437 late touched receipts on one historical release supply weak factual action '
                 'observations for this exact menu. Include known probe faults, not just the two negative-yaw paid examples. '
                 'Local optical/body compatibility and at most 1.9 effective prior trials per action; no previous receipt reissued.',
           control='Play every assigned whole point to native end using one fresh direct bounded command each tick. '
                   'At the first supported public incoming decision, commit one motor direction through that receive. '
                   'Warm, cold and prior-only share the choice architecture; frozen is unchanged G5. Unsupported/other phases '
                   'return to G5. No terminal-outcome selection, rewinds, retries, teach rollouts, future commands or backpropagation.',
           revision='Only public delayed official own return and next legal far score or natural referee ending closes a pending '
                    'trial. No unreceived action becomes a negative. True reward dominates the optional masked optical '
                    'crossing time/height and visible short travel. Retain real zero and visible nonturn observations separately '
                    'from achieved movement. The no-contact category comes from a post-game audit alone.',
           comparison='Warm/cold sequential updates and frozen G5 on all 20 newly enrolled practice games. Freeze both '
                      'learned endpoints unchanged for all 12 further independent paired points, strictly nonexploring, '
                      'against both G5 and the original archive prior only. Keep no-feeds and all short/long points. '
                      'Receipt-exact new paid openings vs independently played G5 are distinct from first enacted powered probe.')
    _write(PLAN,p);print('TT439 sealed',[(s,[x['id'] for x in d['assessment']]) for s,d in decks.items()],flush=True)
    return p


def flight_value(flight):
    if flight is None or flight['status']!='observed_outward':return None
    p=flight['crossings'][1]
    if p is None:return float(.40*np.clip((flight['observed_forward_m'] or 0.)/.86,0.,1.))
    delay=p[0]-flight['clock']
    return float(np.clip(.55+.24*np.clip((p[2]-.91)/.28,0.,1.)+.21*np.clip((14.-delay)/11.,0.,1.),0.,1.))


def examples():
    if PRIOR.exists():
        d=_read(PRIOR)
        if d['protocol']!=_hash(PLAN):raise ValueError('Old action evidence belongs to a different protocol')
        return d
    p=seal();d=_read(PAST);m=_read(PAST_MODEL);later=_read(PAST_TAPE)
    out=[]
    for i,z in enumerate(d['history']):
        if i<len(m['lessons']):k=m['lessons'][i]['key']
        else:k=next(o['key'] for o in later['observations'] if o['tick']==z['cue_tick'])
        for j,a in enumerate(MENU):
            branches=[w for w in z['trials'] if np.allclose(w['delta'],a,rtol=0.,atol=1e-10)]
            if not branches:raise ValueError('Missing real old signed practice coverage')
            u=branches[0]; x=u['outward']; powered,paid,*_=u['value']
            out.append(dict(key=k,option=j,legal=bool(paid),powered=bool(powered),flight=flight_value(x),
                            source_leg=z['leg'],actual_probe=True))
    past=dict(protocol=_hash(PLAN),seed_release=m['source'],cases=out)
    _write(PRIOR,past);return past


def kernel(keys,key):
    x=np.asarray(keys)-key
    return np.exp(-.5*(np.mean((x[:,:6]/SIG_OPT)**2,axis=1)+np.mean((x[:,6:]/SIG_BODY)**2,axis=1)))


class Ledger:
    def __init__(self,old=(),actual=()):
        self.old=list(old);self.actual=list(actual)
        self.cache=None
    def append(self,q):
        self.actual.append(q);self.cache=None
    def pack(self):
        if self.cache is None:
            rows=self.old+self.actual
            if not rows:return None
            f=np.array([r['flight'] if r['flight'] is not None else np.nan for r in rows])
            self.cache=(np.array([r['key'] for r in rows]),np.array([r['option'] for r in rows],int),
                        np.array([.76*r['legal']+.24*r['powered'] for r in rows]),f)
        return self.cache
    def values(self,key):
        m=len(NAMES); pays=np.full(m,.57); flight=np.full(m,.50)
        n=np.zeros(m); live=np.zeros(m); prior=np.zeros(m)
        a=self.pack()
        if a is None:return pays,flight,n,live,prior
        keys,act,v,f=a;w=kernel(keys,key);  n0=len(self.old)
        for i in range(m):
            k0=np.flatnonzero(act[:n0]==i);k1=np.flatnonzero(act[n0:]==i)+n0
            w0=w[k0];w1=w[k1]
            w0=w0*min(1.,PRIOR_MASS/max(1e-10,w0.sum()))
            prior[i]=w0.sum();live[i]=w1.sum();n[i]=prior[i]+live[i]
            incr=np.r_[w0,w1]; ids=np.r_[k0,k1]
            pays[i]=(.57*1.15+incr@v[ids])/(1.15+n[i])
            mask=np.isfinite(f[ids])
            flight[i]=(.55+incr[mask]@f[ids][mask])/(1.1+incr[mask].sum())
        return pays,flight,n,live,prior
    def choose(self,key,available,rng,explore):
        quality,visible,n,live,prior=self.values(key);value=quality+.09*(visible-.50)
        acceptable=available & (n>=LOCAL_MIN) & (value>value[0]+.058)
        best=0 if not np.any(acceptable[1:]) else int(np.argmax(np.where(acceptable,value,-np.inf)))
        # Generic shared safeguard, not a history label: retain a well-supported good
        # neutral stroke more often, explore after actual observed local disappointment.
        chance=.30 if n[0]<.70 else .49 if quality[0]<.44 else .17 if quality[0]>.71 else .32
        selected=best;try_new=False
        if explore and rng.random()<chance:
            a=np.flatnonzero(available & (np.arange(len(NAMES))!=best))
            if len(a):
                info=value[a]+.245/np.sqrt(1.+n[a])-.018*np.sqrt(live[a])
                g=np.exp((info-info.max())/.145);g/=g.sum()
                selected=int(rng.choice(a,p=g));try_new=True
        return selected,dict(explore=try_new,opportunity_chance=chance,values=value.tolist(),local_counts=n.tolist(),
                             observed_live=live.tolist(),archive_mass=prior.tolist(),supported_choice=best)


class Credit:
    """Event association with relative, public referee counts, not native contact or target."""
    def __init__(self,ledger,updates):
        self.learner=ledger;self.updates=updates;self.far=0;self.last_paid=0;self.pending={};self.finished=[]
        self.last_attempt=0;self.max_outcome_tick=-1
    def next_index(self):
        return max(1,self.far+int(self.far<=self.last_paid))
    def open(self,t,key,act,details):
        f=self.next_index()
        if f<=self.last_attempt:return False
        self.last_attempt=f
        self.pending[f]=dict(cue=t,key=key.tolist(),option=int(act),decision=details,legal=False,
                             public_index=f,first_changed=None,peak_actual_change=0.,optical=[])
        return True
    def observe(self,t,x,delta=None,index=None):
        for z in self.pending.values():
            if t-z['cue']<=65:z['optical'].append((t,None if x is None else np.asarray(x[:3]).copy()))
        if delta is not None and index in self.pending:
            z=self.pending[index]
            z['peak_actual_change']=max(z['peak_actual_change'],float(delta))
            if delta>1e-8 and z['first_changed'] is None:z['first_changed']=t
    def event(self,t,side):
        if side==-1:
            self.far+=1
            for f in list(self.pending):
                if f<self.far:self.close(t,f,bool(self.pending[f]['legal']))
        elif side==1 and self.far>0:
            self.last_paid=self.far
            if self.far in self.pending:self.pending[self.far]['legal']=True
    def close(self,t,f,answered):
        x=self.pending.pop(f);received=f<=self.far
        h=optics.describe(x.pop('optical'),x['cue'])
        x.update(credited=received,reward_tick=t,powered=bool(answered and x['legal']),
                 optical=h,flight=flight_value(h))
        self.finished.append(x)
        if received and self.updates:self.learner.append(dict(key=x['key'],option=x['option'],legal=x['legal'],
                                                              powered=x['powered'],flight=x['flight']))
    def end(self,t):
        for f in list(self.pending):self.close(t,f,False)


@contextmanager
def world():
    ready=_read(SOURCE)['ready']
    with (C.speed.enabled(),patch.object(C.core,'draw',draw),MP.centered(ready),closing(C.core.arena()) as sim):
        res=MP.resources(sim)
        with closing(res[0]):yield sim,res


def point(env,card,shot,ledger,role,stage,index):
    a,res=env;cam,rig,stride,lo,hi=res
    a.launch(shot,card=card);a.partner.reset(seed=card['seed'])
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,G.COURSE.OPTIC)
    weights=np.asarray(_read(BASE)['weights']).reshape(old.course.SHAPE)
    actor=old.course.old.Feedback(weights.copy());shadow=old.course.old.Feedback(weights.copy())
    ref=actor.home.copy();memory=Credit(ledger,stage=='practice' and role in ('warm','cold'))
    explore=stage=='practice' and role in ('warm','cold');rng=np.random.default_rng([SEED,index,int(stage=='held')])
    action=[]; public=[]; active=None;started=process_time()
    for t in range(a.max_steps):
        q=a.joints.copy();x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
        if not actor.latched and old.course.old.can_latch(x):
            actor.w=weights.copy();active=None
            current=memory.next_index()
            if current in memory.pending:
                # Brief optical re-entry may relatch the low-level field but never
                # chooses a different action for this same already enacted receipt.
                actor.w[:3]+=MENU[memory.pending[current]['option']];active=current
            elif old.course.old.family(x)>.40:
                k=local.key(x,q,ref,actor.prev_q)
                available=np.all(np.where(MENU>0,(hi-ref)[:5],np.where(MENU<0,(ref-lo)[:5],.1))>.012,axis=1)
                if role=='frozen':j,meta=0,dict(explore=False,archived_frozen_base=True)
                else:j,meta=ledger.choose(k,available,rng,explore)
                if memory.open(t,k,j,meta):
                    actor.w[:3]+=MENU[j];active=memory.last_attempt
        u,_,_=actor.command(x,q,ref,stride,lo,hi)
        u0,_,_=shadow.command(x,q,ref,stride,lo,hi)
        # Shadow is a same-state instantaneous reference receipt only, never actuated
        # or consulted by the chooser, and it performs no simulated physics.
        memory.observe(t,x,float(np.max(np.abs(u-u0))),active)
        action.append(u.tolist());public.append((t,None if x is None else x.tolist(),q.tolist(),ref.tolist()))
        step=a.exchange(u,MP.FAR_COMMAND);ref=np.clip(ref+u*stride,lo,hi)
        for e in step[-1]['events']:
            if e['kind']=='legal_return':memory.event(t,int(e['side']))
        if step[2] or step[3]:break
    memory.end(t)
    e=a.events; p=a.point_placements(); take={z['leg']+1:z for z in p['delivered']}
    tally=Counter()
    for z in memory.finished:
        j=z['public_index'];r=take.get(j)
        if bool(r)!=z['credited'] or r and (bool(r['near_landed'])!=z['legal']
                or bool(r['near_landed'] and j+1 in take)!=z['powered']):
            raise ValueError(f"Public temporal credit mismatch {card['id']}/{j}/{t}")
        z['postgame_native_contact']=bool(r and r['near_contact'])
        z['postgame_input_sha256']=C.mixed.h.arrival(e,r) if r else None
        if z['credited']:
            tally['credited']+=1;tally['changed']+=z['peak_actual_change']>.01
            tally['turned_visible']+=z['optical']['status']=='observed_outward'
            tally['unpaid_noncontact']+=bool(not z['legal'] and not z['postgame_native_contact'])
            tally['unpaid_touched']+=bool(not z['legal'] and z['postgame_native_contact'])
    if any(q['target']!=list(draw(card,q['leg'])) for q in p['requested']):
        raise ValueError('Opponent law altered or feed substituted')
    scores=MP.audit(e,opening_side=1)
    term=next((v['kind'] for v in reversed(e) if v['kind'] in ('point','timeout','let')),None)
    if term is None or int(scores['opponent'])!=len(take) or int(scores['learner'])!=sum(bool(k['near_landed']) for k in take.values()):
        raise ValueError(f"Not a complete physical point {card['id']}")
    return dict(id=card['id'],role=role,stage=stage,score=scores,terminal=term,actions=action,public=public,
                events=e,placements=p,chosen=memory.finished,trace_counts=dict(tally),cpu_s=process_time()-started)


def path(stage,role):return ROOT/f'{stage}-{role}.json.gz'


def restored(stage,role):
    p=seal(); prior=examples()['cases'] if role in ('prior','warm') else []
    history=[]
    if role in ('warm','cold'):
        s=path('practice',role)
        if s.exists():
            d=_read(s)
            if d['plan']!=_hash(PLAN):raise ValueError('Changed actual training assignment')
            if stage=='held' and len(d['rows'])!=N['practice']:raise ValueError('Incomplete online training')
            for r in d['rows']:
                for z in r['chosen']:
                    if z['credited']:history.append({k:z[k] for k in ('key','option','legal','powered','flight')})
        elif stage=='held':raise ValueError('No real acquired memory')
    return Ledger(prior,history)


def run(stage,role):
    p=seal();d=p['decks'][stage]; f=path(stage,role)
    old=_read(f) if f.exists() else dict(plan=_hash(PLAN),stage=stage,role=role,rows=[])
    if old['plan']!=_hash(PLAN) or [r['id'] for r in old['rows']]!=[c['id'] for c in d['assessment'][:len(old['rows'])]]:
        raise ValueError('Cannot resume a different independently randomized stream')
    if len(old['rows'])==N[stage]:return old
    board=restored(stage,role)
    with world() as w:
        for j,c in enumerate(d['assessment'][len(old['rows']):],start=len(old['rows'])):
            x=point(w,c,d['shots'][str(c['id'])],board,role,stage,j)
            old['rows'].append(x);_write(f,old)
            print('TT439',stage,role,j+1,c['id'],x['score']['learner'],x['score']['opponent'],
                  [(z['option'],z['legal'],z['powered']) for z in x['chosen'] if z['credited']],flush=True)
    return old


def complete():
    seal();examples()
    for s,roles in ROLES.items():
        for r in roles:run(s,r)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','all','practice','held'))
    a.add_argument('--role',choices=('frozen','warm','cold','prior'),default='warm')
    opt=a.parse_args()
    if opt.stage=='all':complete()
    elif opt.stage=='seal':seal();examples()
    elif opt.role in ROLES[opt.stage]:run(opt.stage,opt.role)
    else:raise ValueError('Unavailable role for stage')
