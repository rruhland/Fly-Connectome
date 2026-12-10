"""Train continuous event-timed joint feedback from real received rewards."""
import argparse
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt537_dense_streaks as dense
from . import tt511_departure_action as actuator, tt462_streak_match as match
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt540_innovation_actor')
PLAN=ROOT/'protocol.json'
MODEL=ROOT/'model.json'
S=dense
C=S.C; M=S.M; MP=S.MP
SEED=5401219; RESIDUE=7
TRAIN=12; HELD=8; RESERVE=36
OPTIONS=np.array([[0.,0.],[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
RATE=.22; RESPONSE=8; D=8


def seal():
    if PLAN.exists():return check()
    if not _read(S.QUOTA)['admit']:raise ValueError('Shutter must pass its sealed optics-only test')
    ROOT.mkdir(exist_ok=True)
    pool,raw=match.measured()
    _,_,seeds,deny,limits,_=pool.reference.candidate_pool()
    g=C.NEAR.source.G; files=set(g.manifests(before=540))
    for z in sorted(ROOT.parent.glob('tt[45][0-9][0-9]_*')):
        if z==ROOT:continue
        for pattern in ('**/protocol.json','*starts.json','*plan.json','*allocation*.json','**/streak-*.json.gz',
                        '**/fresh-*-stock.json.gz'):
            files.update(z.glob(pattern))
    def reserve(d):
        if isinstance(d,dict):
            r=d.get('continuation_ids',[])
            if isinstance(r,list) and len(r)<=256:deny.update(i for i in r if isinstance(i,int))
            for k in ('decks','fresh','held','practice','train','assessment'):
                z=d.get(k)
                if isinstance(z,dict):
                    reserve(z)
                    if k=='decks':
                        for v in z.values():reserve(v)
    for f in sorted(files):
        d=_read(f);reserve(d)
        for q in g.fresh.records(d):
            i=q.get('id',q.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(q[k] for k in ('seed','reply_seed') if isinstance(q.get(k),int))
    rng=np.random.default_rng(SEED)
    h=lambda i:digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    present={h(i) for i in deny if i in raw}
    ids=[]
    for v in rng.permutation(sorted(i for i in pool.eligible(raw,deny,limits) if i%16==RESIDUE)):
        i=int(v);key=h(i)
        if key not in present:
            present.add(key);ids.append(i)
        if len(ids)==TRAIN+HELD+RESERVE:break
    if len(ids)<TRAIN+HELD+10:raise ValueError('Independently measured launches unavailable')
    def seed():
        while (r:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(r);return r
    all_old=_read(S.V.PLAN)['live_pilot']
    old=[dict(card=p['card'],shot=p['shot'],source=c['path']) for c in all_old if c['old_opening_paid']
         for p in [S.V.original(c)]]
    n=TRAIN+HELD
    cards=[dict(pool.card(i,'full',j,seed()),index=j,opening='random',profile='reach',
                exposure=('compact','lateral')[j%2],reply_seed=seed()) for j,i in enumerate(ids[:n])]
    paths=(Path(__file__),Path(S.__file__),S.PLAN,S.QUOTA,S.V.PLAN,C.servo.phase.WEIGHTS,Path(actuator.__file__))
    p=dict(schema='tt540-timestamped-innovation-direct-reward',seed=SEED,raw_residue=RESIDUE,
        assessment=cards,practice_indices=list(range(TRAIN)),assessment_indices=list(range(TRAIN,n)),retention=old,
        shots={str(i):pool.rotate(raw[i]) for i in ids[:n]},
        continuation_ids=ids[n:],
        continuation_decks=dict(practice=ids[n::2],held=ids[n+1::2]),
        fingerprints={str(i):h(i) for i in ids},
        pins={str(f):_hash(f) for f in paths},
        optics='Only TT537 fixed Shutter in all roles. Same resolution, physical camera timing and vision checkpoint. True '
              'accepted exposure timestamp, previous propagation error and current/past encoder packets only. Camera sensor frozen.',
        motor='Current feasible TT503 rates plus two independently controllable calibrated transverse or vertical blade-center '
              'directions preserving the face locally, reevaluated on current encoders. Short causal fading gain from innovation, '
              'never cached future motor commands. A public outward flight re-arms the next eligible receive.',
        training='Sequential chronological complete practice, one real signed control per clock; no rewinds, planned actions or teacher. '
                 'Alternate visual receipts for training and stock followup. For each selected actual camera opportunity draw one of '
                 'zero, ±lateral, ±upward uniformly. One closed-form ridge update after 12 full streams. All paid, missed, unavailable '
                 'and statistically randomized zero decisions retained. No penalty or estimated reward for an absent feed.',
        credit='At actual physical settlement, attach immediate and next actual public legal reward to a genuine delivered current ball. '
               'Near wins score +1, no synthetic followup. Leg joins audited from delivered far contact and official offers but no event '
               'timing passed to actor. Exclude unsettled or overlapped pairs from fit, count separately. Include unmodified actual paid '
               'observations as bounded-output anchors. Fit shared continuous contextual directions; no categorical gate.',
        test='Freeze before fresh eight complete streaks with unchanged, learned, and same fit with rotated settled outcome pairs. '
             'Reuse four old paid natural first points for retention under unchanged and learned. Require actual median improvement, '
             'no extra playable opening faults, and actual changes beyond archive/isolation before considering expansion.')
    _write(PLAN,p);return p


def check():
    p=_read(PLAN)
    if any(_hash(Path(f))!=v for f,v in p['pins'].items()):raise ValueError('Frozen TT540 source changed')
    return p


class Innovation:
    def __init__(self):
        self.last_x=None;self.last_t=-100;self.observed=np.zeros(3);self.qprev=None

    def read(self,t,x,age,q,ref):
        fresh=x is not None and age is not None and abs(age)<=1.e-8
        q=np.asarray(q)
        qdot=np.zeros(5) if self.qprev is None else (q[:5]-self.qprev)*60.
        self.qprev=q[:5].copy()
        gap=t-self.last_t
        valid=fresh and self.last_x is not None and gap<=5 and self.last_x[4]*x[4]>0.
        if fresh:
            if valid:
                dt=gap/60.
                old=self.last_x
                # One ordinary prior-frame ballistic propagation to the current
                # camera timestamp. Not a prediction to a collision or action.
                px=old[:3]+dt*old[3:]+np.array([0.,0.,-4.9*dt*dt])
                vx=old[3:]+np.array([0.,0.,-9.8*dt])
                e=x[:3]-px; dv=x[3:]-vx
                self.observed=np.tanh(np.array([e[0]/.015+dv[0]/.7,
                                              e[2]/.018+dv[2]/1.4,
                                              dv[1]/.9]))
            else:self.observed=np.zeros(3)
            self.last_x=np.asarray(x).copy();self.last_t=t
        gap_feature=np.clip((gap-1.)/3.,0.,1.) if fresh else np.clip((t-self.last_t)/3.,0.,1.)
        lag=np.asarray(ref)[:5]-q[:5]
        # Learned actuator effects use local camera innovation and measured
        # posture/rate, never an anticipated planner phase or a score.
        phi=np.r_[1.,self.observed,np.tanh(qdot[0]/3.0),np.tanh(lag[3]/.16),
                  np.tanh((x[4]+3.4)/1.1) if x is not None else 0.,gap_feature]
        return fresh,valid,phi


def directions(q):
    mapper,_=actuator.body.body()
    _,n,j,j_n=actuator.geometry(mapper,q)
    normal=n*np.sign(n[1])
    up=np.array([0.,0.,1.])-normal*normal[2]
    up/=max(.1,np.linalg.norm(up))
    side=np.cross(normal,up)
    A=np.r_[j/.012, (np.array([side,up])@j_n)/.07]
    B=np.zeros((5,2));B[0,0]=1.;B[2,1]=1.
    K=np.linalg.solve(A.T@A+.06*np.eye(5),A.T@B)
    return K/np.maximum(np.max(np.abs(K),axis=0),.001)


class Player:
    def __init__(self,role,weights,seed):
        self.role=role;self.weights=weights
        self.arm=C.servo.phase.Player('phased')
        self.info=Innovation()
        self.rng=np.random.default_rng(seed)
        self.eligible=True;self.visual=0;self.action=None;self.active=None
        self.windows=[];self.amendments=0;self.changed=0

    def command(self,t,x,age,q,ref,stride,lo,hi):
        fresh,valid,phi=self.info.read(t,x,age,q,ref)
        if x is not None and x[4]>.80 and x[1]>-.28:
            self.eligible=True;self.active=None
        base=self.arm.command(x,q,ref,stride,lo,hi)
        if (self.eligible and fresh and valid and x is not None and x[4]<-1.10
                and -.98<x[1]<-.49):
            self.eligible=False
            self.visual+=1
            choose=self.visual%2==1
            if self.role=='practice':
                a=OPTIONS[self.rng.integers(len(OPTIONS))] if choose else OPTIONS[0]
            elif self.weights is None or not choose:a=OPTIONS[0]
            else:
                a=np.tanh(2.5*(np.asarray(self.weights)@phi))
            self.active=dict(t=t,visual=self.visual,a=a.tolist(),phi=phi.tolist(),
                sampled=bool(choose and self.role=='practice'),actual_changed=0,posture=np.asarray(q).tolist(),
                pos=np.asarray(x).tolist(),ref=np.asarray(ref).tolist(),peak=0.,modifications=[])
            self.windows.append(self.active)
        starting=self.active
        if (starting is None or t-starting['t']>=RESPONSE or x is None or x[4]>.75):
            return base
        a=starting['a']
        if not any(a):return base
        smooth=np.exp(-(t-starting['t'])/5.)*np.exp(-max(0.,float(age or 0.))*11.)
        direction=directions(q)@a
        u=np.asarray(base).copy();u[:5]+=RATE*smooth*direction
        lo_u=np.maximum(-.8,(lo-np.asarray(ref))/stride)
        hi_u=np.minimum(.8,(hi-np.asarray(ref))/stride)
        # Change only the attempted part, preserving ordinary TT503 axes
        # whose amendment is zero even when their base rail request clips.
        u[:5]=np.where(abs(direction)>1.e-10,np.clip(u[:5],lo_u[:5],hi_u[:5]),base[:5])
        rise=float(np.max(abs(u-base)))
        self.amendments+=1
        if rise>=.015:
            self.changed+=1;starting['actual_changed']+=1
        starting['peak']=max(rise,starting['peak'])
        starting['modifications'].append([t,(u-base).tolist()])
        return u


def certify(windows,events,placements):
    actual=rally_outcomes(events)
    received=placements['delivered']
    if len(received)!=len(actual):raise ValueError('Actual public receive count differs')
    delivered_times=[d['far_contact']['time']*60 for d in received]
    mapped={}
    for row in windows:
        possible=[i for i,v in enumerate(delivered_times) if v<=row['t']]
        if not possible:
            row['leg']=None
            continue
        i=possible[-1];d=received[i]
        if not d['near_bounce'] or (d['near_contact'] and d['near_contact']['time']*60<=row['t']):
            row['leg']=None;continue
        if i in mapped:raise ValueError('Multiple public receive starts on one actual ball')
        row['leg']=i;mapped[i]=row
        row['incoming']=S.V.T.origin.arrival(events,d)
        row['current']=actual[i]
        row['next']=actual[i+1] if i+1<len(actual) else None
    for row in windows:
        if row['leg'] is None:row['settlement']='no_playable_assigned';continue
        other=mapped.get(row['leg']+1)
        if row['sampled'] and other and other['sampled']:row['settlement']='overlap'
        elif row['current']['reward'] is None or row['next'] and row['next']['reward'] is None:
            row['settlement']='unresolved'
        else:row['settlement']='observed'
    return windows


def point(role,card,shot,ordinal,count,W):
    a,res=M.WORLD[0];camera,rig,stride,lo,hi=res
    a.launch(shot,card=card);a.partner.reset(seed=card['seed'])
    sense=S.Shutter(rig,a.control_dt,True)
    rngseed=int(digest_json([SEED,card['seed'],ordinal])[:14],16)
    actor=Player(role,W,rngseed)
    ref=np.asarray(_read(C.NEAR.source.PLAN)['ready']).copy()
    actions=[];start=process_time()
    with patch.object(M.C.core,'draw',C.plan.DRAW),C.NEAR.local.partner.enabled([]):
        for t in range(a.max_steps):
            q=a.joints.copy();base,x,used,age,odd_age=sense.step(t,camera,q)
            u=actor.command(t,x,odd_age if used else age,q,ref,stride,lo,hi)
            _,_,done,capped,_=a.exchange(u,MP.FAR_COMMAND)
            ref=np.clip(ref+stride*u,lo,hi);actions.append(u.tolist())
            if done or capped:break
    grade=match.PointCounter(count);grade.observe(a.events);r=grade.finish()
    pl=a.point_placements()
    if any(list(C.plan.DRAW(card,e['leg']))!=e['target'] for e in pl['requested']):
        raise ValueError('Ordinary varied opponent law changed')
    rows=certify(actor.windows,a.events,pl)
    return C.servo.util.normalize(dict(point_index=ordinal,card=card,shot=shot,actions=actions,
        events=a.events,placements=pl,windows=rows,actuator_controls=actor.changed,
        rgb_even=sense.K.hexdigest(),captures=dict(sense.count),cpu_s=process_time()-start,**r))


def path(role,i):return ROOT/f'{role}-{i:02d}.json.gz'


def stream(p,i,role,W):
    f=path(role,i);s=_read(f) if f.exists() else dict(index=i,role=role,plan=_hash(PLAN),points=[],complete=False,returns=0)
    if s['plan']!=_hash(PLAN):raise ValueError('Source course changed')
    deck=dict(p,continuation_ids=p['continuation_decks']['practice' if role=='practice' else 'held'])
    match.verify_stream(s,deck,i)
    while not s['complete']:
        j=len(s['points']);card,shot=match.serve(deck,i,j)
        a=point(role,card,shot,j,s['returns'],W)
        s['points'].append(a);s.update(returns=a['closing_count'],complete=a['reason']=='arm_fault')
        match.verify_stream(s,deck,i);_write(f,s)
    print('TT540',role,i,p['assessment'][i]['id'],s['returns'],
          sum(r['sampled'] and r['settlement']=='observed' for p in s['points'] for r in p['windows']),
          sum(p['actuator_controls'] for p in s['points']),flush=True)
    return s


def obtain(p):
    paired=[];paid=[]
    for i in p['practice_indices']:
        s=_read(path('practice',i))
        for g in s['points']:
            for r in g['windows']:
                if r['settlement']!='observed':continue
                if not any(r['a']) and r['current']['legal']:paid.append(r['phi'])
                if r['sampled']:
                    paired.append(dict(i=i,phi=r['phi'],a=r['a'],first=r['current']['reward'],
                                       next=None if r['next'] is None else r['next']['reward']))
    return paired,paid


def estimate(Z,paid,reward):
    X=np.asarray([r['phi'] for r in Z]);A=np.asarray([r['a'] for r in Z]);Y=np.asarray(reward)
    # Multivariate signed action contrast orthogonalized against ordinary
    # initial observable difficulty in the same randomized stream.
    basis=np.c_[X,X*A[:,0,None],X*A[:,1,None]]
    reg=np.diag([.65]*D+[2.8]*(2*D))
    g=np.array([r['i'] for r in Z])
    scale=np.array([len(Z)/(len(set(g))*np.sum(g==i)) for i in g])
    B=np.linalg.solve(basis.T@(scale[:,None]*basis)+reg,basis.T@(scale*Y))
    W=B[D:].reshape(2,D)
    # Rehearse moved-otherwise-zero feedback under actually paid stock
    # conditions. Preserve the same safety bound after adding both actions.
    P=np.asarray(paid)
    if len(P):
        f=P@W.T
        if np.max(np.linalg.norm(np.tanh(2.5*f),ord=1,axis=1))>.45:
            lo,hi=0.,1.
            for _ in range(24):
                m=.5*(lo+hi)
                if np.max(np.linalg.norm(np.tanh(2.5*f*m),ord=1,axis=1))<=.45:lo=m
                else:hi=m
            W*=lo
    return W


def fit(p):
    if MODEL.exists():return _read(MODEL)
    Z,paid=obtain(p)
    if len(Z)<20 or not len(paid):raise ValueError('No estimable outcome course; do not add uncontrolled training')
    y=np.array([r['first']+(r['next'] or 0.) for r in Z])
    split=np.array([r['i'] for r in Z])
    # Same moved commands, same scales and retention, but rotate all paid
    # effects out of the receiving release context, not a second training run.
    shift=min(range(1,len(y)),key=lambda k:(np.sum(split==np.roll(split,k)),abs(k-len(y)//2)))
    W=estimate(Z,paid,y)
    B=estimate(Z,paid,np.roll(y,shift))
    counts=[sum(np.array_equal(z['a'],a) for z in Z) for a in OPTIONS]
    payload=dict(protocol=_hash(PLAN),weights=W.tolist(),outcome_blind=B.tolist(),rotation=shift,
                 condition_counts=counts,paid_anchor=len(paid),same_release_after_blind_rotation=int(
                      np.sum(split==np.roll(split,shift))),data=Z,all_outcomes=y.tolist(),
                 diagnostic_train_weight_norm=np.linalg.norm(W))
    _write(MODEL,C.servo.util.normalize(payload))
    print('TT540 outcome update',len(Z),counts,len(paid),W.tolist(),flush=True)
    return _read(MODEL)


def report(p=None):
    p=p or check()
    roles=('stock','learned','blind')
    rows=[]
    for j in p['assessment_indices']:
        row={}
        for r in roles:
            if not path(r,j).exists():continue
            s=_read(path(r,j));first=s['points'][0]
            rr=rally_outcomes(first['events'])
            row[r]=dict(returns=s['returns'], opening=None if not rr else rr[0]['legal'],
                        second=None if len(rr)<2 else rr[1]['legal'],
                        moved=sum(t['actuator_controls'] for t in s['points']),
                        first_fingerprint=None if not first['placements']['delivered'] else
                        S.V.T.origin.arrival(first['events'],first['placements']['delivered'][0]))
        rows.append(dict(id=p['assessment'][j]['id'],scope=p['assessment'][j]['exposure'],roles=row))
    results={}
    for r in roles:
        a=[x['roles'][r] for x in rows if r in x['roles']]
        if a:results[r]=dict(n=len(a),median=float(np.median([q['returns'] for q in a])),
                       sum_returns=sum(q['returns'] for q in a),no_feed=sum(q['opening'] is None for q in a),
                       zeros=sum(q['returns']==0 for q in a),paid_opening=sum(q['opening'] is True for q in a),
                       second=sum(q['second'] is True for q in a),moved=sum(q['moved'] for q in a))
    retention=[]
    for j,q in enumerate(p['retention']):
        d={}
        for r in ('stock','learned'):
            f=path('retention-'+r,j)
            if f.exists():
                a=_read(f);d[r]=dict(returns=a['closing_count'],moved=a['actuator_controls'],
                    legal=[f['legal'] for f in rally_outcomes(a['events'])])
        retention.append(dict(id=q['card']['id'],roles=d))
    _write(ROOT/'results.json',dict(protocol=_hash(PLAN),rows=rows,metrics=results,retention=retention))
    print('TT540 results',results,flush=True)


def course(core,stage):
    p=check();C.worker([core])
    if stage in ('practice','course'):
        for i in p['practice_indices']:stream(p,i,'practice',None)
        fit(p)
    if stage in ('held','course'):
        w=fit(p);K=dict(stock=None,learned=w['weights'],blind=w['outcome_blind'])
        for i in p['assessment_indices']:
            for r in sorted(K,key=lambda k:digest_json([SEED,k,i])):
                stream(p,i,r,K[r])
        for i,x in enumerate(p['retention']):
            for r in ('stock','learned'):
                f=path('retention-'+r,i)
                if not f.exists():_write(f,point(r,x['card'],x['shot'],0,0,K[r]))
        report(p)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('seal','course','practice','held','report'))
    ap.add_argument('--core',type=int,default=2)
    args=ap.parse_args()
    if args.stage=='seal':print([(c['id'],c['exposure']) for c in seal()['assessment']],flush=True)
    elif args.stage=='report':report()
    else:course(args.core,args.stage)
