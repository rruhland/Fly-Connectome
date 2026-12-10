"""Randomized actual return trials with one stock-controlled downstream receipt."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import tt526_online_return as older,tt521_shadow_reference as shadow
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt528_next_receipt')
PLAN=ROOT/'protocol.json';MODEL=ROOT/'checkpoint.json'
SEED=5282711;RESIDUE=11
COUNT={'practice':28,'held':16}
C=older.C;T=older.old;M=T.M;MP=T.MP;MATCH=older.match
CONTEXT=['aligned','lateral_demand']
MARGIN=.035

def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Changed course source')
        return p
    pool,raw=MATCH.measured();_,_,seeds,deny,limits,_=pool.reference.candidate_pool()
    g=C.NEAR.source.G;files=set(g.manifests(before=528))
    for d in ROOT.parent.glob('tt[45][0-9][0-9]_*'):
        if d==ROOT:continue
        for pat in ('**/protocol.json','*plan.json','*allocation*.json','**/streak-*.json.gz','**/new-*-original.json.gz'):
            files.update(d.glob(pat))
    for f in sorted(files):
        q=_read(f)
        for p in g.fresh.records(q):
            i=p.get('id',p.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(p[z] for z in ('seed','reply_seed') if isinstance(p.get(z),int))
        if isinstance(q,dict):
            decks=q.get('decks',{})
            for d in [q,*(decks.values() if isinstance(decks,dict) else ())]:
                if isinstance(d,dict):
                    r=d.get('continuation_ids',[])
                    if isinstance(r,list) and len(r)<=256:deny.update(x for x in r if isinstance(x,int))
    fingerprint=lambda i:digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    seen={fingerprint(i) for i in deny if i in raw};rng=np.random.default_rng(SEED);ids=[]
    for i in rng.permutation(sorted(j for j in pool.eligible(raw,deny,limits) if j%16==RESIDUE)):
        i=int(i);x=fingerprint(i)
        if x not in seen:seen.add(x);ids.append(i)
        if len(ids)>=sum(COUNT.values())+40:break
    if len(ids)<sum(COUNT.values())+40:raise ValueError('Not enough independent ordinary measured launches')
    def seed():
        while (v:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(v);return v
    decks={}
    for n,(st,total) in enumerate(COUNT.items()):
        take=ids[:total];ids=ids[total:];future=ids[:20];ids=ids[20:]
        H=[dict(pool.card(i,'full',j,seed()),index=j,opening='random',profile='reach',
                 exposure=('compact','lateral')[j%2],reply_seed=seed()) for j,i in enumerate(take)]
        decks[st]=dict(assessment=H,shots={str(c['id']):pool.rotate(raw[c['id']]) for c in H},
            continuation_ids=future,seed=SEED+n+600000,physical_fingerprints={str(i):fingerprint(i)for i in [*take,*future]})
    paths=(Path(__file__),Path(shadow.__file__),Path(T.tilt.__file__),Path(older.__file__),
        C.servo.phase.PLAN,C.servo.phase.WEIGHTS,C.NEAR.source.PLAN,Path(C.NEAR.local.partner.__file__),
        Path(C.speed.__file__),C.plan.PLAN,older.PLAN,Path('artifacts/tt527_shadow_replication/protocol.json'),
        T.tilt.body.actuator.board.MAP)
    p=dict(schema='tt528-prospective-next-stock-reply',decks=decks,seed=SEED,residue=RESIDUE,pins={str(f):_hash(f)for f in paths},
        options=['stock','separated-reference tilt +.04'],
        eligibility='An official far legal landing must already have been delivered to the public arm score stream. Then take the original inward camera phase >0 and y -.89..-.49,v_y< -1.10, on a receive with no earlier active credit window. Unseen, clipped, late, no-feed and forcibly stock follow-ups are retained, not post-randomization eligibility filters.',
        context='Absolute public lateral extrapolation from present ball vector to current calibrated blade depth, relative to current blade x. Two buckets split at 35mm, chosen using the old unlabelled stock-margin cue median, before any new outcomes.',
        randomization='Independent .5 honest draw once per eligible actual receipt based on untouched independent stage/stream/serve/public receive domains. Random practice never consults own acquired estimates, and no future trial can begin until the next actual stock reply settles.',
        objective='Current own legal plus next own legal from one truly reached reply within this native point. An unanswered legal winner earns one and marks no eligible reply, not a next fault. If current fails, next not offered and the earned total is zero. A timeout with a required reply unresolved remains censored. Both arms and all outcomes retained even with no material change.',
        fitting=dict(min_settled=8,min_distinct_streams_per_arm=5,mean_window_gain=.14,
            one_sided_cluster_bootstrap_quantile=.20,minimum_immediate_difference=-.075,
            minimum_unconditional_next_gain=.075,bootstrap_replicates=2999,minimum_alt_distinct_two_paid_streams=3),
        assessment='At most one predeclared anchored correction with positive randomized 2-receipt effect; if both pass, take higher cluster-lower delta. Keep stock otherwise. Freeze before opening 16 disjoint complete ordinary streak pairs; no assessment updates. TT526/527 and earlier fresh/reserved pools excluded.')
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p

def context(x,q):
    board=C.mapper().predict(q)[0][:3]
    time=float(np.clip((x[1]-board[1])/max(.50,-x[4]),.04,.40))
    residual=abs(float(x[0]+time*x[3]-board[0]))
    return int(residual>MARGIN),residual

def assigned(stream,point,leg):
    return int(np.random.default_rng([SEED,stream,point,leg,528]).integers(2))

class Credit:
    def __init__(self):
        self.far=0;self.paid=0;self.active=None;self.trials=[];self.last_open=0

    def eligible(self):
        return self.active is None and self.far>max(self.paid,self.last_open)

    def begin(self,option,k,raw,t,state):
        if not self.eligible():raise ValueError('Option chosen without public legal feed or while follow-up pending')
        row=dict(receipt=self.far,dose=option,context=k,public_lateral_demand=raw,cue_t=t,
                 cue=state,current=None,current_t=None,next_received=False,next=None,next_t=None,
                 closed=None,closure=None,option_peak=0.,option_changed_controls=0,option_deltas=[],
                 protected_stock_controls=0)
        self.last_open=self.far;self.active=row;self.trials.append(row)
        return row

    def resolve(self,t,status):
        r=self.active
        r['closed']=t;r['closure']=status
        r['earned']=None if status=='censored' else int(r['current'] is True)+int(r['next'] is True)
        self.active=None

    def referee(self,kind,side,t):
        """Only publicly announced scoring / point-end fields cross here."""
        if kind=='legal_return':
            if side==-1:
                self.far+=1
                r=self.active
                if r and self.far==r['receipt']+1:r['next_received']=True
            else:
                if not self.far:return False  # original feed is not a learner payoff
                self.paid=self.far
                r=self.active
                if r and self.far==r['receipt']:
                    r['current']=True;r['current_t']=t
                    return True
                if r and self.far==r['receipt']+1:
                    r['next']=True;r['next_t']=t;self.resolve(t,'two_legal')
        elif kind=='point':
            r=self.active
            if r is not None:
                if r['current'] is None:
                    r['current']=False;r['current_t']=t;self.resolve(t,'current_fault')
                elif r['next_received']:
                    r['next']=False;r['next_t']=t;self.resolve(t,'stock_following_fault')
                else:self.resolve(t,'winner_no_reply')
                return True
        elif kind in ('timeout','let') and self.active is not None:
            self.resolve(t,'censored');return True
        return False

class Player:
    def __init__(self,role,stream,point,mode):
        self.role=role;self.stream=stream;self.point=point;self.mode=mode;self.credit=Credit()
        self.arm=shadow.Player()
        self.age_checks=0

    def command(self,t,x,q,ref,stride,lo,hi):
        b=self.credit;pred=older.phase_on_this_clock(self.arm.prior,x)
        if b.eligible() and pred>0 and C.admitted(x):
            k,demand=context(x,q)
            option=assigned(self.stream,self.point,b.far) if self.role=='random' else int(self.role=='learned' and k==self.mode)
            row=b.begin(option,k,demand,t,dict(x=x.tolist(),q=q.tolist(),ref=ref.tolist(),public_phase=pred))
            if option:self.arm.configure('tilt',.04)
            else:self.arm.enabled=False
        r=b.active
        if r is not None and r['next_received']:
            if self.arm.enabled:raise ValueError('Restored stock reply has a live alternate mover')
            r['protected_stock_controls']+=1
        u=self.arm.command(x,q,ref,stride,lo,hi)
        if self.arm.prior.age!=pred:raise ValueError('Actual stock sensory-clock parity changed')
        self.age_checks+=1
        if r is not None and r['next_received'] and self.arm.nominal_reference is not None:
            raise ValueError('A shadow reference leaked onto the stock reply')
        if r is not None and r['dose'] and b.far==r['receipt'] and not r['next_received']:
            z=self.arm.moves[-1] if self.arm.moves else None
            if z is not None and z['t']==t and (d:=float(np.max(np.abs(z['actually_issued_delta']))))>1.e-12:
                r['option_deltas'].append(dict(t=t,delta=z['actually_issued_delta']))
                r['option_changed_controls']+=d>=.025;r['option_peak']=max(r['option_peak'],d)
        return u

    def referee(self,kind,side,t):
        if self.credit.referee(kind,side,t):self.arm.enabled=False

    def certify(self,events,placements):
        rr=rally_outcomes(events);d=placements['delivered'];Q=self.credit.trials
        if len(rr)!=self.credit.far or len(d)!=len(rr):raise ValueError('Actual offer count differs from causal score stream')
        if self.credit.active is not None:raise ValueError('Unclosed native experiment window')
        far_stamps=[e['time'] for e in events if e['kind']=='legal_return' and e['side']==-1]
        for j,r in enumerate(Q):
            i=r['receipt']-1;a=rr[i];next_=rr[i+1] if i+1<len(rr) else None
            if a['reward'] is None or next_ and next_['reward'] is None:
                if r['closure']!='censored' or r['earned'] is not None:raise ValueError('Unresolved credit was imputed')
            else:
                if (r['current'],r['next'])!=(a['legal'],None if next_ is None else next_['legal']):
                    raise ValueError('Exact target or following reward changed')
                if r['next_received']!=(next_ is not None) or bool(next_)!=(r['protected_stock_controls']>0):
                    raise ValueError('Actual following stock exposure not protected')
            if r['cue_t']/60.+1.e-8 < far_stamps[i]:
                raise ValueError('Eligibility preceded certified public receive')
            if j+1<len(Q) and Q[j+1]['receipt']<r['receipt']+2:raise ValueError('Overlapping counterfactual windows')
            r.update(incoming= T.origin.arrival(events,d[i]),actual_touch=d[i]['near_contact'] is not None,
                     win_on_current=a['won_on_return'],next_incoming=None if next_ is None else T.origin.arrival(events,d[i+1]),
                     credit_updates_after_closed_only=True)
            if next_:
                r['next_actual_touch']=d[i+1]['near_contact'] is not None
        return Q

def point(card,shot,role,stream,n,count,mode):
    a,res=M.WORLD[0];camera,rig,stride,lo,hi=res
    a.launch(shot,card=card);a.partner.reset(seed=card['seed'])
    optic=MP.Vision(rig,a.control_dt,raw=True);optic.eye=MP.LearnedOptics(optic.eye,C.NEAR.source.G.COURSE.OPTIC)
    ref=np.asarray(_read(C.NEAR.source.PLAN)['ready']).copy()
    actor=Player(role,stream,n,mode);cmd=[];start=process_time()
    with patch.object(M.C.core,'draw',C.plan.DRAW),C.NEAR.local.partner.enabled([]):
        for t in range(a.max_steps):
            q=a.joints.copy();x=MP.observed(optic,t,camera.capture() if t%2==0 else None,q)
            u=actor.command(t,x,q,ref,stride,lo,hi);cmd.append(u.tolist());j=len(a.events)
            _,_,over,cap,_=a.exchange(u,MP.FAR_COMMAND);ref=np.clip(ref+stride*u,lo,hi)
            for e in a.events[j:]:
                actor.referee(e['kind'],e.get('side'),t)
            if over or cap:break
    placement=a.point_placements()
    if any(r['target']!=list(C.plan.DRAW(card,r['leg'])) for r in placement['requested']):raise ValueError('Far law changed')
    counter=MATCH.PointCounter(count);counter.observe(a.events);grade=counter.finish()
    stats=older.native.update_count(count,older.native.native_stats(a.events))
    if stats['closing']!=grade['closing_count'] or stats['reason']!=grade['reason']:raise ValueError('Official score mismatch')
    logs=actor.certify(a.events,placement)
    return C.servo.util.normalize(dict(point_index=n,card=card,shot=shot,actions=cmd,events=a.events,
        placements=placement,windows=logs,controls=actor.age_checks,seconds_cpu=process_time()-start,**grade))

def path(stage,role,i):return ROOT/f'{stage}-{i:02d}-{role}.json.gz'

def launch(stage,role,core,part,parts):
    p=seal();d=p['decks'][stage]
    mode=None;checkpoint=None
    if stage=='held' and role=='learned':
        m=_read(MODEL)
        if m['selected_context'] is None:raise ValueError('Stock retained, untouched held draws remain shut')
        mode=m['selected_context'];checkpoint=_hash(MODEL)
    C.worker([core])
    for i in range(part,len(d['assessment']),parts):
        f=path(stage,role,i)
        out=_read(f) if f.exists() else dict(protocol=_hash(PLAN),checkpoint=checkpoint,stage=stage,role=role,stream=i,
                                             points=[],complete=False,returns=0)
        if out['protocol']!=_hash(PLAN) or out['checkpoint']!=checkpoint:raise ValueError('Streak generated with other protocol or learner')
        MATCH.verify_stream(out,d,i)
        while not out['complete']:
            n=len(out['points'])
            if n and out['points'][-1]['reason']=='timeout':raise ValueError('Native unresolved record retained')
            card,shot=MATCH.serve(d,i,n)
            r=point(card,shot,role,i,n,out['returns'],mode);out['points'].append(r)
            out.update(complete=r['reason']=='arm_fault',returns=r['closing_count'])
            MATCH.verify_stream(out,d,i);_write(f,out)
            if r['reason']=='timeout':raise ValueError('Native unresolved record retained')
        print('TT528',stage,role,i,d['assessment'][i]['id'],out['returns'],sum(len(r['windows']) for r in out['points']),flush=True)

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal','practice','held'))
    cli.add_argument('--role',choices=('random','stock','learned'),default='random')
    cli.add_argument('--core',type=int,default=2);cli.add_argument('--part',type=int,default=0)
    cli.add_argument('--parts',type=int,default=2);args=cli.parse_args()
    if args.stage=='seal':seal()
    else:
        if (args.stage=='practice')!=(args.role=='random'):raise ValueError('Use registered role and stage')
        launch(args.stage,args.role,args.core,args.part,args.parts)
