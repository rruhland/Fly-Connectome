"""Physically paired choice training on states actually reached by two direct experts."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import (tt405_physical_batch as batch, tt408_central_accrual as carried,
               tt410_early_whole_motion as early, tt412_combined_course as wide)
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path('artifacts/tt415_student_choices')
PLAN = ROOT/'protocol.json'
HELD = ROOT/'held'/'active-plan.json'
SOURCE = ROOT/'practice.json.gz'
MODEL = ROOT/'policy.json'
RAIL = wide.ROOT/'practice'/'practice-endpoint.npz'
LAW,G,MP,pupil = batch.LAW,batch.G,batch.MP,batch.pupil
SEED = 415021226
N_TRAIN = 64
N_HELD = 16
MAX_CUTS = 4
H = 100
SIDE_GATE = .35
PAYOFF_MARGIN = .08
PUBLIC = ('previous','latest','stale','seen_near')
EARLY_HISTORY = PUBLIC+('q1','x1','latent')


def seal():
    if PLAN.exists():
        b=_read(PLAN)
        if any(_hash(Path(x))!=a for x,a in b['pins'].items()):raise ValueError('Physical source or scientist changed the frozen cut selection')
        return b
    keep = _read(wide.ROOT/'practice'/'practice-credit.json')
    if keep['endpoint_sha256']!=_hash(RAIL) or early.WholeTarget().policy_hash!=_hash(early.MODEL):
        raise ValueError('Only physically acquired direct endpoints qualify')
    source=LAW.h.old.base.low.pool; raw=source.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=source.reference.candidate_pool()
    paths=tuple(G.manifests(before=415))
    for f in paths:
        for v in G.fresh.records(_read(f)):
            i=v.get('id',v.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(v[k] for k in ('seed','reply_seed') if isinstance(v.get(k),int))
    # Exact rotated numeric shot fingerprints are also denied across all prior cohorts.
    def fingerprint(i):return digest_json({k:v for k,v in source.rotate(raw[i]).items() if k!='id'})
    measured={fingerprint(i) for i in deny if i in raw}; eligible=[]
    for i in sorted((i for i in source.eligible(raw,deny,bounds) if i%16==7),key=lambda i:source.rotate(raw[i])['pos_x']):
        key=fingerprint(i)
        if key not in measured:eligible.append(i);measured.add(key)
    rng=np.random.default_rng(SEED); practice=[]; hold=[]
    for q in np.array_split(eligible,4):
        draw=[int(i) for i in rng.choice(q,20,replace=False)]
        practice.extend((i,j%2) for j,i in enumerate(draw[:16]));hold.extend(draw[16:])
    rng.shuffle(practice);rng.shuffle(hold)
    def seed():
        while (r:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(r);return r
    def deck(ids):
        a=[dict(source.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(ids)]
        return dict(assessment=a,shots={str(i):source.rotate(raw[i]) for i in ids},cap=G.CAP)
    d=dict(practice=deck([i for i,j in practice]),held=deck(hold)); HELD.parent.mkdir(exist_ok=True,parents=True);_write(HELD,d['held'])
    pins=(Path(__file__),Path(batch.__file__),batch.PROOF,HELD,G.FEEDS,G.COURSE.OPTIC,LAW.PLAN,LAW.SOURCE,
          G.weights(LAW.SOURCE),Path(early.__file__),early.PLAN,early.MODEL,early.FIT,Path(carried.__file__),RAIL,
          wide.ROOT/'practice'/'practice-credit.json',Path(MP.__file__))
    p=dict(schema='tt415-physically-paired-strong-motor-options-on-own-arrivals',pins={str(x):_hash(x) for x in pins},decks=d,
           practice_source_by_id={str(i):j for i,j in practice},distinct_public_lead_y_m=SIDE_GATE,
           arms=['actual TT412 physically trained standard-plus-central endpoint','actual TT410 early whole-joint endpoint'],
           acquisition='64 new full mixed independent measured starts, no planned or teacher controls in the source. Each pure '
                       'expert is assigned 32 whole source games and eight launches in each incoming launch-coordinate quartile '
                       'before scores. Step both only on genuine public packets. Copy the already reached native/referee/actuator '
                       'and causal optical history before the first public viable inbound control on at most four receipts per '
                       'source game. The cut and receipt index are harness-only, not policy inputs. The actual source role remains '
                       'in control until its full natural point ends. For source-0 baselines already enacted in that whole point, '
                       'use the actual recorded legal outcome; otherwise reissue both tested policies from the identical reached cut. '
                       'No private state enters the receiving controller. Re-render standard RGB after every cut.',
           action='TT412 is the default. Learner can elect TT410 at the exact same early visible approach, when the current ball '
                  'points in with -.9 m/s or more and is between y=-1.35 and +.35 m. Once chosen, the live TT410 feedback takes '
                  'authority only while the sensed ball is still nearward; withdraw to default on observed reversal, three missing '
                  'fits or passing y=-1.78 m and never rearm during that same accepted receive. A real public far-delivery score '
                  'and own legal score delimit credit. Pure controls do not use the gate.',
           fit='Only the actual paired own score outcome, on the identical or same-instrument-resolution physical far receipt, '
               'labels a compact shared local value difference. Match tolerances <=1e-8 s/m, <=1e-7 m/s and <=1e-6 rad/s separately '
               'from exact native fingerprints. No hidden model, cue labels and no counterfactual prediction labels. Cold fallback '
               'when current public local supported improvement is not at least .08 or effective kernel mass below four.',
           held='All 16 genuinely new complete unchanged TT381 mixed games, head-to-head with both pure stronger endpoints, '
                'including all no-feeds and faults. Require relatively improved typical play, no powered exact losses, and at '
                'least one identical previously missed ball newly paid with a powered answer against the stronger comparison. '
                'No architecture or held selection after result.')
    _write(PLAN,p);print('TT415 new assignments',N_TRAIN,'source and',[c['id'] for c in d['held']['assessment']],flush=True);return p


def context(x,q,ref,home):
    return np.r_[x/np.array([.33,.50,.24,1.15,1.75,1.9]),.55*(q[:5]-home[:5])/.62,.65*(ref[:5]-q[:5])/.21]


class Fit:
    def __init__(self,d):self.x=np.asarray(d['features']);self.delta=np.asarray(d['delta'])
    def read(self,k):
        norm=np.linalg.norm(self.x-k,axis=1);q=np.argsort(norm,kind='stable')[:24];w=np.exp(-.5*(norm[q]/.94)**2); m=float(w.sum())
        d=float(w@self.delta[q]/(2+m));return int(m>=4. and d>=PAYOFF_MARGIN),d,m


def opt_in(x):return x is not None and x[4]<-.9 and -1.35<x[1]<SIDE_GATE


class Pair:
    """Two fixed, causal, one-step policies. Only one real action is ever issued."""
    def __init__(self,role,fit=None):
        self.experts=(carried.Carried(RAIL),early.WholeTarget()); self.home=self.experts[0].home
        self.role=role;self.fit=fit;self.policy_hash=_hash(MODEL) if fit is not None else self.experts[role].policy_hash
        self.begin()

    def begin(self):
        for e in self.experts:e.begin()
        self.calls=Counter();self.dist=[];self.open=False;self.outstanding=False;self.far_total=0
        self.option=0;self.dropout=0;self.picks=[];self.time=0

    def state(self):
        return [{k:deepcopy(getattr(a,k)) for k in keys} for a,keys in zip(self.experts,(PUBLIC,EARLY_HISTORY),strict=True)]

    def restore(self, histories, *, proposed):
        self.begin()
        for a,s in zip(self.experts,histories,strict=True):a.__dict__.update(deepcopy(s))
        self.role=None;self.open=True;self.option=proposed

    def award(self,sides):
        for side in sides:
            if side==-1:self.far_total+=1;self.outstanding=True
            elif side==1 and self.outstanding:self.outstanding=False;self.open=False;self.option=0;self.dropout=0

    def command(self,x,q,ref,stride,lo,hi):
        if not self.open and opt_in(x):
            self.open=True; self.dropout=0
            if self.fit is not None:
                self.option,d,w=self.fit.read(context(x,q,ref,self.home))
                self.picks.append(dict(tick=self.time,option=self.option,difference=d,support=w,x=x.tolist()))
        if self.role is None and self.option:
            self.dropout=self.dropout+1 if x is None else 0
            if self.dropout>=3 or (x is not None and (x[4]>.9 or x[1]<-1.78)):
                self.option=0;self.calls['withdrawal_to_default']+=1
        # These inference calls update only causal public features. No action candidate is simulated here.
        votes=[a.command(x,q,ref,stride,lo,hi) for a in self.experts]
        chosen = self.role if self.role is not None else self.option
        self.calls['TT410' if chosen else 'TT412']+=1;self.time+=1
        return votes[chosen]


def legal(messages):return [q['side'] for q in messages if q['kind']=='legal_return']


def sensor(a,res):
    eye=MP.Vision(res[1],a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,G.COURSE.OPTIC);return eye


def source(a,res,card,shot,source_actor):
    camera,rig,stride,lo,hi=res; a.launch(shot,card=card);a.partner.reset(seed=card['seed']);eye=sensor(a,res)
    source_actor.begin();ref=source_actor.home.copy();snapshots=[]; commands=[]
    for t in range(a.max_steps):
        q=a.joints.copy();x=MP.observed(eye,t,camera.capture() if t%2==0 else None,q)
        if not source_actor.open and opt_in(x) and len(snapshots)<MAX_CUTS:
            leg=source_actor.far_total-int(source_actor.outstanding)
            info=dict(t=t,x=x.copy(),q=q.copy(),ref=ref.copy(),histories=source_actor.state(),leg=leg,far_paid=source_actor.outstanding)
            snapshots.append(batch.Snapshot(a,eye,rig,info))
        u,_,_=source_actor.command(x,q,ref,stride,lo,hi);commands.append(u.tolist());ref=np.clip(ref+u*stride,lo,hi)
        z=a.exchange(u,MP.FAR_COMMAND);source_actor.award(legal(z[-1]['events']))
        if z[2] or z[3] or a.legal_returns+a.rival_returns-1>=G.CAP:break
    return snapshots,dict(events=a.events,placements=a.point_placements(),scores=MP.audit(a.events,opening_side=1),action_sha256=digest_json(commands),
                          terminal=next((e['kind'] for e in reversed(a.events) if e['kind'] in ('point','let','timeout')),None))


def continuation(a,res,snapshot,actor,option):
    cam,rig,stride,lo,hi=res; eye,p=snapshot.restore(a,rig);actor.restore(p['histories'],proposed=option)
    seen=p['far_paid'];ref=p['ref'].copy(); ret=None;us=[]; begin=len(a.events)
    for i,t in enumerate(range(p['t'],p['t']+H)):
        q,x=(p['q'],p['x']) if i==0 else (a.joints.copy(),None)
        if i:x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
        u,_,_=actor.command(x,q,ref,stride,lo,hi);ref=np.clip(ref+u*stride,lo,hi);us.append(u.tolist());
        z=a.exchange(u,MP.FAR_COMMAND); scores=legal(z[-1]['events']);seen|=-1 in scores
        if 1 in scores and seen:ret=1;break
        if z[2] or z[3]:
            if seen and any(e['kind']=='point' for e in z[-1]['events']):ret=0
            break
    o=next((v for v in a.point_placements()['delivered'] if v['leg']==p['leg']),None)
    if o is None and ret is not None:raise ValueError('A direct policy could not earn a label on an absent physical receipt')
    return dict(pay=ret,offer=o,actual_arrival=LAW.h.arrival(a.events,o) if o else None,physical_events=a.events[begin:],
                commands_sha256=digest_json(us),length=len(us),used_TT410=actor.calls['TT410'],withdrew=actor.calls['withdrawal_to_default'])


def same(o,p):
    if o is None or p is None:return False
    q,r=o['near_bounce'],p['near_bounce']; a,b=o['far_contact'],p['far_contact']
    return (digest_json(a)==digest_json(b) and abs(q['time']-r['time'])<=1e-8 and all(np.allclose(q[k],r[k],rtol=0,atol=z)
                         for k,z in [('ball',1e-8),('velocity',1e-7),('spin',1e-6)]))


def practice():
    p=seal();d=p['decks']['practice']; prior=_read(SOURCE) if SOURCE.exists() else dict(protocol=_hash(PLAN),games=[])
    if prior['protocol']!=_hash(PLAN):raise ValueError('Wrong student-driven source history')
    reference=(Pair(0),Pair(1)); alternative=Pair(0); ready=reference[0].home
    with batch.resources('mixed',ready) as (a,res,_):
        for c in d['assessment']:
            i=c['id']
            if i in {r['id'] for r in prior['games']}:continue
            opt=p['practice_source_by_id'][str(i)]; start=process_time(); snaps,row=source(a,res,c,d['shots'][str(i)],reference[opt]); examples=[]; skipped=[]
            arrivals={o['leg']:o for o in row['placements']['delivered']}
            for b in snaps:
                t=b.packet; k=t['leg']; native=arrivals.get(k)
                if native is None:skipped.append(k);continue
                actual=LAW.h.arrival(row['events'],native);uses_source=opt==0 and (native['near_landed'] or row['terminal']=='point')
                if uses_source:
                    z0=dict(pay=int(native['near_landed']),offer=native,actual_arrival=actual,factual_full_score=True)
                else:z0=continuation(a,res,b,alternative,0)
                z1=continuation(a,res,b,alternative,1)
                if not prior['games'] and not examples:
                    # Verify a duplicate restore, independently actuated and imaged, before trusting the wrapper.
                    twin=continuation(a,res,b,alternative,1)
                    if z1!=twin:raise ValueError('Native checkpoint, public mode or renderer failed exact duplicate restore')
                examples.append(dict(leg=k,tick=t['t'],feature=context(t['x'],t['q'],t['ref'],ready).tolist(),
                                     exact=(actual==z0['actual_arrival']==z1['actual_arrival']),matched=all(same(z['offer'],native) for z in (z0,z1)),
                                     original_arrival=actual,old_primary=native,branches=[z0,z1]))
            prior['games'].append(dict(id=i,source_role=opt,natural_end=row['terminal'],source_scores=[row['scores'][k] for k in ('learner','opponent')],
                                       source_path=row,cpus=process_time()-start,examples=examples,no_real_offer=skipped))
            _write(SOURCE,prior)
            print('TT415 real source',len(prior['games']),i,opt,'scores',row['scores']['learner'],row['scores']['opponent'],
                  'paid pairs',[tuple(z['pay'] for z in g['branches']) for g in examples],flush=True)
    return prior


def fit():
    p=seal(); bound=_read(SOURCE); expected=[c['id'] for c in p['decks']['practice']['assessment']]
    if bound['protocol']!=_hash(PLAN) or [r['id'] for r in bound['games']]!=expected:raise ValueError('Not the full assigned source course')
    x=[];d=[];ids=[]; reasons=Counter();vol=[]
    for r in bound['games']:
        for a in r['examples']:
            s=[p['pay'] for p in a['branches']]
            if None in s:reasons['unresolved']+=1;continue
            if not a['matched']:reasons['different_ball']+=1;continue
            reasons['exact' if a['exact'] else 'near_native_numeric']+=1
            x.append(a['feature']);d.append(s[1]-s[0]);ids.append(r['id']);vol.append(s)
    if not len(x):raise ValueError('No actual same-ball score supervision was acquired')
    f=dict(protocol=_hash(PLAN),course=_hash(SOURCE),features=x,delta=d,groups=ids,counts=reasons,payoff=vol,source_cpu_s=sum(r['cpus'] for r in bound['games']))
    if MODEL.exists() and _read(MODEL)!=f:raise ValueError('Do not tune passed held supervision')
    if not MODEL.exists():_write(MODEL,f)
    print('TT415 fit',len(d),reasons,'true payments',np.sum(vol,axis=0).tolist(),'contrast matches',sum(x!=0 for x in d),flush=True);return f


@contextmanager
def held_roster(p):
    with (patch.object(LAW,'seal',lambda:dict(full_active=p['decks']['held'])),
          patch.object(LAW,'ROOT',HELD.parent),patch.object(LAW,'N',N_HELD)):
        yield


def held(role):
    p=seal(); data=fit(); model=Pair(None,Fit(data)) if role=='learned' else Pair(('lateral','early').index(role)); loop=pupil.play(model)
    dest=ROOT/f'held-{role}.json.gz'
    if dest.exists() and any(r['tt386']['policy_sha256']!=model.policy_hash for r in _read(dest)['rows']):raise ValueError('Different fixed held roles')
    def play(*a,**kw):
        old=a[0].exchange
        def proxy(u,v):
            result=old(u,v); model.award(legal(result[-1]['events']));return result
        with patch.object(a[0],'exchange',proxy):r=loop(*a,**kw)
        r['tt415']=dict(protocol=_hash(PLAN),role=role,choices=model.picks[:]);return r
    with (held_roster(p),patch.object(MP,'DeepField',lambda *a,**kw:None),patch.object(G,'ContinuePlayer',pupil.Checkpoint),
          patch.object(MP,'play',play)):
        pupil.benchmark.play(LAW.SOURCE,dest,'mixed')
    return LAW.h.finished(dest,N_HELD)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','practice','fit','lateral','early','learned'));stage=p.parse_args().stage
    {'seal':seal,'practice':practice,'fit':fit}.get(stage,lambda:held(stage))()
