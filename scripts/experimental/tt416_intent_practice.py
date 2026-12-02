"""Play distinct actual outgoing goals on shared wide public/referee contexts."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from contextlib import contextmanager
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt405_physical_batch as batch, tt410_early_whole_motion as earlier
from . import tt408_central_accrual as direct_center, tt38_joint_mpc as nominal
from . import tt46_continuous_season as season, tt391_residual_direct as raw
from . import tt416_optical_departure as optical
from .tt402_exit_learning import readball
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt416_achieved_intents')
PLAN=ROOT/'protocol.json'
SOURCE=earlier.WIDE
G,MP,L=earlier.G,earlier.MP,earlier.L
ORIGIN=Path('artifacts/tt412_combined_course/practice/practice-endpoint.npz')
TEACHER_SOURCES=(earlier.ROOT/'early-teach.json.gz',Path('artifacts/tt406_wide_handoff/practice-teach.json.gz'))
PRE= -.50
INTENTS=(-.42,0.,+.42)
BASE_COST=nominal.cost
MASTER=416021226
LIMIT=125
N=12


def course():
    pool=defaultdict(list);documents=[_read(f) for f in TEACHER_SOURCES]
    for source,d in enumerate(documents):
        for j,(c,r) in enumerate(zip(d['cards'],d['rows'],strict=True)):
            u=r['tt406']['sensor']
            for o in r['placements']['delivered']:
                contact=o['near_contact']
                if contact is None:continue
                i=o['leg']; far=o['far_contact']['time']; b=o['near_bounce']
                sep=next((e['time'] for e in r['events'] if e.get('collider')=='rival_racket' and far<=e['time']<=b['time']),None)
                if sep is None:continue
                pre=next((s for s in u if (sep<=s['tick']*MP.DT<contact['time'] and s['x'] is not None
                         and -1.10<s['x'][1]<PRE and s['x'][4]<-.9)),None)
                if pre is None:continue
                lateral=contact['ball'][0];side='l' if lateral<-.185 else 'r' if lateral>.185 else 'm'
                pay='positive' if o['near_landed'] else 'fault'
                pool[side+pay].append(dict(source=source,index=j,id=c['id'],leg=i,tick=pre['tick'],
                    observed_key=pre['x'],factual_prior_paid=o['near_landed'],factual_contact=contact['ball'],
                    actual_arrival=L.h.arrival(r['events'],o),far_strike_time_s=far,native_bounce=b))
    rng=np.random.default_rng(MASTER);chosen=[];counts=Counter()
    # Limit source reuse, retained forced supported/fault training mix.
    for k,n in (('lpositive',5),('rpositive',5),('mpositive',5),('lfault',1),('rfault',1),('mfault',1)):
        q=pool[k]
        for i in rng.permutation(len(q)):
            s=q[i]
            if counts[s['id']]>=2:continue
            chosen.append(dict(s,bucket=k));counts[s['id']]+=1;n-=1
            if not n:break
    def key(v):return (v['source'],v['index'])
    groups=[]
    for i in sorted({key(s) for s in chosen}):
        cases=sorted((s for s in chosen if key(s)==i),key=lambda a:a['tick'])
        groups.append(dict(source=i[0],index=i[1],id=cases[0]['id'],cases=cases))
    return groups,pool


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(x))!=sha for x,sha in p['pins'].items()):raise ValueError('Changed paid teacher, branch policy, or held roster')
        return p
    batches,pool=course()
    ref=L.h.old.base.low.pool;raw_launch=ref.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=ref.reference.candidate_pool()
    for p in G.manifests(before=416):
        for q in G.fresh.records(_read(p)):
            i=q.get('id',q.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(q[k] for k in ('seed','reply_seed') if isinstance(q.get(k),int))
    for file in (*TEACHER_SOURCES,SOURCE):
        deny.update(c['id'] for c in _read(file)['cards'])
    shape=lambda i:digest_json({k:v for k,v in ref.rotate(raw_launch[i]).items() if k!='id'})
    seen={shape(i) for i in deny if i in raw_launch};pending=[]
    for i in sorted(ref.eligible(raw_launch,deny,bounds),key=lambda k:ref.rotate(raw_launch[k])['pos_x']):
        if i%16 in (3,7) or shape(i) in seen:continue
        seen.add(shape(i));pending.append(i)
    rng=np.random.default_rng(MASTER+1);ids=[int(i) for q in np.array_split(pending,4) for i in rng.choice(q,3,replace=False)]
    rng.shuffle(ids)
    def seed():
        while (j:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(j);return j
    cards=[dict(ref.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(ids)]
    d=dict(assessment=cards,shots={str(i):ref.rotate(raw_launch[i]) for i in ids},cap=G.CAP)
    names=[Path(__file__).resolve().relative_to(Path.cwd()),Path(batch.__file__),Path(optical.__file__),
           *TEACHER_SOURCES,SOURCE,G.weights(SOURCE),L.PLAN,ORIGIN,G.FEEDS,G.COURSE.OPTIC]
    p=dict(schema='tt416-physical-multiple-achieved-outgoing-goals',pins={str(x):_hash(x) for x in names},
           seed=MASTER,training=batches,eligible_by_factual_prior_bucket={k:len(v) for k,v in pool.items()},decks={'wide':d},
           aim_variants=list(INTENTS),pre_cue=PRE,
           actual_teaching='Use sealed factual old wide arrivals, balancing real paid left, middle and right and a few touched faults.'
             ' On the exact same already-attained plant/referee/camera prefix, independently warm a frozen high-practiced teacher from'
             ' the trainee’s chronological public encoders, reference, camera and no plant state. Generate existing legal motions'
             ' via the same ordinary stock toward three preassigned intended outgoing lateral locations. Physics and referee decide'
             ' what each issued action actually achieves. Keep all fault/censored/undelivered outputs. Continue after a real paid'
             ' landing to the original far opponent’s actual powered reply or fault. Actual training-only raw stereo observations'
             ' provide separate achieved plane-crossing descriptors. Anticipated target/nominal legality is not a training reward.',
           held='New broad fixed TT381 points, old direct TT412 vs acquired goal readout with no teacher, hidden outcome input or search.'
             ' Need distinct genuinely achieved alternative velocities/directions including far replies across sources to fit.'
             ' Stop before held if the physical acquisition lacks distinct useful outcomes. No selection on these held launches.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print('TT416 sealed',len(batches),'groups',sum(len(x['cases']) for x in batches),'cuts',ids,
          'buckets',Counter(v['bucket'] for s in batches for v in s['cases']),flush=True)
    return p


def history(mode,r):
    w=r['tt406']['sensor'];x=np.asarray([v['x'] if v['x'] is not None else np.full(6,np.nan) for v in w])
    return x,np.asarray([v['q'] for v in w]),np.asarray([v['ref'] for v in w])


def intent_cost(intent):
    def score(out,feedback):
        base,legal=BASE_COST(out,feedback)
        if intent!=0.:
            x=out[legal,3]
            base=base.copy()
            # Same legal set and same shape generator; shift the soft assessed aim within legal options.
            base[legal]+= 6.2*np.abs(x-intent)-4.1*np.abs(x)
        return base,legal
    return score


def person(field):
    rank=season.fresh.shot.Coverage(_read(season.fresh.RISK))
    with patch.object(MP,'Fragments',lambda file,engine:G.COURSE.Carried(file,engine,practice=[G.COURSE.PRACTICE],held=set())):
        p=G.ContinuePlayer(MP.BANK,field,variant='elastic',budget=28,coverage=rank)
    doc=_read(SOURCE);path=G.weights(SOURCE)
    with np.load(path) as d:serial=int(d['serial'])
    doc=dict(doc,rows=[None]*(serial-len(doc['rows']))+doc['rows'])
    G.COURSE.resume(p,path,doc)
    return p


def suffix(a,res,eye,s,teacher,field,trail,intent):
    cam,rig,stride,lo,hi=res;initial=s['t'];ref=s['ref'].copy();before=len(a.events);long=trail[:initial]
    previous=long[max(0,len(long)-13):]
    teacher.begin();teacher.next=initial
    for j,u in enumerate(previous):
        teacher.engine.propagate(j,np.asarray(u['q']),np.asarray(u['ref']))
    if previous:teacher.engine.previous=np.array(previous[-1]['q'])
    tx=[];stereo=[];paid=False;previous_far=len([v for v in a.events if v['kind']=='legal_return' and v['side']==-1])
    j0=s['case']['leg'];answered=False;cut='bound';base=raw.Ordinary(field,teacher.priors.home);base.inbound=s['sensed']
    with patch.object(nominal,'cost',intent_cost(intent)):
        for t in range(initial,initial+LIMIT):
            q,x=(s['q'],s['x']) if t==initial else (a.joints.copy(), None)
            if t!=initial:
                frames=cam.capture() if t%2==0 else None
                x=MP.observed(eye,t,frames,q)
                if frames is not None:stereo.append([t,readball(frames,rig)])
            g=base.get(x,q)
            # Teacher's generated intent does not flow to the physical opponent.
            goal=np.asarray(teacher.step(t,eye.eye,x,q,ref,g)) if not paid else g
            u=raw.wire(goal,ref,stride,lo,hi);r=a.exchange(u,MP.FAR_COMMAND)
            tx.append([t,None if x is None else x.tolist(),q.tolist(),ref.tolist(),u.tolist()])
            ref=np.clip(ref+stride*u,lo,hi)
            if not paid and any(e['kind']=='legal_return' and e['side']==1 for e in r[-1]['events']):
                paid=any(v['leg']==j0 and v['near_landed'] for v in a.point_placements()['delivered'])
            if paid and any(v['leg']==j0+1 for v in a.point_placements()['delivered']):
                answered=True;cut='actual-powered-reply';break
            if r[2] or r[3]:cut='native-end';break
    actual=next((o for o in a.point_placements()['delivered'] if o['leg']==j0),None)
    h=L.h.arrival(a.events,actual) if actual else None;equal=False
    if actual:
        q,b=actual['near_bounce'],s['case']['native_bounce']
        equal=(abs(q['time']-b['time'])<=1e-8 and all(np.allclose(q[k],b[k],rtol=0.,atol=tol)
               for k,tol in [('ball',1e-8),('velocity',1e-7),('spin',1e-6)]))
    r=dict(requested_planner_landing_x=float(intent),achieved_optical_departure=optical.describe(stereo,initial),
           received=bool(actual),native_exact_arrival=h,same_ball_with_tolerance=bool(equal),physical_touch=bool(actual and actual['near_contact']),
           actual_legal=paid,actual_powered_reply=answered,stop=cut,event_sha256=digest_json(a.events[before:]),
           physical_terminal_events=[x for x in a.events[before:] if x['kind'] in ('point','let','timeout','legal_return')],
           commands=tx,raw_stereo=stereo,planner_search_notes=teacher.notes[:])
    return r


def acquire(shard=0):
    p=seal();path=ROOT/f'acquisition-{shard}.json.gz'
    old=_read(path) if path.exists() else dict(protocol_sha256=_hash(PLAN),shard=shard,batches=[])
    ids={b['id'] for b in old['batches']}; docs=[_read(f) for f in TEACHER_SOURCES]
    selected=[r for j,r in enumerate(p['training']) if j%2==shard and r['id'] not in ids]
    if not selected:return old
    ready=docs[0]['ready']
    with batch.resources('mixed',ready) as (a,res,field):
        mentor=person(field)
        try:
            for item in selected:
                j=item['index'];d=docs[item['source']];card,row=d['cards'][j],d['rows'][j];start=process_time()
                with patch.object(batch,'public_at',history):
                    snapshots=batch.prepare(a,res,card,row,dict(item,role='mixed'),item['cases'])
                observed=[]
                for cut in item['cases']:
                    bank=snapshots[cut['tick']];r=[]
                    for intent in INTENTS:
                        eye,s=bank.restore(a,res[1]);record=suffix(a,res,eye,s,mentor,field,row['tt406']['sensor'],intent)
                        r.append(record)
                    observed.append(dict(case=cut,branches=r))
                    print('TT416 exact branch',item['id'],cut['leg'],[(z['actual_legal'],z['actual_powered_reply'],
                          z['achieved_optical_departure']['crossings']) for z in r],flush=True)
                old['batches'].append(dict(id=item['id'],cases=observed,actual_process_s=process_time()-start))
                _write(path,old)
        finally:mentor.close()
    return old


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','learn','play','acquire'));p.add_argument('--shard',type=int,default=0)
    arg=p.parse_args()
    if arg.stage=='seal':seal()
    elif arg.stage=='acquire':acquire(arg.shard)
    else:
        from .tt416_intent_policy import fit,play
        fit() if arg.stage=='learn' else play(('base','learned')[arg.shard])
