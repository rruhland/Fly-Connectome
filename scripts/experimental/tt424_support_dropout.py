"""Physically teach a short correction at the direct pupil's actual first support loss."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt420_supported_goal as support, tt420_replication as repeated, tt416_intent_practice as old
from . import tt416_rate_repair as repair, tt416_intent_policy as goals
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt424_support_dropout')
PLAN=ROOT/'protocol.json'
PRACTICE=ROOT/'actual-pulses.json.gz'
SCAN=ROOT/'public-dropouts.json'
L,G,MP=old.L,old.G,old.MP
SOURCES=(support.ROOT/'support-first.json.gz',repeated.ROOT/'support-first.json.gz')
FIRST_TICKS=6
CAP=125
SEED=4241203
# This is an observation-only teaching eligibility envelope, not a
# near actor command gate. Retain enough time for physically withdrawing.
TEACHABLE_Y=(-1.27,-.49)
STOP_SCOUT=(4,2) # entrenched pupil miss, prior paid retention


def new_actor():
    with np.load(repair.MODEL) as a,np.load(goals.MODEL) as g:return Meter(dict(a),dict(g))


class Meter(support.SupportFirst):
    def command(self,x,q,ref,stride,lo,hi):
        self.lookup=None;self.incumbent=None
        original=self.base.command
        def pupil0(*a,**kw):
            u,z,p=original(*a,**kw)
            self.incumbent=u.copy();return u,z,p
        def observe(tree,data,z):
            u,d=repair_rate(tree,data,z);self.lookup=(float(d),z.copy())
            return u,d
        with patch.object(self.base,'command',pupil0),patch.object(repair,'rate_at',observe):
            u,k,s=super().command(x,q,ref,stride,lo,hi)
        self.real_change=float(np.max(abs(u-self.incumbent)))
        return u,k,s


repair_rate=repair.rate_at


def replay_public(row, actor, rails, max_tick=None):
    """Same pupil's flowing public observation history, no simulator observations."""
    actor.begin()
    taps=row['tt386']['sensor'];q=rails
    for j,(tick,x,enc,ref,_) in enumerate(taps):
        if max_tick is not None and j>=max_tick:break
        if tick!=j:raise ValueError('Saved player clock shifted')
        u,_,_=actor.command(None if x is None else np.array(x),np.array(enc),np.array(ref),*q)
        error=float(np.max(abs(u-row['actions'][j])))
        if error>1e-10:raise ValueError(f'Original causal policy cannot reproduce command at {j}: {error}')
        yield tick, x, actor.lookup, actor.real_change


def public_at(_role,row):
    packets=row['tt386']['sensor']
    return (np.asarray([x[1] if x[1] is not None else np.full(6,np.nan) for x in packets]),
            np.asarray([x[2] for x in packets]),np.asarray([x[3] for x in packets]))


def reobserve(doc,rails,source_index):
    items=[];scored=0;meter=Counter()
    for index,(card,row) in enumerate(zip(doc['cards'],doc['rows'],strict=True)):
        a=new_actor();r=list(replay_public(row,a,rails))
        scored+=row['score']['learner']
        for b in row['placements']['delivered']:
            j=b['leg'];prior=b['far_contact'];start=int(np.ceil(prior['time']/MP.DT))
            end_b=next((p for p in row['placements']['delivered'] if p['leg']==j+1),None)
            finish=int(np.ceil(end_b['far_contact']['time']/MP.DT)) if end_b else len(r)
            last=False;run=0;active=0;first=None
            seen=0
            for i,x,d,c in r[start:finish]:
                if x is None or not (x[4]<-.9 and -1.6<x[1]<-.46) or d is None:
                    if run:run=0;active=0
                    continue
                seen+=1
                inside=d[0]<=1.85
                if inside:
                    run+=1;active+=c>.02
                else:
                    if run>=2 and active and first is None:
                        first=dict(tick=i,packet=x,distance=d[0],previous_supported_clocks=run,previous_changed_clocks=active)
                    run=active=0
            meter['actual_legal_offers']+=1;meter['observed_actuator_queries']+=bool(seen)
            if first is None:continue
            stamp=first['tick']*MP.DT;q0=b['near_contact']
            in_time=bool(TEACHABLE_Y[0]<first['packet'][1]<TEACHABLE_Y[1])
            # Native grading below is audit only. Selection does not look at the
            # true time of touch, which could be altered by the correction.
            obtained=bool(q0 and q0['time']<=stamp)
            meter['first_support_losses']+=1;meter['visually_teachable']+=in_time
            items.append(dict(source=source_index,index=index,id=card['id'],leg=j,**first,teachable=in_time,
                              original_touch_before_public_cut=obtained,prior_actual_paid=bool(b['near_landed']),
                              prior_actual_answered=bool(b['near_landed'] and end_b),actual_arrival=L.h.arrival(row['events'],b),
                              far_strike_time_s=prior['time'],native_bounce=b['near_bounce']))
    return items,meter,scored


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('A sealed public stream or pupil has changed')
        return p
    ROOT.mkdir(exist_ok=True,parents=True)
    docs=[_read(x) for x in SOURCES]
    from .tt391_residual_direct import rails
    r=rails();cases=[];stats=[]
    for j,d in enumerate(docs):
        p,m,s=reobserve(d,r,j);cases.extend(p);stats.append(dict(scan_by=dict(m),actual_arm_returns=s))
    _write(SCAN,dict(roles=stats,all_lost=cases))
    enrolled=[];used=set()
    for paid,count in zip((False,True),STOP_SCOUT,strict=True):
        q=sorted((x for x in cases if x['teachable'] and x['prior_actual_paid']==paid),
                  key=lambda x:digest_json([SEED,x['id'],x['leg']]))
        for s in q:
            if s['id'] in used:continue
            enrolled.append(s);used.add(s['id'])
            if sum(e['prior_actual_paid']==paid for e in enrolled)==count:break
    files=[Path(__file__).resolve().relative_to(Path.cwd()),Path(support.__file__),support.PLAN,repair.MODEL,goals.MODEL,
           repair.FIT,L.PLAN,old.SOURCE,G.weights(old.SOURCE),Path(old.batch.__file__),SCAN,*SOURCES]
    p=dict(schema='tt424-exact-first-rate-support-loss-tuition',pins={str(p):_hash(p) for p in files},
           cases=enrolled,plant_run_clocks=FIRST_TICKS,maximum_full_continue_clocks=CAP,
           trigger='An immutable log from a genuinely autonomous support-first TT420 context. The first rejected local rate '
             'after at least two supported clocks on the same physically received ball and one actual rate change >.02. '
             'Require only the current visible inward optical cue be in the prespecified teaching distance (no native '
             'touch clock drives the actor). Grade factual prior outcome separately for missed-reception and paid controls.',
           intervention='From the achieved real camera/referee/encoder state and the exact prefix pupil, let the '
             'ordinary acquired stock teacher physically control at most six 60-Hz clocks, using the pupil command as '
             'its unchanged default. Then withdraw completely and resume the same direct pupil with the actual prevailing '
             'public reference/encoders and truly executed previous command. No held launch train. Retain no authority, '
             'coached-only hit, untouched, late, far faults and censored outcomes separately.',
           move_on='Require at least two materially changed true previously failed balls, physically hit after real '
             'withdrawal and producing actual legal return + powered answer, no lost powered control. If insufficient, '
             'do not add or promote a new retention rule, or expand the scout on these failures.',
           fresh_residue_if_needed=1)
    _write(PLAN,p)
    print('TT424 public scans',stats,'enrolled',[(c['id'],c['leg'],c['tick'],c['prior_actual_paid'],
             round(c['packet'][1],3)) for c in enrolled],flush=True)
    return p


def after(a,d,eye,s,actor,teacher,source):
    cam,rig,stride,lo,hi=d;cut=s['case'];t0=s['t'];ref=s['ref'].copy();j0=cut['leg']
    occupied=list(replay_public(source,actor,d[2:],max_tick=t0))
    # The teacher only warms nominal actuator dynamics from actual public
    # encoders/references. The restored live plant is never supplied as input.
    history=source['tt386']['sensor'];w=history[max(0,t0-13):t0]
    teacher.begin();teacher.next=t0
    for j,(_,_,q,ref0,_) in enumerate(w):
        teacher.engine.propagate(j,np.array(q),np.array(ref0))
    if w:teacher.engine.previous=np.array(w[-1][2])
    before=len(a.events);logs=[];phot=[];stop='censored-bound';paid=False;powered=False
    for t in range(t0,t0+CAP):
        if t==t0:q,x=s['q'],s['x']
        else:
            q=a.joints.copy();frames=cam.capture() if t%2==0 else None;x=MP.observed(eye,t,frames,q)
            if frames is not None:phot.append([t,old.readball(frames,rig)])
        uu,key,phase=actor.command(x,q,ref,stride,lo,hi);u=uu.copy();teaching=t<t0+FIRST_TICKS
        if teaching:
            goal=teacher.step(t,eye.eye,x,q,ref,np.clip(ref+stride*uu,lo,hi))
            u=old.raw.wire(goal,ref,stride,lo,hi)
        # Store real history, not the pupil's rejected proposal during the pulse.
        actor.sense.u1=u[:5].copy()
        logs.append(dict(tick=t,near_teacher=teaching,x=None if x is None else x.tolist(),q=q.tolist(),
                          reference=ref.tolist(),pupil_signed=uu.tolist(),actual_signed=u.tolist(),
                          rate_key=None if actor.lookup is None else actor.lookup[1].tolist(),
                          rate_distance=None if actor.lookup is None else actor.lookup[0]))
        v=a.exchange(u,MP.FAR_COMMAND);ref=np.clip(ref+stride*u,lo,hi)
        if not paid and any(e['kind']=='legal_return' and e['side']==1 for e in v[-1]['events']):
            paid=any(z['leg']==j0 and z['near_landed'] for z in a.point_placements()['delivered'])
        if paid and any(z['leg']==j0+1 for z in a.point_placements()['delivered']):
            stop='actual-powered-answer';powered=True;break
        if v[2] or v[3]:stop='natural-end';break
    z=next((z for z in a.point_placements()['delivered'] if z['leg']==j0),None)
    ident=L.h.arrival(a.events,z) if z else None
    if ident!=cut['actual_arrival']:raise ValueError('Different physical receipt even before comparing touch')
    contact=z['near_contact'];changed=[q['tick'] for q in logs if q['near_teacher'] and
                   np.max(abs(np.asarray(q['pupil_signed'])-q['actual_signed']))>.02]
    physically_unassisted=bool(contact and contact['time']>(t0+FIRST_TICKS)*MP.DT+1e-9)
    return dict(authorized_help_clocks=FIRST_TICKS,pulse_changed_clocks=changed,original_receipt=ident,
                actual_touch=contact,actual_paid=bool(paid),actual_powered=bool(powered),
                physical_contact_after_withdrawal=physically_unassisted,stop=stop,
                picked_before_teacher=actor.trace[:],actual_public_goal_departure=old.optical.describe(phot,t0),
                physical_events=a.events[before:],event_sha256=digest_json(a.events[before:]),
                near_planner_training_only=teacher.notes[:],actual_commands=logs)


def run():
    p=seal();doc=_read(PRACTICE) if PRACTICE.exists() else dict(protocol_sha256=_hash(PLAN),cases=[])
    if doc['protocol_sha256']!=_hash(PLAN):raise ValueError('Changed tuition protocol')
    done={b['id'] for b in doc['cases']};docs=[_read(x) for x in SOURCES]
    if not p['cases']:return doc
    with old.batch.resources('mixed',docs[0]['ready']) as (a,res,field):
        ment=old.person(field)
        try:
            for b in p['cases']:
                if b['id'] in done:continue
                r=docs[b['source']];card,row=r['cards'][b['index']],r['rows'][b['index']];time=process_time()
                with patch.object(old.batch,'public_at',public_at):
                    snap=old.batch.prepare(a,res,card,row,dict(id=b['id'],role='mixed'),[b])[b['tick']]
                eye,s=snap.restore(a,res[1]);out=after(a,res,eye,s,new_actor(),ment,row)
                doc['cases'].append(dict(case=b,intervention=out,cpu_s=process_time()-time))
                _write(PRACTICE,doc)
                print('TT424 actual short correction',b['id'],b['leg'],len(out['pulse_changed_clocks']),out['physical_contact_after_withdrawal'],
                      b['prior_actual_paid'],out['actual_paid'],out['actual_powered'],flush=True)
        finally:ment.close()
    return doc


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__);ap.add_argument('role',choices=('seal','run'));k=ap.parse_args().role
    seal() if k=='seal' else run()
