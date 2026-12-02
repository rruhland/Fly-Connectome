"""Execute the same known achieved goal from exact training snaps, teacher withdrawn."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt416_intent_practice as t, tt416_intent_policy as learned
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

PLAN=t.ROOT/'on-source-plan.json'
SHARDS=[t.ROOT/f'acquisition-{i}.json.gz' for i in (0,1)]


def seal():
    p=t.seal();f=learned.fit()
    if PLAN.exists():return _read(PLAN)
    available={}
    for shard in SHARDS:
        for r in _read(shard)['batches']:
            for c in r['cases']:
                case=c['case'];variant=c['branches'][1]
                if (case['factual_prior_paid'] and variant['actual_legal'] and variant['actual_powered_reply']
                        and learned.descriptor(variant['achieved_optical_departure']) is not None):
                    available[(r['id'],case['leg'])]=(case,str(shard))
    chosen=[];seen=set()
    for wing in 'lmr':
        ids=sorted((i for i in available if available[i][0]['bucket'][0]==wing),
                   key=lambda a:digest_json(['on-source sealed by receipt space',*a]))
        for key in ids:
            if key[0] in seen:continue
            case,path=available[key];chosen.append(dict(id=key[0],leg=key[1],path=path,case=case,role_index=1));seen.add(key[0])
            if sum(x['case']['bucket'][0]==wing for x in chosen)==2:break
    if len(chosen)!=6:raise ValueError('Cannot preassign independent memo cases in both wings and middle')
    v=dict(shape='tt416-in-support-physical-diagnostic-v1',sources={str(k):_hash(k) for k in (t.PLAN,learned.FIT,learned.MODEL,*SHARDS)},
           cases=chosen,comparison='Actual recorded central-intent lesson (all real paid and answered) vs the frozen TT416 pupil '
             'continuing that same physical input at the same attained servo state. Force the exact actual measured optical goal only '
             'for this reproduction diagnostic. Save actual human-free payout, far answer, measured departure, near touch and '
             'off-trajectory errors. Compare closed-loop movement vs one-step readout on teacher-visited public states. '
             'No teacher or future action drives any pupil step; no change to the original fresh held examination.')
    _write(PLAN,v);print('TT416 exact on-source cases',[(x['id'],x['leg'],x['case']['bucket']) for x in chosen],flush=True);return v


def initialize(actor,goal):
    actor.begin()
    actor.receiving=True
    actor.selected=goal.copy()


def divergence(branch,commands):
    old=branch['commands'];upto=min(len(old),len(commands))
    c=np.asarray([a[4] for a in commands[:upto]])-np.asarray([a[4] for a in old[:upto]])
    eq=np.linalg.norm(np.asarray([a[2] for a in commands[:upto]])-np.asarray([a[2] for a in old[:upto]]),axis=1)
    window=next((j for j,q in enumerate(old) if q[0]>=branch['achieved_optical_departure']['clock']),upto)
    indexes=np.flatnonzero(np.max(abs(c),axis=1)>.02)
    first=int(indexes[0]) if len(indexes) else None
    return dict(first_clock_above_dot02=first,active_control_median_norm=float(np.median(np.linalg.norm(c[:window],axis=1))),
                actual_q_l2_after_six_rad=float(eq[min(6,upto-1)]), max_q_l2_pre_optical_reversal=float(np.max(eq[:window],initial=0.)))


def direct_suffix(a,res,eye,s,actor,goal,branch):
    cam,rig,stride,lo,hi=res;t0=s['t'];ref=s['ref'].copy();j0=s['case']['leg'];start=len(a.events)
    initialize(actor,goal);tx=[];photos=[];stop='cap';paid=False;answered=False
    for j in range(t0,t0+t.LIMIT):
        q,x=(s['q'],s['x']) if j==t0 else (a.joints.copy(),None)
        if j!=t0:
            frames=cam.capture() if j%2==0 else None;x=t.MP.observed(eye,j,frames,q)
            if frames is not None:photos.append([j,t.readball(frames,rig)])
        u,k,sign=actor.command(x,q,ref,stride,lo,hi)
        tx.append([j,None if x is None else x.tolist(),q.tolist(),ref.tolist(),u.tolist()])
        r=a.exchange(u,t.MP.FAR_COMMAND);ref=np.clip(ref+stride*u,lo,hi)
        if not paid and any(e['kind']=='legal_return' and e['side']==1 for e in r[-1]['events']):
            paid=any(x['leg']==j0 and x['near_landed'] for x in a.point_placements()['delivered'])
        if paid and any(x['leg']==j0+1 for x in a.point_placements()['delivered']):
            stop='powered-answer';answered=True;break
        if r[2] or r[3]:stop='native-end';break
    offer=next((o for o in a.point_placements()['delivered'] if o['leg']==j0),None)
    actual=None if not offer else t.L.h.arrival(a.events,offer)
    if actual!=s['case']['actual_arrival']:raise ValueError('On-source different actual incoming')
    return dict(legal=paid,powered=answered,stop=stop,actual_touch=bool(offer and offer['near_contact']),
                exact_actual_arrival=actual,delta_vs_first_teacher=divergence(branch,tx),
                achieved=t.optical.describe(photos,t0),actual_commands=tx,events_sha256=digest_json(a.events[start:]),
                actual_event_tail=[x for x in a.events[start:] if x['kind'] in ('point','legal_return','timeout','let')],
                runtime_meter=dict(actor.calls))


def one_step(actor,goal,branch,limits):
    """Measure taught and fitted commands on identical actual pre-action inputs."""
    initialize(actor,goal);stride,lo,hi=limits; err=[]; z=[]
    for tick,x,q,ref,u in branch['commands']:
        if tick>=branch['achieved_optical_departure']['clock']:break
        pred,_,_=actor.command(None if x is None else np.asarray(x),np.asarray(q),np.asarray(ref),stride,lo,hi)
        delta=np.asarray(pred)-u;err.append(delta);z.append([tick,pred.tolist()])
    a=np.asarray(err);g=np.linalg.norm(a,axis=1);return dict(rows=len(a),first_actual_command_error_l2=float(g[0]),
          width_actual_command_rmse=float(np.sqrt(np.mean(a*a))),first_six_command_rms=float(np.sqrt(np.mean(a[:6]*a[:6]))),
          later_issue_rows=z)


def run(role='frozen'):
    p=seal();name=t.ROOT/f'on-source-{role}.json.gz';history=_read(name) if name.exists() else dict(plan=_hash(PLAN),physical=[])
    old={q['id'] for q in history['physical']};d=[_read(x) for x in t.TEACHER_SOURCES]
    with np.load(learned.MODEL) as x:params=dict(x)
    build=lambda:learned.Probe(params)
    if role=='interpolation':
        from .tt416_rate_repair import build_interp,Repaired
        state=build_interp(d)
        build=lambda:Repaired(state)
    with t.batch.resources('mixed',d[0]['ready']) as (a,res,field):
        for r in p['cases']:
            i=r['id']
            if i in old:continue
            case=r['case'];doc=d[case['source']];card,row=doc['cards'][case['index']],doc['rows'][case['index']]
            sample=next(x for x in _read(Path(r['path']))['batches'] if x['id']==i)
            receipt=next(s for s in sample['cases'] if s['case']['leg']==r['leg'])['branches'][r['role_index']]
            goal=learned.descriptor(receipt['achieved_optical_departure'])/learned.GOAL_SCALE
            with patch.object(t.batch,'public_at',t.history):
                check=t.batch.prepare(a,res,card,row,dict(r,role='mixed'),[case])[case['tick']]
            eye,s=check.restore(a,res[1]);probe=build()
            err=one_step(probe,goal,receipt,res[2:])
            result=direct_suffix(a,res,eye,s,probe,goal,receipt)
            history['physical'].append(dict(id=i,leg=r['leg'],goal=goal.tolist(),teacher=receipt['achieved_optical_departure'],
                                              originally_legal=receipt['actual_legal'],pupil=result,public_one_step=err))
            _write(name,history)
            print('TT416 on exact source',role,i,r['leg'],result['legal'],result['powered'],result['achieved']['crossings'],
                  'openloop RMS',err['width_actual_command_rmse'],flush=True)
    return history


if __name__=='__main__':
    one=ArgumentParser(description=__doc__);one.add_argument('role',choices=('frozen','interpolation'));run(one.parse_args().role)
