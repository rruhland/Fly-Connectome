"""Matched actual scored suffixes for an antithetic temporal direct-joint residual."""
from argparse import ArgumentParser
from collections import deque
from copy import deepcopy
from dataclasses import is_dataclass
from pathlib import Path
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt199_joint_feedback as t
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt44_paired_credit import State,copyable
from .tt29_endurance import audit
from .tt37_opponent import draw
from .tt40_long_low import same_trace
from .tt54_training_speedups import enabled

MP,COURSE,SEASON=t.MP,t.COURSE,t.SEASON
OUT=t.ROOT/'native-short.json.gz';HELD=t.ROOT/'held-full.json.gz'


def attrs(o,skip=()):
    return {k:deepcopy(v) for k,v in vars(o).items() if k not in skip and (copyable(v) or isinstance(v,(deque,t.History)))}


class Fork:
    def __init__(self,a,actor,eye,tick,x,ref,seen,log,photos):
        self.plant=State(a);self.eye=deepcopy(eye);self.tick=tick;self.x=x.copy();self.ref=ref.copy();self.seen=seen
        self.prefix=deepcopy(log);self.photos=photos;self.agent=attrs(actor)
        en=actor.engine;self.engine=attrs(en,('tracker',));self.twin=State(en.twin)
        self.body=mujoco.MjData(en.body_model);mujoco.mj_copyData(self.body,en.body_model,en.body_state)
        self.forcerange=en.body_model.actuator_forcerange.copy()

    def restore(self,a,actor,theta):
        self.plant.restore(a);self.twin.restore(actor.engine.twin)
        actor.__dict__.update(deepcopy(self.agent));actor.engine.__dict__.update(deepcopy(self.engine))
        en=actor.engine;mujoco.mj_copyData(en.body_state,en.body_model,self.body)
        en.body_model.actuator_forcerange[:]=self.forcerange
        eye=deepcopy(self.eye);en.tracker=eye.eye;actor.theta=np.asarray(theta).copy()
        return eye,self.x.copy(),self.ref.copy(),self.seen


def resources(a,home,cards):
    cam,rig,*limits=MP.resources(a)
    with np.load(MP.BANK) as f:raw=MP.DeepField(f,'local')
    cov=SEASON.fresh.shot.Coverage(_read(SEASON.fresh.RISK));active={c['id'] for c in cards}
    with patch.object(MP,'Fragments',lambda b,e:COURSE.Carried(b,e,practice=[COURSE.PRACTICE],held=active)):
        actor=t.Feedback(MP.BANK,raw,variant='elastic',budget=28,coverage=cov)
    actor.ready=np.asarray(home);actor.limits=limits
    COURSE.resume(actor,SEASON.CARRY.with_suffix('').with_suffix('.npz'),_read(SEASON.CARRY))
    return actor,raw,cam,rig


def command(a,raw,actor,eye,tick,x,ref,sensed):
    q=a.joints
    if x is not None and x[4]<-.9 and x[1]<-.90:sensed=True
    home=actor.ready;goal=home
    if x is not None and (x[4]<-.9 or (sensed and x[1]<.50)):
        ix,conf=raw.get(x,q)
        if ix is not None:goal=home+conf*(ix-home)
    desired=actor.step(tick,eye.eye,x,q,ref,goal)
    stride,lo,hi=actor.limits;u=t.command(desired,ref,stride,lo,hi);sent=np.clip(ref+u*stride,lo,hi)
    _,_,done,capped,_=a.exchange(u,MP.FAR_COMMAND)
    return u.tolist(),sent,sensed,done or capped


def prefix(a,actor,raw,cam,rig,c,shot):
    a.launch(shot,card=c);a.partner.reset(seed=c['seed']);a.sample_clearance(False)
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,COURSE.OPTIC)
    actor.theta=np.zeros(t.SHAPE);actor.begin()
    ref=actor.ready.copy();sensed=False;log=[];photos=0
    for tick in range(160):
        if tick%2==0:f=cam.capture();photos+=1
        else:f=None
        x=MP.observed(eye,tick,f,a.joints)
        if t.envelope(x)>0. and a.rival_contacts==1 and not any(e['kind']=='contact' and e.get('side')==1 for e in a.events):
            return Fork(a,actor,eye,tick,x,ref,sensed,log,photos)
        u,ref,sensed,terminal=command(a,raw,actor,eye,tick,x,ref,sensed);log.append(u)
        if terminal:break
    return None


def offered(p):
    o=p['delivered'];n=o[0] if o else None
    return dict(paid=bool(n and n['near_landed']),touch=bool(n and n['near_contact']),
                answered=bool(n and n['near_landed'] and len(o)>1 and o[1]['near_bounce']))


def suffix(a,actor,raw,cam,entry,c,theta):
    eye,x,ref,seen=entry.restore(a,actor,theta);log=entry.prefix.copy();photos=0
    for tick in range(entry.tick,entry.tick+155):
        if tick!=entry.tick:
            if tick%2==0:
                f=cam.capture();photos+=1
            else:f=None
            x=MP.observed(eye,tick,f,a.joints)
        cmd,ref,seen,done=command(a,raw,actor,eye,tick,x,ref,seen);log.append(cmd)
        if done or a.rival_returns>=2:break
    p=a.point_placements()
    if any(z['draw']!='random' or z['target']!=list(draw(c,j,'random',None)[0]) for j,z in enumerate(p['requested'])):
        raise ValueError('Changed continuously randomized physical opponent')
    o=offered(p);control=[m for m in actor.features_log if m['tick']>=entry.tick];y=[m for m in control if m['changed']]
    hit=p['delivered'][0]['near_contact'] if p['delivered'] else None
    pre=[m for m in y if hit is None or m['tick']*MP.DT<hit['time']]
    v=np.asarray([np.asarray(k['actual'])[:5]-np.asarray(k['baseline_same_state'])[:5] for k in y]);on=y[0]['tick'] if y else None
    if on is not None and p['delivered'] and p['delivered'][0]['near_contact'] and on*MP.DT>=p['delivered'][0]['near_contact']['time']:
        raise ValueError('Only a post-contact movement changed on this trial')
    return dict(**o,actions=log,events=a.events.copy(),placements=p,branch_clock=entry.tick,
                actual_issued=y,first_residual=on,rms_rate_effect=float(np.sqrt(np.mean(v*v))) if len(v) else 0.,
                changed_ticks=len(y),changed_precontact_ticks=len(pre),actual_photos=photos,active_feedback_ticks=len(control),
                runtime_tail_controls=len(log)-entry.tick,stock_bank=actor.priors.digest())


def baseline(row,old):
    n=len(row['actions']);expected=[e for e in old['events'] if e['time']<=n*MP.DT+1.e-8]
    if row['actions']!=old['actions'][:n] or digest_json(row['events'])!=digest_json(expected):
        raise ValueError('Zero residual or snapshot broke literal ordinary parity')


def matched(test,zero):
    x=zero['placements']['delivered'][0];y=test['placements']['delivered'][0]
    keys=('far_contact','near_bounce','target'); exact=all(x[k]==y[k] for k in keys)
    if any(not same_trace(x[k],y[k]) for k in keys):
        _write(t.ROOT/'native-mismatch.json.gz',dict(zero=zero,test=test))
        raise ValueError('Matched natural input changed beyond the ordinary archived trace tolerance')
    first=next((j for j,(a,b) in enumerate(zip(test['actions'],zero['actions'])) if a!=b),None)
    if first is not None:
        gate=first*MP.DT
        if digest_json([e for e in test['events'] if e['time']<=gate+1.e-8])!=digest_json([e for e in zero['events'] if e['time']<=gate+1.e-8]):
            raise ValueError('Actions differed after an already divergent actual plant state')
    test['first_different_action']=first;test['same_input']=True;test['incoming_binary_exact']=exact
    if not exact:test['matched_float_boundary']=dict(zero={k:x[k] for k in keys},actual={k:y[k] for k in keys})


def short_cases(plan,selection,matrices,pilot_rows=None):
    src=_read(t.SOURCE);ready=src['ready'];cards=src['cards'];chosen=[cards[x['index']] for x in selection]
    full=[]
    with enabled(),MP.centered(ready):
        a=MP.arena();actor,raw,cam,rig=resources(a,ready,chosen)
        try:
            for item in selection:
                wall=process_time(); idx=item['index'];card=cards[idx];orig=src['rows'][idx]
                entry=prefix(a,actor,raw,cam,rig,card,orig['shot']);old=next((r for r in (pilot_rows or []) if item['id']==r['case']['id']),None)
                if entry is None:
                    yield dict(case=item,card=card,eligible=False,arms={});continue
                record=dict(case=item,card=card,eligible=True,shared_prefix_photos=entry.photos,
                            shared_prefix_controls=entry.tick,arms={} if not old else old['arms'].copy())
                if 'zero' not in record['arms']:
                    row=suffix(a,actor,raw,cam,entry,card,np.zeros(t.SHAPE));baseline(row,orig);record['arms']['zero']=row
                zero=record['arms']['zero']
                for name,w in matrices:
                    if name in record['arms']:continue
                    r=suffix(a,actor,raw,cam,entry,card,w);matched(r,zero);record['arms'][name]=r
                record['cpu_s']=process_time()-wall
                print('TT199 case',item['id'],entry.tick,[(x,y['paid'],y['answered'],y['changed_ticks'],round(y['rms_rate_effect'],4))
                        for x,y in record['arms'].items()],round(record['cpu_s'],2),flush=True)
                yield record
        finally:
            actor.close()
            if cam.renderer._gl_context:cam.renderer._gl_context.make_current()
            cam.close();a.close()


def store(book,field,r):
    if field not in book:book[field]=[]
    previous=[x for x in book[field] if x['case']['id']!=r['case']['id']]
    book[field]=[*previous,r];_write(OUT,book)


def distinct(record,names):
    return record['eligible'] and all(record['arms'][key]['first_different_action'] is not None
            and record['arms'][key]['changed_precontact_ticks']>=4
            and t.LIMITS[0]<=record['arms'][key]['rms_rate_effect']<=t.LIMITS[1]
            for key in names)


def utility(x):return float(x['paid'])+.40*float(x['answered'])


def freeze_policy(practice,sigma,probes):
    g=np.zeros(t.SHAPE); n=0; detail=[]; rescued=set()
    for k,d in enumerate(probes):
        scores=[];reg=False;new=[]
        for r in practice:
            if not r['eligible']:continue
            arms=r['arms']; p,m,z=(arms[x] for x in (f'p{k}',f'm{k}','zero'))
            # A genuine gain may open learning, but no orientation that lost a
            # previously paid routine can contribute the estimated direction.
            if r['case']['role']=='paid routine' and (utility(p)<utility(z) or utility(m)<utility(z)):reg=True
            scores.append(utility(p)-utility(m))
            if not z['paid'] and (p['answered'] or m['answered']):new.append(r['case']['id'])
        accepted=bool(scores and not reg)
        if accepted:
            g+=float(np.mean(scores))*d/(2*sigma);n+=1;rescued.update(new)
        detail.append(dict(direction=k,positive_minus_negative=scores,routine_regression=reg,contributes=accepted))
    if n:g/=n
    length=float(np.linalg.norm(g));theta=(.65*sigma*np.sqrt(t.WIDTH))*g/max(length,1.e-12)
    admissible=bool(rescued and length>1.e-10)
    return theta,detail,sorted(rescued),admissible


def short(mode):
    p=t.checked();cal=_read(t.OFFLINE)
    if cal['protocol']!=_hash(t.PLAN) or not cal['gate']:raise ValueError('No virtual observation authority')
    probes=np.asarray(p['directions']); sigma=cal['sigma']; matrices=[(f'{sign}{k}',sg*sigma*v) for k,v in enumerate(probes) for sign,sg in (('p',1.),('m',-1.))]
    book=_read(OUT) if OUT.exists() else dict(protocol=_hash(t.PLAN))
    if book['protocol']!=_hash(t.PLAN):raise ValueError('Risky unregistered resumption')
    if mode=='pilot':
        for r in short_cases(p,[p['practice'][0],p['practice'][-1]],matrices[:2]):store(book,'pilot',r)
        book['pilot_gate']=all(distinct(x,('p0','m0')) for x in book['pilot'])
        _write(OUT,book);print('TT199 actual authority',book['pilot_gate'],flush=True)
    elif mode=='train':
        if not book.get('pilot_gate'):raise ValueError('Did not establish actual direct-control authority')
        for r in short_cases(p,p['practice'],matrices,pilot_rows=book.get('practice',[])+book.get('pilot',[])):store(book,'practice',r)
        th,diag,new,g=freeze_policy(book['practice'],sigma,probes)
        _write(t.POLICY,dict(protocol=_hash(t.PLAN),training_sha256=_hash(OUT),theta=th.tolist(),
                           directions=diag,practice_new_answered_releases=new,open_local=g))
        print('TT199 practice gate',g,new,diag,flush=True)
    else:
        d=_read(t.POLICY)
        if not d['open_local']:raise ValueError('No physically scored antithetic practice contrast')
        for r in short_cases(p,p['local_check'],[('learned',np.asarray(d['theta']))]):store(book,'local',r)
        eligible=[r for r in book['local'] if r['eligible']]
        new=[r['case']['id'] for r in eligible if r['arms']['learned']['answered'] and not r['arms']['zero']['paid']]
        loss=[r['case']['id'] for r in eligible if r['arms']['zero']['paid'] and not r['arms']['learned']['paid']]
        book['local_gate']=bool(new and not loss and len(eligible)==len(p['local_check']))
        book['local_new_paid']=new;book['local_lost_paid']=loss;_write(OUT,book)
        print('TT199 local gate',book['local_gate'],new,loss,flush=True)


def held():
    p=t.checked();q=_read(OUT);d=_read(t.POLICY)
    if not q.get('local_gate') or not d.get('open_local'):raise ValueError('Independent local gate failed')
    old=_read(t.SOURCE);ready=old['ready'];cards=[r['card'] for r in p['held_full']]
    result=_read(HELD) if HELD.exists() else dict(protocol=_hash(t.PLAN),policy=_hash(t.POLICY),rows=[])
    with enabled(),MP.centered(ready):
        a=MP.arena();actor,raw,cam,rig=resources(a,ready,cards)
        try:
            for i,r in enumerate(p['held_full'][len(result['rows']):],len(result['rows'])):
                pair={};order=('zero','learned') if i%2==0 else ('learned','zero')
                for mode in order:
                    actor.theta=np.zeros(t.SHAPE) if mode=='zero' else np.asarray(d['theta'])
                    v=MP.play(a,cam,rig,*actor.limits,ready,r['card'],r['shot'],raw,actor,COURSE.OPTIC,'frozen',240)
                    if any(z['draw']!='random' or z['target']!=list(draw(r['card'],j,'random',None)[0]) for j,z in enumerate(v['placements']['requested'])):
                        raise ValueError('Changed full-law preparation')
                    v['observed_motor_residuals']=[q for q in actor.features_log if q['changed']];pair[mode]=v
                result['rows'].append(dict(card=r['card'],arms=pair));result['complete']=len(result['rows'])==len(cards);_write(HELD,result)
                print('TT199 full',r['card']['id'],pair['zero']['score']['learner'],pair['learned']['score']['learner'],flush=True)
        finally:
            actor.close()
            if cam.renderer._gl_context:cam.renderer._gl_context.make_current()
            cam.close();a.close()


if __name__=='__main__':
    pa=ArgumentParser(description=__doc__);pa.add_argument('mode',choices=('pilot','train','local','held'))
    x=pa.parse_args().mode;held() if x=='held' else short(x)
