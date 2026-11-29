"""Match original native low-wing offers, then test paid motor-tube feedback."""
import argparse
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt37_opponent as partner
from . import tt46_continuous_season as season
from . import tt184_contact_basin as setup
from . import tt184_patch_corridor as corridor
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt37_opponent_audit import guarded
from .tt39_carry_joints import Carried
from .tt41_shallow_grip import GripClearance
from .tt55_midline_margin import physical_contacts
from .tt152_single_game_transfer import POST

mpc=setup.mpc
DT=setup.DT
MODES=('ordinary','locked','feedback')
OUT=setup.ROOT/'held.json.gz'
WITNESSES=setup.ROOT/'witnesses.json.gz'
INTERRUPTED=setup.ROOT/'partial-pulse-unavailable.json.gz'
PULSE=np.array([-.12,0.,.55,.30,0.])
PULSE_TICKS=5
AFTER=245


def law(spec):
    ordinary=partner.draw
    def issued(c,j,mode,rng):
        v,label=ordinary(c,j,mode,rng)
        if spec['type']!='redraw' or j!=spec['leg']:
            return v,label
        limits=np.asarray(partner.PROFILES[c.get('profile','reach')]).T
        changed=np.clip(np.asarray(v)+spec['target_delta'],*limits)
        if np.array_equal(v,changed) or label!='random':
            raise ValueError('Invalid single independent target perturbation')
        return tuple(changed),label
    return issued


def far_separated(a,k):
    hits=[e for e in a.events if e['kind']=='contact' and e['side']==-1]
    if len(hits)<k+1:return None
    t=hits[k]['time']
    return next((e for e in a.events if e['time']>=t and e['kind']=='separation'
                 and e['collider']=='rival_racket'),None)


def compare(all_runs,spec,old):
    if len(all_runs)!=len(MODES):
        raise ValueError('Incomplete matched comparison')
    a,b,c=all_runs
    if any(q['clearance']['penetration_samples'] or not q['clearance']['samples'] for q in all_runs):
        raise ValueError('Invalid CAD trajectory')
    if len({digest_json(q['matched']) for q in all_runs})!=1:
        raise ValueError('Same legal far impact and near bounce not reproduced')
    if len({q['prefix_sha256'] for q in all_runs})!=1:
        raise ValueError('Changed common native prefix')
    if len({digest_json(q['handoff']) for q in all_runs})!=1:
        raise ValueError('Shared realized body setup, public state or physical clock changed')
    if a['offer'] is None:
        raise ValueError('Scheduled powered partner did not legally deliver')
    if spec['type']!='redraw' and any(digest_json(a['offer'][k])!=digest_json(old[k]) for k in ('far_contact','near_bounce')):
        raise ValueError('Untouched natural delivery did not reproduce')
    if b['start']!=c['start']:
        raise ValueError('Feedback and locked controller start from different commands or observations')
    if b['start'] is not None:
        tick=b['start']['tick']
        if b['actions'][:tick+1]!=c['actions'][:tick+1]:
            raise ValueError('Locked and feedback differ before their first closed-loop decision')
        if a['actions'][:tick]!=c['actions'][:tick]:
            raise ValueError('Ordinary differed before the elective learned movement')
    if spec['type'] in ('untouched','routine') and any(q['handoff']['pulse_tick'] is not None for q in all_runs):
        raise ValueError('Untouched comparison received an experimental physical preparation')


def public_base(raw,home,inbound,x,q):
    base=home.copy()
    if x is not None and (x[4]<-.9 or inbound and x[1]<.50):
        u,conf=raw.get(x,q)
        if u is not None:base=home+conf*(u-home)
    return base


def own_state(t,a,q,dq,ref,x,tick=None):
    return dict(tick=t,q=q.tolist(),dq=dq.tolist(),ref=ref.tolist(),x=None if x is None else x.tolist(),
                pulse_tick=tick)


def stamp(eye):
    latest=eye.eye.latest
    return None if latest is None else latest.time


def diagnostics(a,side=1):
    ids=a._racket_ids[side]
    center=a.data.geom_xpos[ids].copy()
    n=a.data.geom_xmat[ids].reshape(3,3)[:,2].copy()
    delta=a.ball-center
    depth=float(delta@n)
    rad=float(np.linalg.norm(delta-depth*n))
    fillet=.020+a.model.geom_size[ids,1]
    gap=float(np.hypot(max(0.,abs(depth)-fillet),max(0.,rad-.077)))
    return dict(t=float(a.data.time),gap=gap,radial=rad,normal_gap=depth,
                physical_pv=np.r_[a.ball,a.velocity].tolist(),racket=center.tolist(),
                normal=n.tolist(),qdot=a.data.qvel[a._near_dofs].tolist())


def fresh(raw,coverage,held):
    with patch.object(mpc,'Fragments',lambda f,e:Carried(f,e,practice=[setup.course.PRACTICE],held=held)):
        obj=season.Player(mpc.BANK,raw,variant='elastic',budget=28,coverage=coverage)
    file=POST.with_suffix('.npz')
    manifest=_read(POST)
    with np.load(file) as data:serial=int(data['serial'])
    setup.course.resume(obj,file,dict(manifest,rows=[None]*(serial-len(manifest['rows']))+manifest['rows']))
    return obj


def single(a,res,ordinary,tracker,home,spec,card,source,mode):
    cam,rig,stride,lo,hi=res
    target=spec['leg'];old=setup.target_offer(source,target)
    archived_request=source['placements']['requested'][target]
    redraw=spec['type']=='redraw'
    a.launch(source['shot'],card=card); a.partner.reset(seed=card['seed'])
    ordinary.begin()
    eye=mpc.Vision(rig,a.control_dt,raw=True)
    eye.eye=mpc.LearnedOptics(eye.eye,setup.course.OPTIC)
    hist=deque(maxlen=2)
    actions=[];contacts=[];trace=[];physical=[];preview=[]
    start=None;handoff=None;tube=None;program=None;cut=None
    pulse_at=None;inbound=False;expiry=False;clock=None
    done=cap=False;request_check=False;active_tick=None
    safe=GripClearance(a.model,stock=True)
    expect_law=law(spec)
    prefix=None; neutral=None; diagnostic_end=False
    with patch.object(partner,'draw',expect_law),physical_contacts(a,contacts):
        for t in range(a.max_steps):
            x,q,dq=setup.observe(eye,t,cam,a,hist)
            ref=a.data.ctrl[a._arm_ids[1][2]].copy()
            if redraw and not request_check and a.data.time>=archived_request['time_s']-1.e-8:
                first=[e for e in source['events'] if e['time']<=archived_request['time_s']+1.e-8]
                observed=[e for e in a.events if e['time']<=archived_request['time_s']+1.e-8]
                if digest_json(first)!=digest_json(observed) or a.partner.requests[:target]!=source['placements']['requested'][:target]:
                    raise ValueError('Assigned redraw changed the verified pre-request native prefix')
                request_check=True
            if cut is None and far_separated(a,target) is not None and (redraw or a.rival_returns>=target+1):
                cut=t;clock=float(a.data.time);prefix=digest_json(a.events)
                if not redraw:
                    verify=[e for e in source['events'] if e['time']<=clock+1.e-8]
                    if digest_json(verify)!=prefix:
                        raise ValueError('Exact archived motor prefix stopped matching natural flight')
                if redraw and not request_check:
                    raise ValueError('Cannot perturb an unverified original prefix')
                guarded(a,safe)
            inbound |= x is not None and x[4]<-.9 and x[1]<-.9
            if cut is None:
                if t>=len(source['actions']):break
                u=source['actions'][t]
                ordinary.engine.observe(t,eye.eye,q,ref.copy())
                if x is not None and x[4]<-.9:ordinary.samples.append(np.r_[x,q[:5]])
                else:ordinary.samples.clear()
            else:
                if t>=cut+AFTER:break
                desire=ordinary.step(t,eye.eye,x,q,ref,public_base(ordinary.raw,home,inbound,x,q))
                u=np.clip((np.clip(desire,lo,hi)-ref)/stride,-.8,.8)
                if redraw and pulse_at is None and x is not None and x[4]<-2.25 and -.70<x[1]<-.49:
                    pulse_at=t
                if redraw and pulse_at is not None and pulse_at<=t<pulse_at+PULSE_TICKS:
                    if mode!='neutral':
                        pulse=PULSE.copy()*np.array([spec['prep_sign'],1.,1.,spec['prep_sign'],1.])
                        u[:5]=np.clip(u[:5]+pulse,-.8,.8)
                ready=not redraw or (pulse_at is not None and t>=pulse_at+PULSE_TICKS)
                if ready and handoff is None:
                    handoff=own_state(t,a,q,dq,ref,x,pulse_at)
                    if mode=='neutral':
                        neutral=handoff
                        diagnostic_end=True
                        break
                if ready and mode in MODES[1:]:
                    if tube is None and (tube:=corridor.choose(x,tracker.tubes)) is not None:
                        y=np.r_[q[:5],dq[:5],ref[:5]]
                        program=tracker.locked(y,x,tube)
                        active_tick=t
                        start=own_state(t,a,q,dq,ref,x,pulse_at)
                        start.update(tube_x=tube.x_lane,tube_height=tube.height,first_rate=program[0].tolist(),
                                     exposures=stamp(eye),program=program.tolist())
                    if program is not None and not expiry:
                        i=t-active_tick
                        if len(program)<=i or x is not None and x[4]>.9:
                            expiry=True
                        else:
                            y=np.r_[q[:5],dq[:5],ref[:5]]
                            live=x is not None and x[4]<-1.0
                            dynamic=None
                            if live:
                                move,info=tracker.controls(y,x,tube)
                                dynamic=info
                            # One frozen nominal sequence; live owns no future state beyond its clock.
                            u[:5]=program[i] if mode=='locked' or i==0 or not live else move
                            trace.append(dict(tick=t,stamp=stamp(eye),x=None if x is None else x.tolist(),
                                q=q.tolist(),dq=dq.tolist(),ref=ref.tolist(),locked=program[i].tolist(),
                                actual=u[:5].tolist(),current_corridor=dynamic))
                if a._last_hitter==-1 and a._received_bounce and -1.90<a.ball[1]<-.74:
                    physical.append(diagnostics(a))
                if t<=cut+65 and x is not None:
                    preview.append(dict(tick=t,stamp=stamp(eye),x=x.tolist(),q=q.tolist(),dq=dq.tolist()))
            if not np.isfinite(u).all() or np.max(np.abs(u))>.800000001:
                raise ValueError('Unexpected actuator authority')
            actions.append(np.asarray(u).tolist())
            _,_,done,cap,_=a.exchange(u,mpc.FAR_COMMAND)
            if cut is not None and a._cad_violations:
                raise ValueError(f'Invalid CAD penetration on {spec["release"]}/{mode}: {a.clearance_result()}')
            if done or cap or a.rival_returns>=target+2:break
    p=a.point_placements()
    if cut is None or len(p['requested'])<=target:
        raise ValueError('Native partner never issued the scheduled delivery')
    for j,v in enumerate(p['requested']):
        if v['target']!=list(expect_law(card,j,'random',None)[0]):
            raise ValueError('Illegal partner draw was observed after marked intervention')
    if redraw and {k:v for k,v in p['requested'][target].items() if k!='target'} != {k:v for k,v in archived_request.items() if k!='target'}:
        raise ValueError('The altered on-body partner did not receive the exact original request context')
    event=list(a.events)
    offers=p['delivered']
    offer=offers[target] if len(offers)>target else None
    result=audit(event,opening_side=1)
    paid=bool(offer and offer['near_landed'])
    if paid!=(result['learner']>target):
        raise ValueError('Leg mark changed relative to the independent rule audit')
    answered=bool(paid and len(offers)>target+1 and offers[target+1]['near_bounce'])
    near=None if not offer else offer['near_contact']
    departure=next((e for e in event if near is not None and e['time']>=near['time'] and
                    e['kind']=='separation' and e['collider']=='learner_racket'),None)
    face=next((v for v in contacts if near is not None and v['side']==1 and
               abs(v['time_s']-near['time'])<1.e-8),None)
    if (near is None)!=(face is None):
        raise ValueError('No native face-pressure reading for actual racket contact')
    measured=a.clearance_result()
    if measured['samples']!=round((float(a.data.time)-clock)/a.model.opt.timestep):
        raise ValueError('Every changed physical integration step must have CAD evidence')
    if mode=='neutral':
        if not diagnostic_end or neutral is None:
            raise ValueError(f'No matched neutral warm-body setup (pulse_tick={pulse_at}, usable_public={len(preview)}, terminal={event[-1]["kind"]})')
        return dict(setup=neutral,clearance=measured,request=p['requested'][target],prefix_sha256=prefix)
    if handoff is None:
        raise ValueError('Did not obtain a valid common setup clock')
    same=None if not offer else {k:offer[k] for k in ('far_contact','near_bounce','target')}
    closest=min(physical,key=lambda v:v['gap'],default=None)
    tstop=near['time'] if near is not None else (closest['t'] if closest is not None else t*DT)
    changes=[v for v in trace if v['tick']*DT<=tstop and
             np.linalg.norm(np.asarray(v['actual'])-v['locked'])>1.e-7]
    current=[v for v in trace if v['tick']*DT<=tstop and v['current_corridor'] is not None]
    closest_controller=min(current,key=lambda v:abs(v['tick']*DT-tstop),default=None)
    n=len({v['stamp'] for v in changes if v['stamp'] is not None})
    return dict(mode=mode,actions=actions,events=event,placements=p,score=result,native_return=paid,
                actual_answer=offers[target+1] if answered else None,offer=offer,
                departure=departure,hit_geometry=face,closest_ball_blade=closest,
                arrival_tick=round(tstop/DT,2),closest_controller=closest_controller,
                prefix_sha256=prefix,cut_tick=cut,handoff=handoff,matched=same,clearance=measured,
                start=start,trace=trace,pre_contact_corrected=len(changes),corrected_exposures=n,
                early_public=preview,motor=a.motor_audit(),terminal=event[-1],
                finished=bool(done or cap or answered))


def run():
    plan=setup.seal()
    capture=_read(setup.CAPTURE)
    bound=dict(protocol=_hash(setup.PLAN),capture=_hash(setup.CAPTURE),bank=_hash(POST),
               bank_npz=_hash(POST.with_suffix('.npz')),tracker='_'.join((_hash(Path(__file__)),
               _hash(Path(corridor.__file__)))),pulse=PULSE.tolist(),pulse_ticks=PULSE_TICKS,
               untouched_prefix='exact commands until the recorded legal near bounce, verified before all three actors act',
               pulse_gate='first public p_y in (-.70,-.49), v_y < -2.25 after the established common far prefix',
               setup_minimum=[.040,.35],closed_min_updates=3)
    if not capture['complete'] or capture['protocol']!=bound['protocol']:
        raise ValueError('Paid source cue corpus is not yet certified')
    if OUT.exists():
        out=_read(OUT)
        if out['bound']!=bound:raise ValueError('Cannot resume a changed physical comparison')
    elif INTERRUPTED.exists():
        old=_read(INTERRUPTED)
        same={k:v for k,v in old['bound'].items() if k!='tracker'}
        if same!={k:v for k,v in bound.items() if k!='tracker'} or old['bound']['tracker'].split('_')[1]!=_hash(Path(corridor.__file__)):
            raise ValueError('Pilot physics or learned actor changed across the invalid comparison')
        out=dict(bound=bound,cases=old['cases'],cpu_s=old['cpu_s'],invalid_cases=[old['invalid']],
                 archived_incomplete=_hash(INTERRUPTED))
    else:out=dict(bound=bound,cases=[],invalid_cases=[],cpu_s=0.)
    old_cpu=out['cpu_s'];elapsed=process_time()
    held={z['release'] for z in plan['held']}
    coverage=season.fresh.shot.Coverage(_read(season.fresh.RISK))
    with setup.enabled():
        ordinary=None
        try:
            for spec in plan['held'][len(out['cases'])+len(out['invalid_cases']):]:
                ready,card,row=setup.case_read(spec);home=np.asarray(ready)
                if ordinary is None:
                    with mpc.centered(ready):
                        with np.load(mpc.BANK) as f:raw=mpc.DeepField(f,'local')
                        ordinary=fresh(raw,coverage,held)
                with mpc.centered(ready):
                    a=mpc.arena()
                    try:
                        res=mpc.resources(a)
                        tracker=corridor.Tracker(a,capture)
                        neutral=single(a,res,ordinary,tracker,home,spec,card,row,'neutral') if spec['type']=='redraw' else None
                        modes=[single(a,res,ordinary,tracker,home,spec,card,row,k) for k in MODES]
                        compare(modes,spec,setup.target_offer(row,spec['leg']))
                        pert=None
                        if neutral is not None:
                            expect=modes[0]['handoff']
                            original=neutral['setup']
                            if (expect['tick'],expect['pulse_tick'])!=(original['tick'],original['pulse_tick']):
                                raise ValueError('Neutral and moving body were not evaluated at same clock')
                            qdiff=np.linalg.norm(np.asarray(expect['q'])-original['q'])
                            dqdif=np.linalg.norm(np.asarray(expect['dq'])-original['dq'])
                            if qdiff<bound['setup_minimum'][0] or dqdif<bound['setup_minimum'][1]:
                                raise ValueError('The assigned setup failed to produce a genuinely different attained body')
                            pert=dict(q_norm=float(qdiff),dq_norm=float(dqdif),neutral=neutral)
                        out['cases'].append(dict(spec=spec,modes=modes,attained_body_contrast=pert))
                        out.update(cpu_s=old_cpu+process_time()-elapsed,complete=len(out['cases'])+len(out['invalid_cases'])==len(plan['held']))
                        _write(OUT,out)
                        print(spec['release'],spec['type'],[(v['mode'],v['native_return'],
                              bool(v['actual_answer']),v['pre_contact_corrected']) for v in modes],flush=True)
                    except ValueError as err:
                        out['invalid_cases'].append(dict(spec=spec,error=str(err)))
                        out.update(cpu_s=old_cpu+process_time()-elapsed,
                                   complete=len(out['cases'])+len(out['invalid_cases'])==len(plan['held']))
                        _write(OUT,out)
                        print(spec['release'],'ABORTED',str(err),flush=True)
                    finally:a.close()
        finally:
            if ordinary is not None:ordinary.close()


def verify():
    p=_read(OUT)
    if not p.get('complete') or p.get('invalid'):raise ValueError('The physical gate is incomplete')
    prior=_read(WITNESSES) if WITNESSES.exists() else dict(held_sha256=_hash(OUT),rows=[])
    if prior['held_sha256']!=_hash(OUT):raise ValueError('Witness source changed')
    done={(r['release'],r['mode']) for r in prior['rows']}
    with setup.enabled():
        for case in p['cases']:
            spec=case['spec'];ready,card,row=setup.case_read(spec)
            for r in case['modes']:
                rid=spec['release'];mode=r['mode']
                if (rid,mode) in done or not r['actual_answer']:continue
                with mpc.centered(ready):
                    a=mpc.arena(width=64,height=48)
                    try:
                        a.launch(row['shot'],card=card);a.partner.reset(seed=card['seed'])
                        safe=GripClearance(a.model,stock=True)
                        with patch.object(partner,'draw',law(spec)):
                            for t,u in enumerate(r['actions']):
                                if t==r['cut_tick']:guarded(a,safe)
                                a.exchange(u,mpc.FAR_COMMAND)
                        pr=a.point_placements()['delivered']
                        if (digest_json(a.events)!=digest_json(r['events']) or
                            digest_json(pr[spec['leg']+1])!=digest_json(r['actual_answer']) or a.clearance_result()!=r['clearance']):
                            raise ValueError('Independent non-policy replay failed native legality, reply or CAD')
                        prior['rows'].append(dict(release=rid,leg=spec['leg'],mode=mode,clearance=a.clearance_result(),
                             native_legal=audit(a.events,opening_side=1),actual_following_offer=pr[spec['leg']+1]))
                        _write(WITNESSES,prior)
                    finally:a.close()
    prior['complete']=True
    _write(WITNESSES,prior)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('held','verify'))
    {'held':run,'verify':verify}[p.parse_args().stage]()
