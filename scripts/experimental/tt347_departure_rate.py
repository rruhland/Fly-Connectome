"""Paid public motion goals on matched real touched and paid departures."""
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import mujoco

from . import (tt302_original_stereo_replay as stereo, tt341_headless_prefix as shared,
               tt344_endpoint_mpc as old, tt344_forward_control as m, tt347_rate_endpoints as bench)
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=bench.ROOT
PLAN=ROOT/'physical-protocol.json'
ACQUIRED=ROOT/'paid-goals.json'
CASES=((3397,2,'touched_fault'),(10400,11,'touched_fault'),(10871,15,'touched_fault'),(6723,0,'paid_control'))
ROLES=('stock','forward_q','forward_q_rate')
SCALE=np.array([.070,.080,.055,.75,.90,1.10])
RADIUS=1.8
PADDLE_TAIL=2
FAR_TIMEOUT=180
DT=m.DT


def paid_events(messages):
    """Only public legal score messages, in source clock order."""
    for a,b,c in zip(messages,messages[1:],messages[2:]):
        if (a[0],b[0],c[0])==(-1,1,-1):
            yield a[1],b[1],c[1]


def acquire(p):
    """Every public paid observation with an optically supported outgoing arc."""
    goals=[];counts=[];pins={}
    for source in p['train']:
        data=old.inverse.streams(source);path=data['f'];raw=_read(path)
        pins[str(path)]=_hash(path)
        turns=list(paid_events(data['score_messages']))
        pts={v['tick']:np.asarray(v['point']) for v in raw['stereo_exposures'] if v['point'] is not None}
        cues=[v['observer'] for v in stereo.classify(raw) if v['observer']['kind']=='observed_deflection']
        n=0
        for a,b,c in turns:
            q=[g for g in cues if a<g['time_s']<g['available_s']<b and g['outbound'][1]>2.]
            if not q:continue
            g=min(q,key=lambda v:v['time_s']);k=int(round(g['time_s']/DT));rel=g['time_s']%DT
            if not (1<=k<len(data['q'])):continue
            j=g['before_ticks'][-1];span=g['time_s']-j*DT
            if not 0.<span<=.071:continue
            vel=np.asarray(g['incoming']);acc=stereo.prior_echo.acceleration(vel)
            position=pts[j]+span*vel-.5*span*span*acc
            xyv=np.r_[position,vel]
            target=data['q'][k,:5];rate=(target-data['q'][k-1,:5])/DT
            if np.linalg.norm(rate)<.35:continue
            goals.append(dict(source=source['id'],actual_public_success=[a,b,c],optical_echo_s=g['time_s'],
                              encoder_tick=k,incoming=xyv.tolist(),target_q=target.tolist(),target_rate=rate.tolist(),
                              prior_exposure_tick=j,source_phase_seconds=rel,observed_outgoing=g['outbound']))
            n+=1
        counts.append(dict(release=source['id'],paid_answered_intervals=len(turns),optical_deflections=len(cues),goals=n))
    return dict(goals=goals,counts=counts,pins=pins)


def projection(x,depth):
    """Approximate short-horizon receive phase from the current public optic fit."""
    v=x[3:];g=stereo.prior_echo.acceleration(v)
    t=(depth-x[1])/v[1]
    for _ in range(2):
        t-=(x[1]+v[1]*t+.5*g[1]*t*t-depth)/(v[1]+g[1]*t)
    return t,np.r_[x[:3]+t*v+.5*t*t*g,v+t*g]


def opportunity(x,now,prev,goals):
    if (not np.isfinite(x).all() or not -.1>x[1]>-1.35 or x[4]>=-1.05
            or x[2]<=.784):return None,[]
    if prev is None or not np.isfinite(prev).all() or prev[4]>=-1.05:return None,[]
    # Guard unobserved bounce. Any role is triggered only after the public
    # legal receiving bounce and a plausible post-bounce observer state.
    if x[2]<.85 and x[5]<.15:return None,[]
    best=[]
    for k,g in enumerate(goals):
        f=np.asarray(g['incoming']);t,u=projection(x,f[1]);h=int(round(t/DT))
        if not 6<=h<=12 or u[2]<.82:continue
        z=np.asarray(g['target_q']);qgap=float(np.linalg.norm(z-now))
        err=float(np.linalg.norm((u-f)/SCALE))
        if not np.isfinite(err):continue
        # An archival target beyond an ordinary angular move is not an option.
        best.append(dict(k=k,h=h,eta=float(t),projected=u.tolist(),optical_distance=err,joint_gap_rad=qgap,
                         rank=err+.25*qgap/.35,admissible=err<=RADIUS and qgap<=.065*h))
    good=[g for g in best if g['admissible']]
    return (min(good,key=lambda g:g['rank']) if good else None),best


def recv_window(data,leg):
    # The evaluation asks which *one incoming offer* is being compared. The
    # treatment uses only the ordinal and time of public official messages.
    here=[s[1] for s in data['score_messages'] if s[0]==-1]
    return int(np.ceil(here[leg]/DT-1.e-8))


def activate(data,leg,goals):
    start=recv_window(data,leg)
    options=[]
    for k in range(start,min(len(data['x']),start+28)):
        x=data['x'][k]
        if np.isfinite(x).all() and x[4]>.9:break
        g,c=opportunity(x,data['q'][k,:5],data['x'][k-1],goals)
        if c:options.append(dict(tick=k,nearest=min(c,key=lambda v:v['rank'])))
        if g is not None:
            return dict(tick=k,x=x.tolist(),previous_x=data['x'][k-1].tolist(),
                        current_q=data['q'][k].tolist(),goal=goals[g['k']],selected=g,from_public_bounce=start),options
    return None,options


def native_original(data,leg):
    # Evaluation-only known record. It never enters the public goal, trigger,
    # learned response, branch policy, or native replay stop decision.
    o=next(v for v in data['row']['placements']['delivered'] if v['leg']==leg)
    j=next(i for i,v in enumerate(data['row']['events']) if v==o['near_contact'])
    e=data['row']['events']
    s=next(x for x in e[j:] if x['kind']=='separation' and x['collider']=='learner_racket')
    return dict(attained_touch=True,paid=bool(o['near_landed']),separation=s,near_contact=e[j],incoming=o['receive_line'])


def seal():
    p=old.checked();acq=acquire(p)
    ROOT.mkdir(parents=True,exist_ok=True)
    if ACQUIRED.exists() and _read(ACQUIRED)!=acq:raise ValueError('Paid public acquisition changed')
    if not ACQUIRED.exists():_write(ACQUIRED,acq)
    cases=[]
    for ident,leg,label in CASES:
        data=old.held_stream({'id':ident});selected,options=activate(data,leg,acq['goals'])
        ev=native_original(data,leg)
        if ev['paid']!=(label=='paid_control'):raise ValueError('Original fixed control not as assigned')
        cases.append(dict(id=ident,leg=leg,label=label,card=data['card'],opportunities=options,
                          activation=selected,baseline_native_verification_only=ev))
    static=(old.PLAN,old.FIT,old.ROOT/'retro-results.json',ACQUIRED,bench.PLAN,Path(__file__),Path(stereo.__file__))
    s=dict(schema='tt347-physical-paid-pose-with-rate-ablation-v1',cases=cases,roles=list(ROLES),
           pins={**acq['pins'],**{str(f):_hash(f) for f in static}},
           donor='Fit uses unchanged TT344 all-transition response. Goals from all the separate TT339 training releases '
                 'whose public official near/far messages and actor-selected optical deflections were readable. '
                 'Use public fitted deflection phase and own near-time encoder q/dq. Awarded echo can influence only future shots. '
                 'No native ball/paddle contact, privileged timing, release identity as a matching feature, or exact plant predictor.',
           trigger='From public previous/current inward camera estimates after the public far legal incoming bounce, '
                   'find a phase within 6–12 clocks of a paid demonstrated depth; pick smallest incoming-state distance '
                   'among admissible demonstrated phases. The first qualifying current sensor sample triggers one fixed target. '
                   'Only the actual recorded prefix precedes it; no stale source camera values are consumed after divergence. '
                   'If too far or too late, retain case as not attempted. No choice by anticipated or measured scoring.',
           distance_scale=SCALE.tolist(),radius=RADIUS,
           controls='The same encoder feedback loop uses pose and signed rate, or exactly drops the rate term. Two-clock '
                    'tail continues its final normalized command, then holds the actual commanded reference until native '
                    'referee resolution or powered far legal return. Stock uses original ordinary actions. Same start, '
                    'goal, actuator rails, and time. No exact simulator in learner response.',
           gate='Strong mechanism witness requires a real own legal landing and real powered far legal answer for '
                'the touched failure under q+rate but not q-only, plus preserved paid control. Compare separately '
                'actual near separation, approach geometry and actual encoder tracking. No population promotion.')
    if PLAN.exists() and _read(PLAN)!=s:raise ValueError('Fixed physical treatment changed')
    if not PLAN.exists():_write(PLAN,s)
    print('TT347 paid public goals',len(acq['goals']),[(c['id'],None if c['activation'] is None else
          (c['activation']['tick'],c['activation']['selected']['h'],c['activation']['goal']['source'])) for c in cases],flush=True)
    return s


def contact_audit(a,location):
    """Detached state receipt at real contact, never read by the actor."""
    gi=a._racket_ids[1];d=a.data
    center=d.geom_xpos[gi].copy();axes=d.geom_xmat[gi].reshape(3,3).copy()
    local=axes.T@(location-center);direction=axes[:,2]
    vel=np.empty(6)
    mujoco.mj_objectVelocity(a.model,d,mujoco.mjtObj.mjOBJ_GEOM,gi,vel,0)
    face=vel[3:]+np.cross(vel[:3],location-center)
    jac=[np.zeros((3,a.model.nv)) for _ in range(2)]
    mujoco.mj_jac(a.model,d,jac[0],jac[1],location,int(a.model.geom_bodyid[gi]))
    joint_rate=np.asarray([d.qvel[int(a.model.jnt_dofadr[int(a.model.actuator_trnid[j,0])])]
                           for j in a._arm_ids[1][2]])
    return dict(seconds=float(d.time),q=a.joints.tolist(),actual_joint_dq=joint_rate.tolist(),
                blade_center=center.tolist(),face_normal=direction.tolist(),radial_m=float(np.linalg.norm(local[:2])),
                face_xyz_m=local.tolist(),paddle_linear_mps=vel[3:].tolist(),paddle_angular_rad_s=vel[:3].tolist(),
                contact_surface_velocity_mps=face.tolist(),face_normal_component_mps=float(face@direction),
                jacobian_qvel_check=(jac[0]@d.qvel).tolist())


def child(case,data,role,W,a,stride,limits,reference):
    g=case['activation'];k,h=g['tick'],g['selected']['h'];watch=[];phases=[]
    tick=k;terminal=None;paid_at=None;answered_at=None;signed=[];solves=[]
    ref=reference.copy();q_prev=data['q'][k-1].copy();last=data['u'][k-1].copy()
    target=np.asarray(g['goal']['target_q']);rate=np.asarray(g['goal']['target_rate']);ready=np.asarray(data['doc']['ready'])[:5]
    old_contact=a._racket_contact;origin=shared.state(a);initial=len(a.events);n_seen=initial

    def record(side,location,incoming):
        if side==1 and paid_at is None:
            watch.append(contact_audit(a,np.asarray(location)))
        return old_contact(side,location,incoming)

    with patch.object(a,'_racket_contact',record), (patch.object(m,'RATE_SCALE',float('inf')) if role=='forward_q' else nullcontext()):
        for j in range(FAR_TIMEOUT):
            now=a.joints.copy()
            if role=='stock':
                if tick>=len(data['u']):break
                if not np.array_equal(now,data['q'][tick]):raise ValueError('Stock original encoder tape did not replay exactly')
                u=data['u'][tick].copy()
            else:
                u=np.zeros_like(last)
                if j<h:
                    t,w=process_time(),perf_counter()
                    future,_=m.select(W,now[:5],(now[:5]-q_prev[:5])/DT,ref[:5],last[:5],target,rate,
                                      ready,stride[:5],limits[0][:5],limits[1][:5],h-j)
                    solves.append([process_time()-t,perf_counter()-w])
                    u[:5]=np.clip(future[0],-.8,.8)
                    u[5]=data['u'][k-1,5]
                elif j<h+PADDLE_TAIL:
                    u=last.copy()
            if j==h:
                rate_error=((now[:5]-q_prev[:5])/DT)-rate
                terminal=dict(tick=tick,q=now[:5].tolist(),rate=((now[:5]-q_prev[:5])/DT).tolist(),
                              rms_q=old.rms(now[:5]-target),rms_dq=old.rms(rate_error))
            if j<=h+PADDLE_TAIL:
                phases.append(dict(tick=tick,q=now.tolist(),reference=ref.tolist(),dq=((now-q_prev)/DT).tolist()))
            q_prev=now;last=u.copy()
            ref=np.clip(ref+stride*u,*limits)
            _,_,done,trunc,_=a.exchange(u,np.zeros(5));tick+=1
            signed.append(u.tolist())
            for e in a.events[n_seen:]:
                if e['kind']!='legal_return':continue
                if e['side']==1 and paid_at is None:paid_at=e
                if e['side']==-1 and paid_at is not None and answered_at is None:answered_at=e
            n_seen=len(a.events)
            if done or trunc or answered_at is not None:break
    out=a.events[initial:]
    touched=next((e for e in out if e['kind']=='contact' and e['side']==1),None)
    sep=next((e for e in out if e['kind']=='separation' and e['collider']=='learner_racket'),None)
    return dict(role=role,id=case['id'],initial_native_sha256=origin,end_native_sha256=shared.state(a),
                start_tick=k,finish_tick=tick,terminal=terminal,touched=touched,separated=sep,
                paid=paid_at,powered_answer=answered_at,contact_geometry_audit=watch,endpoint_motion=phases,
                solver_cpu_wall_s=solves,actions_after_shared_prefix=signed,events=a.events,placements=a.point_placements(),
                planner_sha256=digest_json(a.partner.reports))


def run():
    shared.check_worker()
    p=seal();folder=ROOT/'departures';folder.mkdir(exist_ok=True)
    endpoint=_read(ROOT/'endpoint-results.json')
    if endpoint['protocol_sha256']!=_hash(bench.PLAN) or endpoint['eligible']<5:
        raise ValueError('Independent moving encoder results must finish first')
    with np.load(old.FIT,allow_pickle=False) as z:W=z['all']
    rec=[]
    for c in p['cases']:
        f=folder/f'{c["id"]}.json';g=c['activation']
        if g is None:
            rec.append(dict(id=c['id'],leg=c['leg'],label=c['label'],applied=False,
                            reason='no contemporary adequately supported optical goal in time and joint range'))
            continue
        if f.exists():
            r=_read(f)
            if r['protocol_sha256']!=_hash(PLAN):raise ValueError('Closed treatment changed')
        else:
            data=old.held_stream(c);results={};tic={}
            ct,wt=process_time(),perf_counter()
            with shared.prefix(dict(tick=g['tick']),data) as args:
                a=args[0];origin=shared.state(a)
                if not np.array_equal(a.joints,data['q'][g['tick']]):raise ValueError('Did not restore same exact encoder state at public handoff')
                for role in ROLES:
                    results[role],tic[role]=shared.serial_child(child,c,data,role,W,*args)
                    if origin!=shared.state(a) or results[role]['initial_native_sha256']!=origin:
                        raise ValueError('Did not start each physical response at one native state')
            ct=process_time()-ct+sum(v['user_s']+v['system_s'] for v in tic.values());wt=perf_counter()-wt
            s=results['stock'];ev=data['row']['events'];ini=c['baseline_native_verification_only']
            if s['events']!=ev[:len(s['events'])] or s['touched']!=ini['near_contact'] or s['separated']!=ini['separation'] or (
                    (s['paid'] is not None)!=ini['paid']) or (s['actions_after_shared_prefix']!=data['u'][g['tick']:s['finish_tick']].tolist()):
                raise ValueError('Matched baseline commands, events or signed original departure did not reissue exactly')
            if ini['paid'] and s['powered_answer'] is None:
                raise ValueError('Matched already paid own motion has no powered answer')
            r=dict(id=c['id'],leg=c['leg'],protocol_sha256=_hash(PLAN),roles=results,stock_exact=True,
                   inclusive_cpu_s=ct,inclusive_wall_s=wt,children=tic)
            _write(f,r)
        summary={role:dict(touched=z['touched'] is not None,paid=z['paid'] is not None,actual_far_answer=z['powered_answer'] is not None,
                          separation_mps=z['separated']['velocity'] if z['separated'] else None,
                          terminal=z['terminal'],measured_radial_mm=1000*z['contact_geometry_audit'][0]['radial_m'] if z['contact_geometry_audit'] else None,
                          measured_y_speed_mps=z['contact_geometry_audit'][0]['contact_surface_velocity_mps'][1]
                                if z['contact_geometry_audit'] else None) for role,z in r['roles'].items()}
        rec.append(dict(id=c['id'],leg=c['leg'],label=c['label'],applied=True,receipt_sha256=_hash(f),
                        outcomes=summary,inclusive_cpu_s=r['inclusive_cpu_s']))
        print('TT347 actual',c['id'],summary,flush=True)
    saves=[r['id'] for r in rec if r['label']=='touched_fault' and r['applied'] and
                          r['outcomes']['forward_q_rate']['actual_far_answer'] and not r['outcomes']['forward_q']['actual_far_answer']]
    kept=all(r['applied'] and r['outcomes']['forward_q_rate']['actual_far_answer'] for r in rec if r['label']=='paid_control')
    body=dict(protocol_sha256=_hash(PLAN),endpoint_result_sha256=_hash(ROOT/'endpoint-results.json'),assigned=len(rec),
              treated=sum(r['applied'] for r in rec),rows=rec,paid_preserved=kept,rate_only_powered_saves=saves,
              joint_hypothesis_and_physical_witness=bool(endpoint['rate_hypothesis_supported'] and saves and kept))
    _write(ROOT/'physical-results.json',body)
    return body


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','run'))
    {'seal':seal,'run':run}[cli.parse_args().stage]()
