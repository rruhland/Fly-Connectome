"""Center a paid, moving paddle plane using public own-body geometry and rate control."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
from time import perf_counter,process_time
from unittest.mock import patch

import numpy as np
from scipy.optimize import brentq,least_squares,lsq_linear

from . import tt347_departure_rate as base
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import BladeIK
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt355_centered_departure')
PLAN=ROOT/'protocol.json'
TARGETS=ROOT/'targets.json'
RESULT=ROOT/'results.json'
DT=base.DT
RIM=.076
FACE_OFFSET=.024
MAX_SHIFT=.104
MAX_REPOSE=.32
TICK_UNCERTAINTY=DT/2
MIN_CLOSURE=.95
MAX_ANGLE_DEG=8.
MAX_SPEED_CHANGE=.24


def public_flight(x,seconds):
    v=x[3:];a=base.stereo.prior_echo.acceleration(v)
    return x[:3]+v*seconds+.5*a*seconds**2,v+a*seconds


def angle(n,v):
    return float(np.rad2deg(np.arccos(np.clip(n@v,-1.,1.))))


def gap_radius(ball,center,normal):
    off=ball-center
    axial=float(off@normal)
    return axial,float(np.linalg.norm(off-normal*axial))


def moving_plane(ik,x,q,rate,old_h):
    """Infer a meeting time with the *donor's moving plane*, not its fixed y depth."""
    def evaluate(s):
        goal=q+(s-old_h*DT)*rate
        p,n,J,N=ik.pose(goal,jacobian=True)
        ball,v=public_flight(x,s)
        return gap_radius(ball,p,n)[0]-FACE_OFFSET,goal,p,n,J,N,ball,v
    steps=np.arange(5.5,12.51,1)*DT
    for f,g in zip(steps,steps[1:]):
        if evaluate(f)[0]>=0 and evaluate(g)[0]<=0:
            t=float(brentq(lambda s:evaluate(s)[0],f,g,xtol=2.e-6))
            a,qh,p,n,J,N,b,v=evaluate(t)
            closure=float(-(v-J@rate)@n-(b-p)@(N@rate))
            if closure>=MIN_CLOSURE:return t,closure,qh,p,n,J,N,b,v
    return None


def terminal_shift(ik,q,shift,n,center,lo,hi):
    low=np.maximum(lo,q-MAX_REPOSE)
    high=np.minimum(hi,q+MAX_REPOSE)
    start=np.clip(q,low+1e-7,high-1e-7)
    target=center+shift
    # Retain axial placement and both signed face angles, with a small local prior.
    def fun(t):
        p,f=ik.pose(t)
        return np.r_[p-target,.24*(f-n),.015*(t-start)]
    def jac(t):
        _,_,x,F=ik.pose(t,jacobian=True)
        return np.r_[x,.24*F,.015*np.eye(5)]
    sol=least_squares(fun,start,jac=jac,bounds=(low,high),max_nfev=18,ftol=1e-5,gtol=1e-6)
    return sol.x,ik.pose(sol.x,jacobian=True),sol.nfev


def transfer_rate(J,N,target_linear,target_normal,rate):
    A=np.r_[J/.18,N/.95,np.eye(5)*.13]
    b=np.r_[target_linear/.18,target_normal/.95,rate*.13]
    opt=lsq_linear(A,b,bounds=(-4.16,4.16),max_iter=20)
    return opt.x


def choice(q,rate,h,x,ik,lo,hi):
    meeting=moving_plane(ik,x,q,rate,h)
    if meeting is None:return dict(admit=False,reason='no steeply approaching moving front plane in 6–12-clock interval')
    t,closure,at,p,n,J,N,ball,v=meeting
    desired=ball-p-n*((ball-p)@n);dist=float(np.linalg.norm(desired));clock=int(round(t/DT))
    shift=desired*min(1.,MAX_SHIFT/max(1.e-12,dist))
    donor=at+(clock*DT-t)*rate
    c,normal,j0,n0=ik.pose(donor,jacobian=True)
    tangent=shift-normal*(normal@shift)
    target,(pos,f,L,G),iters=terminal_shift(ik,donor,tangent,normal,c,lo,hi)
    velocity=transfer_rate(L,G,j0@rate,n0@rate,rate)
    error=angle(normal,f)
    slide=float(np.linalg.norm(L@velocity-j0@rate))
    def views(goal,u):
        vals=[]
        for seconds in (t-TICK_UNCERTAINTY,t,t+TICK_UNCERTAINTY):
            a,b=ik.pose(goal+(seconds-clock*DT)*u)
            p,v=public_flight(x,seconds)
            g,r=gap_radius(p,a,b)
            vals.append(dict(seconds=float(seconds),axial_m=g,radial_m=r))
        return vals
    raw=views(donor,rate);fixed=views(target,velocity)
    good=max(s['radial_m'] for s in fixed)
    gain=max(s['radial_m'] for s in raw)-good
    admitted=bool(good<=.061 and error<=MAX_ANGLE_DEG and slide<=MAX_SPEED_CHANGE and
                  gain>=.010 and abs(fixed[1]['axial_m']-FACE_OFFSET)<.022)
    return dict(admit=admitted,h=clock,issue_requested=admitted,relative_moving_crossing_s=t,positive_closure_mps=closure,
                input_tt347_h=h,untranslated_q=donor.tolist(),requested_q=target.tolist(),requested_joints_dq=velocity.tolist(),
                translated_center_m=(pos-c).tolist(),raw_inplane_required_m=dist,nominal_raw=raw,nominal_translated=fixed,
                radial_improvement_m=float(gain),strongest_radial_with_bracket_m=float(good),normal_deg=error,
                signed_normal=f.tolist(),expected_world_launch_mps=(L@velocity).tolist(),
                source_world_launch_mps=(j0@rate).tolist(),world_speed_error_mps=slide,ik_iterations=int(iters))


def seal():
    old=_read(base.PLAN);measured=_read(base.ROOT/'physical-results.json')
    if measured['protocol_sha256']!=_hash(base.PLAN):raise ValueError('TT347 paired reference no longer matches')
    docket=[c for c in old['cases'] if c['activation'] is not None]
    pin={base.PLAN,base.ACQUIRED,base.ROOT/'physical-results.json',base.old.FIT,Path(base.__file__),Path(__file__),
         *[base.ROOT/'departures'/f"{c['id']}.json" for c in docket]}
    doc=dict(cases=[dict(id=c['id'],leg=c['leg'],label=c['label']) for c in docket],
             earlier_no_public_goal=[c['id'] for c in old['cases'] if c['activation'] is None],
             pins={str(f):_hash(f) for f in sorted(pin)},
             stage='Only the already selected public TT347 activation, earlier paid q/dq and current public camera '
                   'flight are inputs. Translate the body goal inside the paid moving face plane toward the incoming '
                   'center, with same signed orientation and matched world translational/normal rate. Test one real '
                   'candidate per support, no true optical offsets or contact data in choice and no nominal ball '
                   'collision, net or score used to choose. No extra phase attempts after a native miss.',
             geometry=dict(ball_center_surface_offset_m=FACE_OFFSET,max_shift_m=MAX_SHIFT,max_repose_rad=MAX_REPOSE,
                           assumed_diameter_m=2*RIM,nominal_radial_cap_m=.061,min_radial_gain_m=.010,
                           max_face_deg=MAX_ANGLE_DEG,max_speed_error_mps=MAX_SPEED_CHANGE,
                           time_bracket_s=TICK_UNCERTAINTY,min_closure_mps=MIN_CLOSURE),
             measures='Share exact TT347 actual action-only prefix, same frozen learned body controller, both archived '
                      'learned and stock comparators verified earlier. Report sought geometry, realized blade disk at '
                      'native substeps and at actual contact, original real pay and powered far answer (net enabled). '
                      'If no public credible shift on a case, no prototype command and report its reason. Time bracket '
                      'is two alternate times of the same causal camera path, not independent photographs.')
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and _read(PLAN)!=doc:raise ValueError('TT355 measured test changed')
    if not PLAN.exists():_write(PLAN,doc)
    return doc,docket


def targets():
    p,docket=seal();planned=[]
    for row in docket:
        x=row['activation'];g=x['goal'];data=base.old.held_stream(row)
        with base.old.inverse.common.old.centered(data['doc']['ready']),closing(base.old.inverse.common.OP.arena()) as a:
            ik=BladeIK(a);u=choice(np.asarray(g['target_q']),np.asarray(g['target_rate']),x['selected']['h'],
                                  np.asarray(x['x']),ik,ik.low,ik.high)
        planned.append(dict(id=row['id'],leg=row['leg'],original_gate=x['tick'],result=u))
    out=dict(protocol_sha256=_hash(PLAN),target_receipts=planned)
    if TARGETS.exists() and _read(TARGETS)!=out:raise ValueError('Public target shifted after initial comparison')
    if not TARGETS.exists():_write(TARGETS,out)
    for q in planned:print('TT355 proposed',q,flush=True)
    return planned


def true_crossing(samples,touch):
    limit=touch['time']+1.e-8 if touch else np.inf
    good=[s for s in samples if s['s']<=limit]
    best=min(good,key=lambda v:abs(v['axial_m']-FACE_OFFSET),default=None)
    for a,b in zip(good,good[1:]):
        if a['axial_m']>=FACE_OFFSET>=b['axial_m'] and a['axial_m']!=b['axial_m']:
            f=(a['axial_m']-FACE_OFFSET)/(a['axial_m']-b['axial_m'])
            position=(1-f)*np.asarray(a['ball'])+f*np.asarray(b['ball'])
            center=(1-f)*np.asarray(a['center'])+f*np.asarray(b['center'])
            normal=(1-f)*np.asarray(a['normal'])+f*np.asarray(b['normal']);normal/=np.linalg.norm(normal)
            _,radius=gap_radius(position,center,normal)
            return dict(front_crossing_s=(1-f)*a['s']+f*b['s'],observed_crossing_radius_m=radius,
                        front_center=center.tolist(),ball=position.tolist(),any_precontact_sample=len(good),
                        nearest_actual_sample=best,censored=False)
    return dict(front_crossing_s=None,observed_crossing_radius_m=None,any_precontact_sample=len(good),
                nearest_actual_sample=best,censored=bool(touch))


def child(case,want,data,W,a,stride,lim,ref):
    k=case['activation']['tick'];samples=[];exact=a._contacts
    gi=a._racket_ids[1]
    def observation(incoming):
        clock=float(a.data.time)
        if k*DT<=clock<=(k+want['h']+8)*DT and a._last_hitter==-1 and a._received_bounce:
            center=a.data.geom_xpos[gi].copy()
            normal=a.data.geom_xmat[gi].reshape(3,3)[:,2].copy()
            normal*=1. if normal[1]>=0 else -1.
            p=a.ball.copy();ax,rad=gap_radius(p,center,normal)
            samples.append(dict(s=clock,ball=p.tolist(),center=center.tolist(),normal=normal.tolist(),
                                axial_m=ax,radial_m=rad))
        return exact(incoming)
    activation=case['activation'];goal=activation['goal'];sel=activation['selected']
    altered=dict(case,activation=dict(activation,goal=dict(goal,target_q=want['requested_q'],target_rate=want['requested_joints_dq']),
                                      selected=dict(sel,h=want['h'])))
    with patch.object(a,'_contacts',observation):
        r=base.child(altered,data,'forward_q_rate',W,a,stride,lim,ref)
    r['role']='centered_q_rate';r['native_audit']=samples;r['true_crossing']=true_crossing(samples,r['touched'])
    return r


def compact(z):
    w=z['contact_geometry_audit'][0] if z['contact_geometry_audit'] else None
    return dict(touched=z['touched'] is not None,own_paid=z['paid'] is not None,powered_answer=z['powered_answer'] is not None,
                touch_radius_mm=1000*w['radial_m'] if w else None,world_paddle_surface_mps=w['contact_surface_velocity_mps'] if w else None,
                face_normal=w['face_normal'] if w else None,blade_center=w['blade_center'] if w else None,
                actual_exit=z['separated']['velocity'] if z['separated'] else None,terminal=z['terminal'],
                plane_observation=z.get('true_crossing'))


def run():
    sh=base.shared;sh.check_worker()
    p,docket=seal();planned=targets();folder=ROOT/'actual';folder.mkdir(exist_ok=True)
    with np.load(base.old.FIT,allow_pickle=False) as z:W=z['all']
    completed=[]
    for case,q in zip(docket,planned,strict=True):
        i=case['id'];leg=case['leg'];pre=case['activation'];k=pre['tick'];spec=q['result']
        if q['id']!=i or q['leg']!=leg:raise ValueError('Physical assignment detached from current public target')
        old=base.ROOT/'departures'/f'{i}.json'
        receipt=_read(old)
        row=dict(id=i,leg=leg,label=case['label'],treatment_admitted=spec['admit'],target=spec,old_receipt_sha256=_hash(old),
                 old_outcomes={k:compact(v) for k,v in receipt['roles'].items()})
        if spec['admit']:
            f=folder/f'{i}.json';data=base.old.held_stream(case)
            if f.exists():
                d=_read(f)
                if d['target_sha256']!=_hash(TARGETS) or d['protocol_sha256']!=_hash(PLAN):
                    raise ValueError('A sealed native target changed')
            else:
                tc,tw=process_time(),perf_counter()
                with sh.prefix(dict(tick=k),data) as args:
                    origin=sh.state(args[0]);before=digest_json(args[0].events)
                    orig=receipt['roles']['forward_q_rate']['initial_native_sha256']
                    if origin!=orig or not np.array_equal(args[0].joints,pre['current_q']):
                        raise ValueError('New actuator case is not TT347’s already measured native start')
                    act,childcpu=sh.serial_child(child,case,spec,data,W,*args)
                    expected=[e for e in data['row']['events'] if e['time']<=k*DT+1.e-8]
                    if (sh.state(args[0])!=origin or act['initial_native_sha256']!=origin
                            or digest_json(args[0].events)!=before or before!=digest_json(expected)
                            or act['events'][:len(expected)]!=expected):
                        raise ValueError('Actuator test altered incoming delivered flight or native prefix')
                d=dict(protocol_sha256=_hash(PLAN),target_sha256=_hash(TARGETS),actual=act,child=childcpu,
                       inclusive_cpu_s=process_time()-tc+childcpu['user_s']+childcpu['system_s'],inclusive_wall_s=perf_counter()-tw,
                       exact_tt347_original_receipt=_hash(old),same_native_prefix=True)
                _write(f,d)
            row.update(new_outcome=compact(d['actual']),receipt_sha256=_hash(f),inclusive_cpu_s=d['inclusive_cpu_s'])
        completed.append(row)
        print('TT355 actual',i,leg,row.get('new_outcome',{}),flush=True)
    saves=[r['id'] for r in completed if r['label']=='touched_fault' and r.get('new_outcome',{}).get('powered_answer')]
    ctrl=all(r.get('new_outcome',r['old_outcomes']['stock'])['powered_answer'] for r in completed if r['label']=='paid_control')
    out=dict(protocol_sha256=_hash(PLAN),target_sha256=_hash(TARGETS),assigned=len(docket),treated=sum(r['treatment_admitted'] for r in completed),
             old_unsupported=p['earlier_no_public_goal'],rows=completed,new_actual_powered_returns=saves,paid_preserved=bool(ctrl))
    _write(RESULT,out)
    return out


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','targets','run'))
    {'seal':seal,'targets':targets,'run':run}[cli.parse_args().stage]()
