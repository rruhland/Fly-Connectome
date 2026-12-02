"""One genuine fixed-pose normal-drive probe and a small optical two-axis update."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
from time import perf_counter,process_time

import numpy as np

from . import tt359_drive_capacity as cap
from .tt4_transfer_trial import _hash,_read,_write

ROOT=cap.ROOT
PLAN=ROOT/'drive-protocol.json'
PITCH=cap.pitch
PUBLIC=PITCH.public
B=PITCH.BASE
GEOM=PITCH.CLOSE
DRIVE=.30
MAX_DRIVE=.45
MAX_PITCH=.24
H0=.15


def seal():
    trial=PITCH.seal();candidate=_read(cap.RESULT)
    c=next(x for x in candidate['capacity'] if x['earlier_by_ticks']==0)
    if (not c['authority']['feasible'] or c['nonlinear_static_geometry']['normal_speed_mps']<
            candidate['attained_fault']['normal_speed']+.25 or c['nonlinear_static_geometry']['center_difference_m']>.040):
        raise ValueError('No independent plausible center-compatible drive reserve')
    d=dict(id=cap.SOURCE_CASE,leg=trial['practice_leg'],normal_speed_requested_change_mps=DRIVE,
           pins={str(f):_hash(f) for f in (cap.PLAN,cap.RESULT,PITCH.PLAN,PITCH.CAMERA,PITCH.ROOT/'zero-actual.json',
                                          PITCH.ROOT/'probe-camera.json.gz',PITCH.ROOT/'update-fit.json',Path(__file__))},
           practice='At the same source activation and physical start, use TT355 position goal and clock unchanged. '
                    'Request a bounded +.30 m/s normal center velocity within the measured prior paid-motor range, '
                    'adjusting achieved joint-rate targets through static public FK. Keep original normal-change rates, '
                    'rate cap, controller, native net scoring and opponent. Read actual causal stock images again.',
           learning='The previously observed pitch contrast and the new achieved normal drive contrast form two columns '
                    'in the local optical response. The objective is public carry/clearance, not imitation of an '
                    'average exit vector. Only one subsequent physical update on the same training shot is allowed. '
                    'Before it, require an independent visible second direction and a valid bounded outward range/net '
                    'estimate with uncertainty margin. That is not a scoring claim. If the probe earns naturally, '
                    'record and protect the independent paid receipt before any new eligible ball.',
           limits=dict(max_drive_mps=MAX_DRIVE,max_pitch_rad=MAX_PITCH,optical_normal_change_mps=.12,
                       optical_axis_deflection_interval_gap_mps=.05,minimum_second_projection_mps=.18,
                       net_margin_m=.040,landing_distance_range_m=[.16,1.10]))
    if PLAN.exists() and _read(PLAN)!=d:raise ValueError('Sealed TT359 probe changed')
    if not PLAN.exists():_write(PLAN,d)
    return d


def ask(ik,actual,p0,value,angle=0.):
    before=PITCH.goal(ik,p0,actual,angle)
    q=np.asarray(before['requested_q']);rates=np.asarray(before['requested_joints_dq'])
    _,n,J,N=ik.pose(q,jacobian=True)
    R=GEOM.transfer_rate(J,N,J@rates+value*n,N@rates,rates)
    return dict(before,requested_joints_dq=R.tolist(),normal_requested_delta_mps=value,
                pitch_requested_delta_rad=angle,expected_realizable_rate_delta_mps=(J@(R-rates)).tolist(),
                normal_requested_projection_mps=float(n@J@(R-rates)))


def physical(stage):
    sh=B.shared;sh.check_worker();p=seal()
    f=ROOT/(stage+'-actual.json')
    seq=None if stage=='probe' else _read(ROOT/'two-axis-fit.json')['accepted_update']
    if stage!='probe' and seq is None:return None
    if f.exists():
        r=_read(f)
        if r['protocol_sha256']!=_hash(PLAN):raise ValueError('Changed actual requested motor coordinates')
        return r
    c,data,old,r=PUBLIC.source(cap.SOURCE_CASE);k=c['activation']['tick']
    old_req=_read(PITCH.PLAN)['original_goal'];att,j=PITCH.public_attained(_read(PITCH.CAMERA))
    with B.old.inverse.common.old.centered(data['doc']['ready']),closing(B.old.inverse.common.OP.arena()) as a:
        kinematics=GEOM.BladeIK(a)
        want=ask(kinematics,att,old_req,DRIVE if seq is None else seq['drive_mps'],0. if seq is None else seq['pitch_rad'])
    if stage=='probe' and want['normal_requested_projection_mps']<.20:raise ValueError('Nominal actuator request too weak')
    with np.load(B.old.FIT,allow_pickle=False) as z:weights=z['all']
    ct,wt=process_time(),perf_counter()
    with sh.prefix(dict(tick=k),data) as args:
        origin=sh.state(args[0]);z,child=sh.serial_child(GEOM.child,c,want,data,weights,*args)
        old_resp=r['actual']
        if origin!=sh.state(args[0]) or origin!=z['initial_native_sha256'] or origin!=old_resp['initial_native_sha256']:
            raise ValueError('Not the exact previous reached TT357 center-fault prefix')
    ledger=dict(stage=stage,protocol_sha256=_hash(PLAN),same_native_prefix=True,source_centered_shot_sha256=_hash(old),requested=want,
                actual=z,powered_answer=z['powered_answer'] is not None,child_timing=child,
                inclusive_cpu_s=process_time()-ct+child['user_s']+child['system_s'],inclusive_wall_s=perf_counter()-wt)
    _write(f,ledger)
    print('TT359',stage,GEOM.compact(z),'normal requested',want['normal_requested_projection_mps'],flush=True)
    return ledger


def optical(stage):
    seal()
    raw=ROOT/(stage+'-actual.json');record=_read(raw);f=ROOT/(stage+'-camera.json.gz')
    if f.exists():
        e=_read(f)
        if e['source_actual_sha256']!=_hash(raw):raise ValueError('Image evidence detached from actual controls')
    else:
        c,data,_,_=PUBLIC.source(cap.SOURCE_CASE)
        e=PUBLIC.inspect(c,data,record['actual']);e['source_actual_sha256']=_hash(raw);_write(f,e)
    print('TT359 publicly observed',e['public_departure'],flush=True)
    return e


def body(ik,camera):
    q,k=PITCH.public_attained(camera)
    raw=np.asarray(camera['raw_camera_tape']['encoder_blade'])
    vel=(q-raw[k-1,1:6])/cap.DT
    c,n,j,_=ik.pose(q,jacobian=True)
    return dict(public_phase_tick=k,normal_speed_mps=float(n@j@vel),pitch_rad=float(np.arctan2(n[2],n[1])),
                center=c.tolist(),velocity=(j@vel).tolist(),body_gap_m=camera['public_departure']['body_gap_m'])


def fit():
    p=seal();e0=_read(PITCH.CAMERA);f=ROOT/'probe-camera.json.gz';e1=_read(f);observer=e1['public_departure']
    proposal=None;reason='no resolved changed public optical departure'
    r=dict(protocol_sha256=_hash(PLAN),normal_probe_sha256=_hash(f),public_baseline=e0['public_departure'],public_new=observer)
    if observer is not None:
        _,raw,_,_=PUBLIC.source(cap.SOURCE_CASE)
        with B.old.inverse.common.old.centered(raw['doc']['ready']),closing(B.old.inverse.common.OP.arena()) as a:
            ik=GEOM.BladeIK(a);before=body(ik,e0);after=body(ik,e1)
        d=after['normal_speed_mps']-before['normal_speed_mps']
        baseline=e0['public_departure'];z=np.asarray(baseline['outbound'])[1:]
        ncol=np.asarray(observer['outbound'])[1:]-z
        pcol=np.asarray(_read(PITCH.ROOT/'update-fit.json')['public_exit_change_yz'])
        a,b=(np.asarray(x['outbound_interval'])[:,1:] for x in (baseline,observer))
        band=float(np.max(np.maximum(a[0]-b[1],b[0]-a[1])))
        orth=float(np.linalg.norm(ncol-pcol*(ncol@pcol)/(pcol@pcol)))
        r.update(public_body_before=before,public_body_after=after,actual_public_normal_change_mps=d,
                 camera_yz_change=ncol.tolist(),camera_interval_gap_mps=band,second_axis_orthogonal_optical_mps=orth)
        reason='normal drive not demonstrably independent or attained in time'
        if (d>=.12 and orth>=.18 and band>=.05 and after['body_gap_m']<.064):
            hist=_read(cap.RESULT)['source_observed_optical_arcs'][0];normal=ncol/p['normal_speed_requested_change_mps']
            pt=pcol/_read(PITCH.PLAN)['signed_probe_pitch_rad']; h=_read(cap.rebounds.MODEL)['height']
            # Coarse bounded planning off two actually seen directions, with no
            # simulation and no repeated real candidate search. The exact
            # physical tape, not this optical proxy, would establish a result.
            tested=[]
            for tilt in (-MAX_PITCH,-H0,-.075,0.,.075,H0,MAX_PITCH):
                for pace in (.15,.30,MAX_DRIVE):
                    dyz=z+pt*tilt+normal*pace
                    v=[hist['outgoing'][0],*dyz];out=cap.landing(hist['origin'],v,hist['damping'],hist['gravity'],h)
                    tested.append(dict(pitch_rad=tilt,drive_mps=pace,optical_outgoing_yz=dyz.tolist(),flight=out))
            r['bounded_optical_options']=tested
            valid=[g for g in tested if g['flight']['landing_y_m'] is not None and .16<g['flight']['landing_y_m']<1.10
                  and g['flight']['net_margin_m'] is not None and g['flight']['net_margin_m']>=.040]
            reason='separate optical axes measured, but no credible outward carry over net in local support'
            if valid:
                proposal=min(valid,key=lambda u:(u['drive_mps']/.30)**2+(u['pitch_rad']/H0)**2)
                reason='credible estimated reach for one real confirmation only'
    r.update(accepted_update=proposal,decision=reason)
    _write(ROOT/'two-axis-fit.json',r)
    print('TT359 separate physical directions',r,flush=True)
    return r


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','probe','probe-camera','fit','update','update-camera'))
    s=cli.parse_args().stage
    if s=='seal':seal()
    elif s=='fit':fit()
    elif s.endswith('-camera'):optical(s.split('-')[0])
    else:physical(s)
