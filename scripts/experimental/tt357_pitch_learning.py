"""A bounded real-face pitch secant from two optical departures, then one update."""
from argparse import ArgumentParser
from contextlib import closing, nullcontext
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
from scipy.optimize import least_squares

from . import tt357_public_departure as public
from .tt4_transfer_trial import _hash,_read,_write

ROOT=public.ROOT
CAMERA=ROOT/'centered-camera.json.gz'
PLAN=ROOT/'learning-protocol.json'
RESULT=ROOT/'results.json'
CLOSE=public.close
BASE=CLOSE.base
CASE=public.CASE
DT=BASE.DT
PITCH_STEP=.15
MAX_UPDATE=.24
MIN_ECHO_DIFF=.25
MIN_USEFUL_CHANGE=.18
EXIT_SCALE=np.array([1.,.9])


def rotate_pitch(n,amount):
    c,s=np.cos(amount),np.sin(amount)
    return np.array([n[0],c*n[1]-s*n[2],s*n[1]+c*n[2]])


def goal_from_paid(g,known):
    x=np.asarray(g['incoming']);by={}
    for r in known['goals']:
        f=np.asarray(r['incoming'])
        distance=float(np.linalg.norm((f-x)/BASE.SCALE))
        if r['source'] not in by or distance<by[r['source']]['distance']:
            by[r['source']]=dict(source=r['source'],distance=distance,outgoing=r['observed_outgoing'],
                                 optical_echo_s=r['optical_echo_s'])
    paid=sorted(by.values(),key=lambda a:(a['distance'],a['source']))[:5]
    if len(paid)<5:raise ValueError('Insufficient distinct paid optical source streams')
    yz=np.median([r['outgoing'][1:] for r in paid],axis=0)
    return dict(exit_yz=yz.tolist(),five_ranked_paid_sources=paid)


def score_optical(e,goal):
    return float(np.linalg.norm((np.asarray(e[1:])-goal)/EXIT_SCALE))


def seal():
    c,data,original,receipt=public.source(CASE)
    camera=_read(CAMERA);p=camera['public_departure']
    if camera['source_sha256']!=_hash(original) or camera['protocol_sha256']!=_hash(public.CONTROL):
        raise ValueError('Measured center-fault observability source changed')
    chosen=goal_from_paid(c['activation']['goal'],_read(BASE.ACQUIRED))
    if p is not None:
        resid=np.asarray(chosen['exit_yz'])-np.asarray(p['outbound'])[1:]
        # A broad first probe points toward the observed y/z residual; only
        # the measured physical secant gives authority to a second correction.
        proposal=float(np.sign(resid[1]-.5*resid[0])*PITCH_STEP)
    else:proposal=None
    old=next(r['result'] for r in _read(CLOSE.TARGETS)['target_receipts'] if r['id']==CASE)
    d=dict(id=CASE,practice_leg=c['leg'],pins={str(f):_hash(f) for f in (public.CONTROL,CAMERA,original,BASE.ACQUIRED,
                       BASE.old.FIT,CLOSE.TARGETS,CLOSE.PLAN,Path(__file__))},
           signed_probe_pitch_rad=proposal,baseline_public_optical_outgoing=p,earned_target=chosen,original_goal=old,
           experiment='Training on one previously visited centered loss. Exact zero treatment reproduces TT355. '
                      'One signed pitch displacement uses the observed weak/high departure as information but keeps '
                      'the encoder-inferred attained center fixed at its optical echo phase. No simulator impact or '
                      'training target supplied by a native event. Apply the small local posture perturbation to the '
                      'original requested q, preserve centered motion phase, map original world center/normal velocity '
                      'to the new pose, and use the same frozen online encoder response law. Rerun independent optics '
                      'on any meaningfully changed actual closure. A second correction is allowed only from a visible '
                      'one-dimensional measured signed secant or when needed to verify an already earned control. '
                      'Never fit a multiaxis model from two outcomes.',
           gate=dict(minimum_visible_yz_slope_contrast_mps=MIN_ECHO_DIFF,minimum_useful_predicted_residual_mps=MIN_USEFUL_CHANGE,
                     max_absolute_pitch_rad=MAX_UPDATE,no_goal_or_stale_failure='abstain',promotion='Real own legal return '
                        'plus powered answer, with paid protection before any fresh transfer. Do not use native radial '
                        'geometry or velocities to fit the slope. Referee remains native and unmodified.'))
    if PLAN.exists() and _read(PLAN)!=d:raise ValueError('Practice acquisition rule changed')
    if not PLAN.exists():_write(PLAN,d)
    print('TT357 sealed optical pitch',proposal,'paid target',chosen['exit_yz'],flush=True)
    return d


def public_attained(camera):
    p=camera['public_departure']
    if p is None:raise ValueError('No public acquisition')
    tick=int(round(p['time_s']/DT))
    enc=camera['raw_camera_tape']['encoder_blade'][tick]
    if enc[0]!=tick:raise ValueError('Public encoder clock not known')
    return np.asarray(enc[1:6]),tick


def goal(ik,base,att,delta):
    if delta==0:return base
    pos,att_face=ik.pose(att);wanted=rotate_pitch(att_face,delta)
    near=np.maximum(ik.low,att-.30);far=np.minimum(ik.high,att+.30)
    def err(q):
        p,n=ik.pose(q)
        return np.r_[4.*(p-pos),n-wanted,.045*(q-att)]
    def jac(q):
        _,_,J,N=ik.pose(q,jacobian=True)
        return np.r_[4.*J,N,.045*np.eye(5)]
    translated=least_squares(err,np.clip(att,near+1.e-7,far-1.e-7),jac=jac,bounds=(near,far),max_nfev=17).x
    v,face=ik.pose(translated)
    original=np.asarray(base['requested_q']);rate=np.asarray(base['requested_joints_dq'])
    change=translated-att;target=np.clip(original+change,ik.low,ik.high)
    _,_,J,N=ik.pose(original,jacobian=True)
    _,_,j,n=ik.pose(target,jacobian=True)
    end_rate=CLOSE.transfer_rate(j,n,J@rate,N@rate,rate)
    return dict(base,requested_q=target.tolist(),requested_joints_dq=end_rate.tolist(),requested_pitch_rad=float(delta),
                kinematic_attained_center_shift_m=float(np.linalg.norm(v-pos)),
                kinematic_attained_face_adjustment_rad=float(np.arctan2(face[2],face[1])-np.arctan2(att_face[2],att_face[1])),
                command_joint_goal_delta=(target-original).tolist(),world_speed_error_mps=float(np.linalg.norm(j@end_rate-J@rate)))


def native(stage,existing=None):
    sh=BASE.shared;sh.check_worker();p=seal()
    if p['signed_probe_pitch_rad'] is None:return None
    c,data,old,f=public.source(CASE);k=c['activation']['tick']
    camera=_read(CAMERA);att,tick=public_attained(camera)
    if stage=='zero':value=0.
    elif stage=='probe':value=p['signed_probe_pitch_rad']
    elif stage=='update':
        out=learn();value=out['accepted_signed_pitch_rad']
        if value is None:return None
    else:raise ValueError(stage)
    with BASE.old.inverse.common.old.centered(data['doc']['ready']),closing(BASE.old.inverse.common.OP.arena()) as spec_arena:
        request=goal(CLOSE.BladeIK(spec_arena),p['original_goal'],att,value)
    out=ROOT/(stage+'-actual.json')
    if out.exists():
        r=_read(out)
        if r['learning_protocol_sha256']!=_hash(PLAN) or r['requested_goal']!=request:raise ValueError('Changed issued probe')
        return r
    with np.load(BASE.old.FIT,allow_pickle=False) as z:W=z['all']
    tc,tw=process_time(),perf_counter();r={}
    with (sh.prefix(dict(tick=k),data) if existing is None else nullcontext(existing)) as args:
        origin=sh.state(args[0])
        if origin!=f['actual']['initial_native_sha256']:
            raise ValueError('Training episode does not match actual earlier physical start')
        a,cpu=sh.serial_child(CLOSE.child,c,request,data,W,*args)
        if stage=='zero':
            # The only non-exact member is measured solve CPU/wall time.
            same={s:t for s,t in a.items() if s!='solver_cpu_wall_s'}=={
                  s:t for s,t in f['actual'].items() if s!='solver_cpu_wall_s'}
            if not same:raise ValueError('Zero learned change did not exactly repeat the centered fault')
        if sh.state(args[0])!=origin or a['initial_native_sha256']!=origin:raise ValueError('Broken exact near branch prefix')
        r=dict(stage=stage,actual=a,learning_protocol_sha256=_hash(PLAN),requested_goal=request,source_sha256=_hash(old),
               publicly_observed_center_reference_tick=tick,zero_exact=stage=='zero',child_cpu=cpu)
    r.update(inclusive_cpu_s=process_time()-tc+cpu['user_s']+cpu['system_s'],inclusive_wall_s=perf_counter()-tw)
    _write(out,r)
    print('TT357 issued',stage,'actual',CLOSE.compact(r['actual']),flush=True)
    return r


def first():
    sh=BASE.shared;sh.check_worker();p=seal()
    if p['signed_probe_pitch_rad'] is None:return None
    c,data,_,_=public.source(CASE)
    k=c['activation']['tick']
    before=process_time(),perf_counter()
    with sh.prefix(dict(tick=k),data) as args:
        prefix=[process_time()-before[0],perf_counter()-before[1]]
        zero=native('zero',args);probe=native('probe',args)
    prepared=dict(learning_protocol_sha256=_hash(PLAN),prefix_cpu_wall_s=prefix,shared_serial_roles=['zero','probe'],
                  control=_hash(ROOT/'zero-actual.json'),probe=_hash(ROOT/'probe-actual.json'))
    _write(ROOT/'first-round.json',prepared)
    return zero,probe


def optical(stage):
    if stage not in ('probe','update'):raise ValueError(stage)
    par=ROOT/(stage+'-actual.json');record=_read(par)
    if record['learning_protocol_sha256']!=_hash(PLAN):raise ValueError('Different prospective pitch movement')
    f=ROOT/(stage+'-camera.json.gz')
    if f.exists():
        r=_read(f)
        if r['source_sha256']!=_hash(par):raise ValueError('Changed native physical acquisition')
    else:
        c,data,_,_=public.source(CASE)
        r=public.inspect(c,data,record['actual']);r['source_sha256']=_hash(par);_write(f,r)
    print('TT357 public',stage,r['public_departure'],flush=True)
    return r


def pitch_observed(camera,ik):
    q,k=public_attained(camera);_,n=ik.pose(q)
    return float(np.arctan2(n[2],n[1]))


def learn():
    p=seal();a=_read(CAMERA);f=ROOT/'probe-camera.json.gz';b=_read(f);src=ROOT/'probe-actual.json'
    if b['source_sha256']!=_hash(src):raise ValueError('No image parity on true exploratory movement')
    x,y=a['public_departure'],b['public_departure']
    want=np.asarray(p['earned_target']['exit_yz']);requested=p['signed_probe_pitch_rad'];answer=None
    out=dict(protocol_sha256=_hash(PLAN),source_probe_camera_sha256=_hash(f),goal_yz=want.tolist(),
             baseline=x,actually_observed_probe=y,source_probe_native_sha256=_hash(src))
    if x is not None and y is not None:
        _,d,_,_=public.source(CASE)
        with BASE.old.inverse.common.old.centered(d['doc']['ready']),closing(BASE.old.inverse.common.OP.arena()) as spec_arena:
            ik=CLOSE.BladeIK(spec_arena);actual_pitch=pitch_observed(b,ik)-pitch_observed(a,ik)
        out['public_attained_pitch_delta_rad']=actual_pitch
        w=np.asarray(x['outbound'][1:]);t=np.asarray(y['outbound'][1:]);change=(t-w)/EXIT_SCALE
        xI=np.asarray(x['outbound_interval'])[:,1:];yI=np.asarray(y['outbound_interval'])[:,1:]
        bands=(np.max(np.maximum(xI[0]-yI[1],yI[0]-xI[1])))
        out.update(public_exit_change_yz=(t-w).tolist(),max_separated_axis_mps=float(bands))
        if (abs(actual_pitch)>=.025 and np.linalg.norm(change)>=MIN_ECHO_DIFF and bands>=.050):
            s=change/requested;error=(want-w)/EXIT_SCALE
            value=float(np.clip((s@error)/(s@s+6.),-MAX_UPDATE,MAX_UPDATE))
            improvement=float(np.linalg.norm(error)-np.linalg.norm(error-value*s))
            out.update(observed_secant_yz_per_requested_rad=(s*EXIT_SCALE).tolist(),bounded_candidate_rad=value,
                       predicted_residual_reduction_mps=improvement)
            if improvement>=MIN_USEFUL_CHANGE and abs(value-requested)>=.025 and abs(value)>=.04:answer=value
    out['accepted_signed_pitch_rad']=answer
    pth=ROOT/'update-fit.json'
    if pth.exists() and _read(pth)!=out:raise ValueError('Changed saved optical-only update')
    if not pth.exists():_write(pth,out)
    print('TT357 learned local signed correction',out,flush=True)
    return out


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','first','zero','probe','probe-camera','learn','update','update-camera'))
    key=cli.parse_args().stage
    if key=='seal':seal()
    elif key=='first':first()
    elif key=='learn':learn()
    elif key.endswith('-camera'):optical(key.split('-')[0])
    else:native(key)
