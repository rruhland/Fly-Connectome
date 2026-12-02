"""Separate public carry objective and short-horizon normal-drive capacity."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, least_squares, linprog

from . import tt357_pitch_learning as pitch, tt353_first_rise as rebounds
from .tt29_vision import flight_terms
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt359_drive_capacity')
PLAN=ROOT/'protocol.json'
RESULT=ROOT/'capacity.json'
M=pitch.BASE.m
B=pitch.BASE
DT=pitch.DT
DIRECT=(-.025,.025)
NORMAL_RATE=.15
SOURCE_CASE=pitch.CASE
EARLIER_TICKS=(0,4,6,8)
NET_Y=0.
NET_TOP=.912


def optics(sc):
    d=sc['public_departure'];seen=sc['raw_camera_tape']['stereo_exposures']
    t0=d['time_s'];frames=np.asarray([[v['tick']*DT-t0,*v['point']] for v in seen if v['point'] is not None and
                     v['reprojection_px'] is not None and v['reprojection_px']<=1.8 and v['tick']*DT>t0])
    post=frames[np.r_[True,np.diff(frames[:,2])>.004].cumprod().astype(bool)]
    return frames,post


def carry(sc,height):
    d=sc['public_departure'];frames,post=optics(sc);t=post[:,0];p=post[:,1:];v=np.asarray(d['outbound'])
    # Whole measured flight may teach a simple continuation for *next* choices.
    # With v fixed by the first four observed post-touch photos, fit only an
    # intercept, positive horizontal damping, and a broad effective vertical g.
    def flight(a,time):
        f,g=flight_terms(time,a[3]);return a[:3]+f[...,None]*v+g[...,None]*[0.,0.,-a[4]]
    first=np.r_[p[0]-.5*DT*v,.4,9.81]
    e=least_squares(lambda a:(flight(a,t)-p).ravel(),first,bounds=([-2.,-2.1,.6,0.,7.],[2.,-.9,1.5,1.8,12.]),max_nfev=60)
    return dict(origin=e.x[:3].tolist(),damping=float(e.x[3]),gravity=float(e.x[4]),outgoing=v.tolist(),
                observed_count=len(t),last_public_position=p[-1].tolist(),last_s=float(t[-1]),
                fitted_whole_arc_rms_m=float(np.sqrt(np.mean(np.sum((flight(e.x,t)-p)**2,axis=1)))),
                extrapolated_landing=landing(e.x[:3],v,e.x[3],e.x[4],height))


def landing(p,v,d,g,height):
    p=np.asarray(p);v=np.asarray(v)
    def at(t):
        a,b=flight_terms(t,d);return p+a*v+b*np.array([0,0,-g])
    hit=float(brentq(lambda t:at(t)[2]-height,.05,3.0)) if at(.05)[2]>height>at(3.)[2] else None
    net=float(brentq(lambda t:at(t)[1]-NET_Y,0.,3.0)) if at(0.)[1]<NET_Y<at(3.)[1] else None
    return dict(landing_y_m=float(at(hit)[1]) if hit is not None else None, flight_until_plane_s=hit,
                time_to_net_s=net, net_z_m=float(at(net)[2]) if net is not None else None,
                net_margin_m=float(at(net)[2]-NET_TOP) if net is not None else None)


def reach(W,q,v,ref,old,ready,stride,lo,hi,h,want,weight,rate_lo,rate_hi):
    """Feasible terminal frozen-local linear response, not a native certificate."""
    baseline,J=M.response(W,q,v,ref,old,ready,stride,h)
    qmat=np.zeros((5,5*h));vmat=qmat.copy();acc=np.zeros((5*h,5*h))
    for i in range(5):
        sl=slice(i*h,(i+1)*h)
        qmat[i,sl],vmat[i,sl]=J[i]
        acc[sl,sl]=np.tril(np.ones((h,h)))*stride[i]
    A=np.r_[acc,-acc,qmat,-qmat,vmat,-vmat];b=np.r_[np.repeat(hi-ref,h),np.repeat(ref-lo,h),
        want+.025-baseline[:,0],baseline[:,0]-want+.025,rate_hi-baseline[:,1],baseline[:,1]-rate_lo]
    c=-(weight@vmat)
    ans=linprog(c,A_ub=A,b_ub=b,bounds=[(-.8,.8)]*(h*5),method='highs')
    if not ans.success:return dict(feasible=False,reason=ans.message)
    u=ans.x.reshape(5,h).T
    loc_q=baseline[:,0]+qmat@ans.x;loc_v=baseline[:,1]+vmat@ans.x
    qp,vp=M.forecast(W,q,v,ref,old,u,ready,stride,lo,hi)
    return dict(feasible=True,linear_q=loc_q.tolist(),linear_rate=loc_v.tolist(),linear_drive_mps=float(weight@loc_v),
                nonlinear_refit_encoder_q=qp.tolist(),nonlinear_refit_rate=vp.tolist(),
                nonlinear_refit_drive_mps=float(weight@vp),
                nonlinear_refit_goal_max_rad=float(np.max(abs(qp-want))),last_command=u[-1].tolist())


def earned_authority(ik,p,public_all):
    goals=_read(B.ACQUIRED)['goals'];rows=[]
    for s in p['earned_target']['five_ranked_paid_sources']:
        a=next(g for g in goals if g['source']==s['source'] and g['optical_echo_s']==s['optical_echo_s'])
        q=np.asarray(a['target_q']);dq=np.asarray(a['target_rate']);_,n,J,N=ik.pose(q,jacobian=True)
        rows.append(dict(source=s['source'],face=n.tolist(),joint_rate=dq.tolist(),blade_rate=(J@dq).tolist(),
                         normal_speed_mps=float(n@J@dq),normal_rate=(N@dq).tolist(),outbound=a['observed_outgoing']))
    joint=np.asarray([g['target_rate'] for g in goals])
    return rows,np.quantile(joint,[.03,.97],axis=0)


def prep_clock(a,z,j,ready):
    q=z['q'][j,:5];v=(q-z['q'][j-1,:5])/DT
    stride,lim=B.old.inverse.exact_controls(a)
    return q,v,z['archived_reference'][j,:5],z['u'][j-1,:5],ready,stride[:5],lim[0][:5],lim[1][:5]


def causal_earlier(data,i,t,known_material):
    x=data['x'][i]
    if not np.isfinite(x).all() or x[4]>=-.9:return None
    age=t-i*DT
    if age<=0:return None
    p,v=x[:3],x[3:]
    d=.133*np.clip(np.linalg.norm(v),2.5,12.)
    def free(t,p,v):
        x,y=flight_terms(t,d)
        return p+x*v+y*np.array([0,0,-9.81]), v*np.exp(-t*d)+x*np.array([0,0,-9.81])
    point=free(age,p,v)[0]
    b=known_material['height']
    if p[2]>b>point[2] and v[2]<-.65:
        hit=float(brentq(lambda t:free(t,p,v)[0][2]-b,0.,age))
        c,u=free(hit,p,v)
        if np.any(c[:2]<known_material['low']) or np.any(c[:2]>known_material['high']):return None
        u*=np.array([known_material['lateral_scale'],known_material['lateral_scale'],-known_material['restitution']])
        return free(age-hit,c,u)[0]
    return point


def run():
    old=pitch.seal();a=_read(pitch.CAMERA);bf=pitch.ROOT/'probe-camera.json.gz';b=_read(bf)
    lesson=_read(pitch.ROOT/'update-fit.json');mat=_read(rebounds.MODEL)
    c,data,original,prev=pitch.public.source(SOURCE_CASE)
    k=c['activation']['tick'];qt,echo_k=pitch.public_attained(a)
    proto=dict(schema='tt359-public-optical-carry-and-motor-capacity-v1',id=SOURCE_CASE,leg=c['leg'],
               pins={str(f):_hash(f) for f in (pitch.PLAN,pitch.CAMERA,bf,pitch.ROOT/'update-fit.json',original,rebounds.MODEL,Path(__file__))},
               hypothesis='Compare observed optical carry and bounded opposite-pitch extrapolation to a scored-flight feasible '
                          'region, not only distance to a single paid mean. Separate model-free prior optical distances '
                          'from a simplified causal fixed-body capacity optimization. No native states or landing labels used. '
                          'Early clocks are real old public states with a conservative reflected visual phase estimate.',
               gates='Further physical teaching requires both credible own action reserve and a plausible meaningful measured '
                     'outward movement. Compare to real paid histories, not a simulated score.')
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and _read(PLAN)!=proto:raise ValueError('Changed declared proximal capacity screen')
    if not PLAN.exists():_write(PLAN,proto)
    entry=[carry(e,mat['height']) for e in (a,b)]
    A=entry[0];v0=np.asarray(A['outgoing']);vr=np.asarray(entry[1]['outgoing'])
    rate=(vr-v0)/old['signed_probe_pitch_rad']
    optical=[]
    for step in (0.,.075,.15,.24):
        vel=v0+rate*step
        optical.append(dict(pitch_request_rad=step,projected_outgoing=vel.tolist(),
                            measured_arc_parameters=landing(A['origin'],vel,A['damping'],A['gravity'],mat['height']),
                            optimistic_no_horizontal_drag=landing(A['origin'],vel,0.,A['gravity'],mat['height'])))
    with np.load(B.old.FIT,allow_pickle=False) as z:W=z['all']
    ready=np.asarray(data['doc']['ready'])[:5]
    echoes=np.asarray(a['raw_camera_tape']['encoder_blade'])
    rate_q=(qt-echoes[echo_k-1,1:6])/DT
    out=[]
    with B.old.inverse.common.old.centered(data['doc']['ready']),closing(B.old.inverse.common.OP.arena()) as sim:
        ik=pitch.CLOSE.BladeIK(sim);cb,n,J,N=ik.pose(qt,jacobian=True)
        good,bounds=earned_authority(ik,old,None)
        clock=old['original_goal']['h']+k
        # Compare same actual centered posture as the end target, not its more
        # extreme earlier commanded counterpart. Align the gate with the 7-control deadline.
        fault=dict(q=qt.tolist(),joint_rate=rate_q.tolist(),face=n.tolist(),blade_rate=(J@rate_q).tolist(),normal_speed=float(n@J@rate_q))
        x_end=causal_earlier(data,k,clock*DT,mat)
        if x_end is None:raise ValueError('No causal centered original optical target')
        for less in EARLIER_TICKS:
            j=k-less;h=clock-j
            r=reach(W,*prep_clock(sim,data,j,ready),h,qt,n@J,*bounds)
            prior=causal_earlier(data,j,clock*DT,mat)
            proof=dict(action_clock=j,h=h,earlier_by_ticks=less,prior_optical_difference_m=float(np.linalg.norm(prior-x_end)) if prior is not None else None,
                       authority=r)
            if r['feasible']:
                q0=np.array(r['nonlinear_refit_encoder_q']);v0=np.array(r['nonlinear_refit_rate'])
                cen,f,L,_=ik.pose(q0,jacobian=True)
                proof['nonlinear_static_geometry']=dict(center_difference_m=float(np.linalg.norm(cen-cb)),
                   face_error_deg=pitch.CLOSE.angle(f,n),normal_speed_mps=float(f@L@v0),forward_speed_mps=float((L@v0)[1]))
            out.append(proof)
    result=dict(protocol_sha256=_hash(PLAN),source_observed_optical_arcs=entry,opposite_pitch_carry=optical,
                attained_fault=fault,paid_actual_support=good,public_rate_support_quantiles=bounds.tolist(),capacity=out)
    _write(RESULT,result)
    print('TT359 public carry',entry,optical,'capacity',out,flush=True)
    return result


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.parse_args();run()
