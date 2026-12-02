"""Postgrade the sealed drive attempt from its actual signed action and encoder histories."""
from contextlib import closing
from pathlib import Path

import numpy as np

from . import tt359_normal_drive as t
from .tt4_transfer_trial import _hash,_read,_write


def run():
    p=t.seal();src=t.ROOT/'probe-actual.json';zero=t.PITCH.ROOT/'zero-actual.json'
    required=t.ROOT/'two-axis-fit.json';z=_read(zero);trial=_read(src);paired=_read(required)
    c,d,_,_=t.PUBLIC.source(t.cap.SOURCE_CASE);k=c['activation']['tick'];h=trial['requested']['h']
    fit=Path('artifacts/tt347_departure_rate/endpoint-results.json')
    endpoints=_read(fit)['median']['forward_all']
    camera=t.ROOT/'probe-camera.json.gz'
    if (_read(camera)['source_actual_sha256']!=_hash(src) or paired['normal_probe_sha256']!=_hash(camera)
            or trial['protocol_sha256']!=_hash(t.PLAN)):
        raise ValueError('Optical evidence did not reread the changed response')
    with np.load(t.B.old.FIT,allow_pickle=False) as f:W=f['all']
    keep=[]
    with t.B.old.inverse.common.old.centered(d['doc']['ready']),closing(t.B.old.inverse.common.OP.arena()) as a:
        ik=t.GEOM.BladeIK(a);start=t.cap.prep_clock(a,d,k,np.asarray(d['doc']['ready'][:5]))
        q0,v0,ref,previous,ready,rs,lo,hi=start
        for role,measured,request in [('zero',z['actual'],z['requested_goal']),('drive',trial['actual'],trial['requested'])]:
            u=np.asarray(measured['actions_after_shared_prefix'])[:h,:5];archive=measured['endpoint_motion']
            qf,vf=t.B.m.forecast(W,q0,v0,ref,previous,u,ready,rs,lo,hi)
            endpoint=measured['terminal'];qa=np.asarray(endpoint['q']);va=np.asarray(endpoint['rate']);errors=[]
            for j,(first,second) in enumerate(zip(archive[:h],archive[1:h+1],strict=True)):
                _,step=t.B.m.advance(W,np.asarray(first['q'][:5]),np.asarray(first['dq'][:5]),
                         np.asarray(first['reference'][:5]),previous if j==0 else u[j-1],u[j],ready)
                errors.append(step-np.asarray(second['dq'][:5]))
            def role_endpoint(q,dq):
                p,n,J,N=ik.pose(np.asarray(q),jacobian=True);v=J@dq
                return dict(q=np.asarray(q).tolist(),dq=np.asarray(dq).tolist(),blade_center_velocity=v.tolist(),
                            blade_normal_velocity=float(n@v),blade_pos=p.tolist(),face_normal=n.tolist())
            touch=measured['contact_geometry_audit'][0];n=np.asarray(touch['face_normal']);n*=1 if n[1]>=0 else -1
            zc=np.asarray(touch['contact_surface_velocity_mps'])
            r=np.asarray([q['reference'][:5] for q in archive[:h+1]])
            keep.append(dict(role=role,requested=role_endpoint(request['requested_q'],request['requested_joints_dq']),
                        factual_commands_model=role_endpoint(qf,vf),physical_encoder=role_endpoint(qa,va),
                        actual_touch_surface_velocity=zc.tolist(),actual_touch_surface_normal=float(n@zc),
                        actually_issued_u=u.tolist(),reference=r.tolist(),command_cap_by_axis=np.sum(abs(u)>.799999,axis=0).tolist(),
                        reference_rail_clock_count_by_axis=np.sum((r<=lo+1.e-9)|(r>=hi-1.e-9),axis=0).tolist(),
                        direct_one_step_actual_rate_error_rms_by_axis=np.sqrt(np.mean(np.asarray(errors)**2,axis=0)).tolist(),
                        last_actual_step_error=np.asarray(errors[-1]).tolist(),
                        actual_joint_position_rms=endpoint['rms_q'],actual_joint_rate_rms=endpoint['rms_dq']))
    delta={key:dict(world_y_mps=keep[1][key]['blade_center_velocity'][1]-keep[0][key]['blade_center_velocity'][1],
                    normal_mps=keep[1][key]['blade_normal_velocity']-keep[0][key]['blade_normal_velocity'])
                for key in ('requested','factual_commands_model','physical_encoder')}
    delta['actual_touch_surface']=dict(world_y_mps=keep[1]['actual_touch_surface_velocity'][1]-keep[0]['actual_touch_surface_velocity'][1],
                                  normal_mps=keep[1]['actual_touch_surface_normal']-keep[0]['actual_touch_surface_normal'])
    result=dict(pins={str(f):_hash(f) for f in (zero,src,required,fit,Path(__file__),t.PLAN)},measures=keep,delta=delta,
                independently_measured_TT347_typical_endpoint=endpoints,
                note='Requested normal speed is not the same component as world-forward speed. Uses actual causal '
                     'controls and encoders with unchanged public static FK, not another simulated round. '
                     'Contact surface speed is evaluator-only. Confirm issued reference-rate saturation, not force limits.')
    _write(t.ROOT/'rate-audit.json',result)
    print(delta,flush=True)
    return result


if __name__=='__main__':run()
