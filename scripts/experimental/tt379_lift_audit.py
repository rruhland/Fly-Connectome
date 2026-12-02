"""Postgraded matched request/encoder attribution. Never authorizes actions."""
from contextlib import closing
from pathlib import Path

import numpy as np

from . import tt379_learn_lift_response as e
from . import tt4_arena, tt29_rally_physics
from .tt4_transfer_trial import _hash, _read, _write


def run():
    drive=e.ROOT/'lift.json.gz'; optical=e.ROOT/'lift-camera.json.gz'
    p=_read(drive); d=_read(optical); analysis=_read(e.RANK); z=_read(e.STEREO.BASE)['raw']
    if analysis['lift_actual_sha256']!=_hash(drive) or d['physical_sha256']!=_hash(drive):
        raise ValueError('Unexpected actual study branch')
    enc=d['raw']['encoder_blade']
    if not all(x[1:7]==enc[x[0]][1:7] for x in p['motor_achieved']):
        raise ValueError('Raw native and causal stereo replay encoders differ')
    names=('p1','p2','p3','p4'); original=[]; cameras=[]; files=[drive,optical,e.RANK,e.STEREO.BASE]
    for n in names:
        actual=e.first.ROOT/'physical'/(n+'.json.gz'); photo=e.first.ROOT/'physical'/(n+'-camera.json.gz')
        original.append(_read(actual)); cameras.append(_read(photo)['raw']); files.extend((actual,photo))
    info,*_=e.STEREO.archive(); v=info['proposal']; k=v['tick']; j=p['design']['j']; r0=np.array(v['reference'])
    coefficients=np.array([[a['parameter'][s] for s in ('pace_offset_clocks','center_scale','drive_displacement_m')]
                           for a in original]); coeff=(coefficients-coefficients.mean(0))/np.ptp(coefficients,axis=0)
    centers=np.array([[w['encoder_blade'][t][7:10] for t in range(k+6,k+j+2)] for w in cameras]);
    deviations=centers-centers.mean(0)
    def singular(x):return np.linalg.svd(x,compute_uv=False)
    history=[]; prior=[]
    with closing(e.first.OP.arena()) as a:
        ik=e.BladeIK(a); stride,lim=e.exact_controls(a)
        # Independent reconstruction of the canonical physical reference
        # integrator. This is not a measured per-clock data.ctrl channel.
        m=a.frameskip*tt4_arena.SOLVER_SUBSTEPS; inc=a._joint_increments[a._arm_ids[1][2]]
        cur=r0.copy(); rebuilt=[cur.copy()]; substep_clamps=0
        for u in p['issued'][:j+5]:
            upd=inc*np.clip(u,-1.,1.)
            for _ in range(m):
                added=cur+upd; limited=np.clip(added,*lim)
                substep_clamps+=int(np.sum(abs(limited-added)>1.e-12)); cur=limited
            rebuilt.append(cur.copy())
        log=np.asarray(p['motor_achieved'][:len(rebuilt)])[:,7:]
        within=float(np.max(abs(np.asarray(rebuilt)-log)))
        if within>2.e-12:
            raise ValueError('Native arithmetic differs from the actor at a full interval boundary')
        _, R0=e.integrate(v['rejected']['goals'],r0,stride,lim)
        for a in (3,7,10,13,15,17):
            row=p['motor_achieved'][a]; r=np.array(row[7:]); q=np.array(row[1:7]); q0=np.array(z['encoder_blade'][k+a][1:7])
            x=ik.pose(r[:5])[0]-ik.pose(R0[a,:5])[0]; y=ik.pose(q[:5])[0]-ik.pose(q0[:5])[0]
            history.append(dict(clock=row[0],relative_reference_rad=(r-R0[a]).tolist(),relative_achieved_rad=(q-q0).tolist(),
                                request_FK_delta_m=x.tolist(),physical_encoder_FK_delta_m=y.tolist(),
                                differential_tracking_error_m=(y-x).tolist()))
        zero=_read(e.first.ROOT/'physical/zero.json.gz')['issued_suffix']
        Q0=np.array(z['encoder_blade'][k+j][1:7]); P0=ik.pose(Q0[:5])[0]
        for a,x in zip(original,cameras,strict=True):
            R=r0.copy()
            for u in a['issued_suffix'][:j]:R=np.clip(R+stride*np.array(u),*lim)
            q=np.array(x['encoder_blade'][k+j][1:7]); req=ik.pose(R[:5])[0]-ik.pose(R0[j,:5])[0]
            real=ik.pose(q[:5])[0]-P0
            prior.append(dict(name=a['name'],request_FK_delta_m=req.tolist(),physical_encoder_FK_delta_m=real.tolist(),
                              differential_tracking_error_m=(real-req).tolist(),same_first_three_controls=a['issued_suffix'][:3]==zero[:3]))
    files.extend((Path(tt4_arena.__file__),Path(tt29_rally_physics.__file__)))
    out=dict(auditor_sha256=_hash(Path(__file__)),source_hashes={str(f):_hash(f) for f in files},
             original_exploration_normalized_nominal_singular=singular(coeff).tolist(),
             original_exploration_observed_point_singular_m=singular(deviations[:,j-6]).tolist(),
             original_nine_clocks_observed_singular_m=(singular(deviations.reshape(4,-1))/np.sqrt(deviations.shape[1])).tolist(),
             prior_perturbations_at_common_phase=prior,diagnostics_exact_sensor_replay_of_all_encoders=True,
             single_lift_delivered_own_payment=p['own_paid'],single_lift_delivered_powered_reply=p['powered_answer'],
             combined_executed=(e.ROOT/'combined.json.gz').exists(),ready_to_combine=analysis['selected_mix'] is not None,
             lift_request_vs_achieved=history,
             native_reference_arithmetic=dict(per_clock_measured_data_ctrl=False,substeps_each_control=m,
                        comparable_controls=len(log)-1,max_reconstructed_difference_rad=within,
                        reconstructed_pre_arrival_position_rail_clamps=substep_clamps,
                        first_physical_anchor_reference_diff_rad=_read(e.first.ROOT/'physical/zero.json.gz')[
                          'shared_prefix']['absolute_goal_reference_difference_rad'],
                        actual_force_latency_cause_measured=False))
    _write(e.ROOT/'actual-lift-attribution.json',out)
    return out


if __name__=='__main__':run()
