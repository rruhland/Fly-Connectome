"""Independent full-plant motor, CAD and event replay of appointed TT186 tapes."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt186_practice as t
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json


def audit(a,clear,c,original,case,x,fork):
    commands=np.asarray(x['commands']); ax=a._arm_ids[1][2]; j=a._arm_ids[1][0]
    dt=a.model.opt.timestep; q0=a._joint_low[ax];q1=a._joint_high[ax];step=a._joint_increments[ax]
    f0=a._aerodynamics;g0=a._contacts
    ref=None; cap=None; n=0; err=0.; excess=0.; peak=np.zeros(6); speed=np.zeros(6)
    before=0; active=0; saturated=np.zeros(6,dtype=int); active_clips=np.zeros(6,dtype=int); worst=np.ones(6)*np.inf
    wanted=np.zeros(6);td=round(x['contact']['time_s']/dt) if x.get('contact') else None
    def pre():
        nonlocal ref,cap,n,err,before,wanted
        f0();d=a.data; ctrl=d.ctrl[ax].copy();v=d.qvel[a._near_dofs];cap=a.model.actuator_forcerange[ax].copy()
        if ref is not None:
            e=np.clip(ref+np.clip(commands[a.steps],-1.,1.)*step,q0,q1)
            err=max(err,float(np.max(abs(ctrl-e))))
        ref=ctrl
        m=a.model; wanted=m.actuator_gainprm[ax,0]*ctrl+m.actuator_biasprm[ax,0]+m.actuator_biasprm[ax,1]*d.qpos[j]+m.actuator_biasprm[ax,2]*v
        n+=1
        if td is None or round(d.time/dt)<td:before+=1
        speed[:]=np.maximum(speed,abs(v))
    def post(v):
        nonlocal excess,active
        f=a.data.actuator_force[ax].copy()
        peak[:]=np.maximum(peak,abs(f))
        excess=max(excess,float(np.max(np.maximum(f-cap[:,1],cap[:,0]-f))))
        if td is None or round(a.data.time/dt)<=td:
            signed=np.where(wanted>=0,cap[:,1],-cap[:,0]); worst[:]=np.minimum(worst,signed-abs(wanted))
            clipped=np.abs(wanted)>signed+1.e-8
            saturated[:]+=clipped
            if a.steps>=fork:
                active+=1;active_clips[:]+=clipped
        return g0(v)
    with patch.object(a,'_aerodynamics',pre),patch.object(a,'_contacts',post):
        y=t.score(a,clear,c,original,original['placements']['delivered'][0],commands)
    if any(digest_json(x[k])!=digest_json(y[k]) for k in ('commands','events','placements','contact','depart','clearance')):
        raise ValueError('Independent native replay mismatch')
    if err>1.0e-12 or excess>1.e-10 or n!=y['clearance']['samples']:
        raise ValueError(f'Independent stock motor envelope violated {err} {excess} {n}')
    return dict(role=case['role'],release=c['id'],event_sha256=digest_json(y['events']),sampled=n,
                approach_samples=before,reference_ramp_max_error_rad=err,force_excess_nm=excess,
                signed_demand_margin_nm=worst.tolist(),precontact_torque_clipped_fraction=(saturated/max(1,before)).tolist(),
                postfork_precontact_samples=active,postfork_torque_clipped_fraction=(active_clips/max(1,active)).tolist(),
                measured_peak_joint_rates_rad_s=speed.tolist(),measured_actuator_torque_nm=peak.tolist(),
                observed_contact=y['contact'],landed=y['landed'],answered=y['answered'],CAD=y['clearance'])


def run():
    p=_read(t.PLAN);b=_read(t.REPORT)
    if not b['complete'] or b['protocol']!=_hash(t.PLAN):raise ValueError('No completed archived physical stage')
    result=[]
    for case in p['cases']:
        src=_read(Path(case['file']));i=case['index'];c=src['cards'][i];old=src['rows'][i]
        if case['role']=='paid calibration':
            fork=b['calibration']['fork']
            records=[('positive stock control',b['calibration']['stock']),('optimized reconstruction',b['calibration']['real'])]
        elif 'hard' in b:
            h=b['hard']; best=min(h['rows'],key=lambda x:(not x['real']['qualified'],x['needle']['exact_continuous']['weighted_terminal_error']))
            fork=h['fork']
            records=[('historical 9254 stock near-interior', h['old']),('best case-matched solver candidate',best['real'])]
        else:continue
        with t.t72.lateral.fixture.school.enabled(cameras=False),t.MP.centered(src['ready']):
            a=t.MP.arena(width=64,height=48);cad=t.MP.arena(width=64,height=48,detail='cad');clear=t.QUAL.GripClearance(cad.model,stock=True)
            try:
                for tag, x in records:
                    row=audit(a,clear,c,old,case,x,fork);result.append(dict(tag=tag,**row));print('TT186 audit',c['id'],tag,row['sampled'],row['CAD']['penetration_samples'],row['reference_ramp_max_error_rad'],row['force_excess_nm'],flush=True)
            finally:a.close();cad.close()
    _write(t.ROOT/'independent-motor.json',dict(tape=_hash(t.REPORT),protocol=_hash(t.PLAN),rows=result))


if __name__=='__main__':run()
