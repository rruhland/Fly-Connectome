"""CL1115. Keep the fitted impact fixed and move the decision in time."""
import numpy as np
from . import track_teacher as teacher


def boundaries(obs,start,end):
    credit = next(i for i in range(start,end+1) if obs[i][0])
    first = next(i for i in range(credit,end+1) if obs[i][1] and obs[i][1][4]<-.85)
    # Longest preparation first. Repeat clocks share one physical result.
    return dict(recovery=start,credit=credit,first=first,cue=end,**{
        str(d):int(np.clip(first+d,start,end)) for d in (-32,-24,-16,-8,-4,4,8)})


def tape(code,ref,lead,limits):
    relative = np.array(code)
    relative[:5] -= ref[:5]
    relative[10] += lead
    return teacher.tapes(relative[None],lead,ref[:5],limits)[0]


def progress(a,hand,long,guard,initial,final,commands):
    """Advance the isolated previous arm under the same substep restrictions."""
    import mujoco
    from scripts.experimental import tt29_rally_physics as phy
    from .reverse_trials import body
    body.restore(initial,a,hand,long)
    q,v,c = body.axes(a)
    inc = a._joint_increments[c]
    torque = a.model.actuator_forcerange[c].copy()
    d = a.data
    d.qpos[a._ball_joint] += 10.
    trajectory = [a.joints[:5].copy()]
    lo,hi = hand.limits[1:]
    assert np.max(abs(commands))<=.8+1.e-10 and len(commands)>0
    for u in commands:
        prev = a.joints.copy()
        step = inc*np.r_[u,0.]
        for k in range(8):
            d.ctrl[c] = np.clip(d.ctrl[c]+step,lo,hi)
            rate = d.qvel[a._near_dofs]/phy.NOMINAL_NO_LOAD
            a.model.actuator_forcerange[c] = torque*np.clip(1+rate[:,None]*[1.,-1.],0.,1.)
            try:
                mujoco.mj_step(a.model,d)
            finally:
                a.model.actuator_forcerange[c] = torque
            if np.max(abs(d.qvel[a._near_dofs]))>phy.NOMINAL_NO_LOAD:
                return None,'speed',trajectory
            if k%4==0 and guard.violations(d,update=False):
                return None,'clearance',trajectory
        trajectory.append(a.joints[:5].copy())
    donor = dict(qpos=d.qpos[q].copy(),qvel=d.qvel[v].copy(),warm=d.qacc_warmstart[v].copy(),
                 ref=d.ctrl[c].copy(),prev=prev)
    state = body.swap(a,hand,long,final,donor)
    if state is None:
        return None,'overlap',trajectory
    return state,None,trajectory
