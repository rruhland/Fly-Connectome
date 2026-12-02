"""A low-set and through-swing scaffold and stock-body encoder-only rehearsal."""
from contextlib import closing
from pathlib import Path
from time import process_time

import numpy as np

from . import tt273_cell_opponent as far, tt295_moving_capture as body
from .tt29_arm_clearance import ArmClearance
from .tt29_rally_physics import BladeIK, RallyArena, desired_shot, mujoco
from .tt31_ready import centered
from .tt4_transfer_trial import _hash, _read, _write

DT=1/60.
ROOT=Path('artifacts/tt306_low_acquisition')
DRY=ROOT/'rehearsal.json'
SOURCE=Path('artifacts/tt287_ordinary_cell_learning/live.json.gz')
DEMO=Path('artifacts/tt292_face_curriculum/ordinary-pace-3514-replay.json.gz')
DEMO_REWARD=Path('artifacts/tt292_face_curriculum/ordinary-pace.json.gz')
# Signed parameter level one, applied in independent *relative* joint-rate
# directions. Encoder-only rehearsal measures whether they remain independent.
LEVELS=((0,0),(-1,0),(1,0),(0,-1),(0,1))


def solve(J,value,damping=.040):
    return J.T@np.linalg.solve(J@J.T+damping**2*np.eye(len(J)),value)


def segment(q0,d0,q1,d1,elapsed,duration):
    u=np.clip(elapsed/duration,0.,1.)
    q=(2*u**3-3*u*u+1)*q0+(u**3-2*u*u+u)*duration*d0+(-2*u**3+3*u*u)*q1+(u**3-u*u)*duration*d1
    v=((6*u*u-6*u)*q0+(3*u*u-4*u+1)*duration*d0+(-6*u*u+6*u)*q1+(3*u*u-2*u)*duration*d1)/duration
    return q,v


def swing(ik, b, incoming, q, dq, time, eta):
    """Plan the hand-designed scaffold without input from the ordinary stroke bank."""
    n=desired_shot(b,incoming,1,(0.,.44),3.75)
    # Offset the desired center along the face so the incoming ball is aimed
    # at the lower interior; the 42 mm patch leaves 34 mm to the metal rim.
    up=np.array([0.,0.,1.])-n[2]*n
    target=b-.026*n+.042*up/np.linalg.norm(up)
    q1,(actual,face,J,Jn)=ik.fit(target,n,q)
    face_vector=b-actual
    radial=np.linalg.norm(face_vector-(face_vector@face)*face)
    # A fixed geometry and body speed feasibility check, not a prediction
    # of a return. Keep the measurement of the signed exit empirical.
    if (radial>.065 or abs(face_vector@face-.026)>.025 or face@n<.88 or
            np.max(abs(q1-q))/max(eta,.06)>5.6):
        return None
    return construct(ik,q1,b,incoming,q,dq,time,eta)


def construct(ik,q1,b,incoming,q,dq,time,eta,known_rate=None):
    actual,face,J,Jn=ik.pose(q1,jacobian=True)
    jac=np.r_[J,.085*Jn]
    rate=(solve(jac,np.r_[.68*face+[0.,0.,.08],np.zeros(3)]) if known_rate is None else known_rate)
    qset=q1+solve(jac,np.r_[[0.,-.058,-.033],np.zeros(3)])
    early=solve(jac,np.r_[[0.,.008,-.038],np.zeros(3)])
    pitch=np.array([0.,-face[2],face[1]])
    late=solve(jac,np.r_[[0.,.32,.26],.085*.76*pitch])
    return dict(start=time,hit=time+eta,q=q.copy(),dq=dq.copy(),q1=q1,qset=qset,
                rate=np.clip(rate,-4.1,4.1),early=np.clip(early,-.25,.25),late=np.clip(late,-1.7,1.7),
                b=b,incident=incoming,center=actual,normal=face)


def observed_demo():
    """Single public paid pose/twist, not a teacher path or a native contact clock."""
    demo=_read(DEMO)['public']; matches=[r['tt292'] for r in _read(DEMO_REWARD)['rows'] if r['shot']['id']==3514]
    if len(matches)!=1 or not matches[0]['qualification']:
        raise ValueError('The public scaffold donor must have paid and drawn a legal reply')
    cert=matches[0]['face_visual']; tick=cert['estimated_tick']
    a,b=next((a,b) for a,b in zip(demo,demo[1:]) if a['tick']<=tick<b['tick'])
    f=(tick-a['tick'])/(b['tick']-a['tick'])
    qa,qb=[np.asarray(w['q'])[:5] for w in (a,b)]
    return (qa+f*(qb-qa),(qb-qa)/((b['tick']-a['tick'])*DT),
            dict(release=3514,estimated_tick=tick,interpolation_ticks=[a['tick'],b['tick']],
                 optical_point=cert['forecast_xyz'],encoder_source=_hash(DEMO),reward_source=_hash(DEMO_REWARD)))


def desired(shot, level, t, q, dq, ref, bounds, model):
    start,hit=shot['start'],shot['hit']
    length=hit-start
    set_length=.59*length
    mid=np.clip(shot['qset']+level[0]*shot['early'],bounds[0],bounds[1])
    final=shot['q1'];through=np.clip(shot['rate']+level[1]*shot['late'],-4.3,4.3)
    transit=np.clip(.55*(final-mid)/max(length-set_length,.06),-3.5,3.5)
    tau=t-start
    if tau<set_length:
        p,v=segment(shot['q'],shot['dq'],mid,transit,tau,set_length)
    elif t<hit:
        p,v=segment(mid,transit,final,through,tau-set_length,length-set_length)
    else:
        dec=np.clip(1.-(t-hit)/.075,0.,1.)
        p=final+(t-hit)*through*(1.+dec)*.5
        v=dec*through
    target=np.clip(v+10.*(p-q),-4.7,4.7)
    A,B,C=model
    return np.clip(q+np.clip((target-A*dq-C)/B,-.37,.37),bounds[0],bounds[1])


def rehearsal():
    """Five dry physical motions; no delivered ball supplies an outcome or a row."""
    if DRY.exists():
        v=_read(DRY)
        if v['code']!=_hash(Path(__file__)):
            raise ValueError('Rehearsal code changed after measuring body evidence')
        return v
    secs=process_time();br=_read(SOURCE)['ready'];model,source=body.body_fit()
    results=[]
    pose,rate,source_demo=observed_demo(); p=np.asarray(source_demo['optical_point']); hit=.37
    with centered(br),closing(far.arena()) as a,closing(far.arena(detail='cad')) as cad:
        ik=BladeIK(a); bounds=(ik.low,ik.high); controls=a._arm_ids[1][2]
        stride=a._joint_increments[controls]*a.frameskip
        for level in LEVELS:
            a.reset(render=False,server=-1)
            a.sample_clearance(True)
            a._cad_reader=(ArmClearance(cad.model,tolerance=0.),mujoco.MjData(cad.model))
            q=a.joints.copy();ref=np.array(br);prev=q.copy();log=[]
            shot=construct(ik,np.clip(pose,*bounds),p,np.zeros(3),q[:5],np.zeros(5),0.,hit,known_rate=rate)
            for t in range(29):
                q=a.joints.copy();dq=(q-prev)/DT;prev=q.copy()
                ans=desired(shot,level,t*DT,q[:5],dq[:5],ref[:5],bounds,model)
                u=np.zeros(6);u[:5]=np.clip((ans-ref[:5])/stride[:5],-.8,.8)
                c,n=ik.pose(q[:5]);log.append([t,*q.tolist(),*ref.tolist(),*u.tolist(),*c.tolist(),*n.tolist()])
                a.exchange(u,np.zeros(5));ref[:5]=np.clip(ref[:5]+u[:5]*stride[:5],*bounds)
            x=np.asarray(log);i=round(hit/DT);m=round(hit*.59/DT)
            frames=x[:,19:22];norm=x[:,22:25]
            vr=(frames[i+1]-frames[i-1])/(2*DT)
            results.append(dict(level=list(level),set_xyz=frames[m].tolist(),encounter_xyz=frames[i].tolist(),
                                encounter_normal=norm[i].tolist(),encounter_velocity=vr.tolist(),
                                clearance=a.clearance_result(),trace=log,
                                learned_outcomes=0))
    contrasts=None
    if len(results)==len(LEVELS):
        feat=np.array([[q['set_xyz'][2],(np.array(q['encounter_velocity'])@np.array([0.,.78,.62]))] for q in results])
        contrasts=np.array([feat[2]-feat[1],feat[4]-feat[3]]).T
        scale=np.array([.008,.10])
        rank=np.linalg.svd(contrasts/scale[:,None],compute_uv=False)
        pass_=bool(contrasts[0,0]<-.008 and contrasts[1,1]>.10 and rank[-1]>.5 and
                   all(q['clearance']['samples'] and not q['clearance']['penetration_samples'] for q in results))
    else:
        pass_=False
    report=dict(code=_hash(Path(__file__)),entrance=_hash(SOURCE),separate_public_motor_fit=source,
                context=dict(demonstration=source_demo,point=p.tolist(),target_clock_s=hit,
                             demonstrated_configuration=pose.tolist(),demonstrated_rate=rate.tolist()),
                actual_rehearsals=results,contrast_rows_by_columns=None if contrasts is None else contrasts.tolist(),
                pass_distinct_attained_authority=pass_,legal_reward_or_credit_count=0,cpu_s=process_time()-secs)
    ROOT.mkdir(exist_ok=True,parents=True);_write(DRY,report)
    return report
