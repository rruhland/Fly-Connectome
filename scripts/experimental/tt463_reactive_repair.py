"""Opt-in, bounded extra physical far interception after the original opponent cannot commit."""
from collections import Counter
from contextlib import contextmanager
from itertools import product
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt29_partner as plant
from . import tt457_far_net_recovery as net_fix
from .tt29_partner_fast import NetRescuePracticePartner as Native
from .tt29_rally_physics import DRAG, TABLE_TOP

PROFILE='tt463-far-native-recovery-v1'
# Perturb the full physical impact: estimated pace, loft, lateral face, normal
# drive, and upward brush. None of these values is a ball insertion or a new aim.
MOD=np.asarray(list(product((-.95,-.46,0.,.54,1.05),(-.115,-.035,.050,.127,.238),
                            (-.100,0.,.100),(-.60,.02,.61),(0.,.85,1.64))))
MAX_WINDOWS=12
MAX_NATIVE_CHECKS=25
MAX_RANKED=460


def windows(path,width,length):
    if len(path)==0:return path
    p=path[:,1:4];outside=(abs(p[:,0])>width+.095)|(p[:,1]>length+.13)
    ok=(path[:,0]>=.103)&(path[:,0]<=.86)&(abs(p[:,0])<=1.20)&(p[:,1]>.205)&(p[:,1]<2.28)&(p[:,2]<1.67)
    ok&=(p[:,2]>=np.where(outside,.70,.84)) & (path[:,5]>.20)
    valid=np.flatnonzero(ok)
    if len(valid)>MAX_WINDOWS:
        # Include first/last valid ends and near-mid reachable shapes without
        # preferentially sampling the old far court's coordinate cutoff.
        knots=np.linspace(0,len(valid)-1,MAX_WINDOWS).round().astype(int);valid=valid[knots]
    return path[valid]


def variants(p,rows,target):
    states=np.repeat(rows,len(MOD),axis=0);u=np.tile(MOD,(len(rows),1))
    dp,loft,bearing,drive_bias,lift=u.T
    XYZ=states[:,1:4];v=states[:,4:7];length=XYZ[:,1]-target[1]
    pace=(target[3]+dp)*np.exp(DRAG*length)/.96
    y=target[1]+.52+.34*(target[2]-1.01)
    dist=XYZ[:,1]-y;t=np.expm1(DRAG*dist)/(DRAG*pace);lam=DRAG*pace
    decay=-np.expm1(-lam*t)
    rise=(TABLE_TOP-XYZ[:,2]+9.81*t/lam)*lam/decay-9.81/lam
    desired=np.c_[(target[0]-XYZ[:,0])*pace/length,-pace,rise]
    delta=desired-v;delta_norm=np.linalg.norm(delta,axis=1)
    n=delta/np.maximum(1.e-8,delta_norm[:,None]);yaw=np.arctan2(n[:,0],-n[:,1])+bearing
    pitch=np.arcsin(np.clip(n[:,2],-1.,1.))+loft
    normal=np.c_[np.sin(yaw)*np.cos(pitch),-np.cos(yaw)*np.cos(pitch),np.sin(pitch)]
    vertical=np.c_[-np.sin(yaw)*np.sin(pitch),np.cos(yaw)*np.sin(pitch),np.cos(pitch)]
    norm_speed=np.clip(np.sum(v*normal,axis=1)+delta_norm/1.82+drive_bias,-1.94,2.94)
    force=norm_speed[:,None]*normal+lift[:,None]*vertical
    return states,force,p.impact.solve(states,normal,force)


def cross_cost(path,target):
    w=((path[:,2]<-.68)&(path[:,2]>min(-1.32,target[1]-.06))&(path[:,3]>TABLE_TOP+.045))
    if not w.any():return None
    space=path[w];q=np.abs(space[:,1:4]-target[:3])@[7.,9.,8.]+.60*abs(space[:,5]+target[3]);k=int(np.argmin(q))
    return float(q[k]),space[k,1:7].tolist()


def solve(p,target,rx,rv,clock,full_path):
    a=p.arena;w,L=a.table_half_width,a.table_half_length
    options=windows(full_path,w,L);counts=Counter(windows=len(options));
    if not len(options):return None,dict(counts)
    rows,drive,batch=variants(p,options,target);pos,vel,spin,center,quat=batch
    score=plant._flight_approx(pos,vel,spin,target)
    speed=np.linalg.norm(drive,axis=1);displ=np.linalg.norm(center-rx,axis=1)
    allow=(speed<=plant.LINEAR_SPEED)&(displ<=rows[:,0]*plant.LINEAR_SPEED)&(vel[:,1]<-.50)
    candidates=np.flatnonzero(allow&np.isfinite(score));counts['pre_ranked']=len(candidates)
    ranking=candidates[np.argsort(score[candidates],kind='stable')[:MAX_RANKED]];best=None
    for idx in ranking:
        eta,px,py,pz=rows[idx,:4]
        stroke=plant._trajectory(clock,eta,rx,rv,center[idx],drive[idx],quat[idx],target)
        if stroke is None and py<1.08:
            stroke=plant._short_trajectory(clock,eta,rx,rv,center[idx],drive[idx],quat[idx],target)
        if stroke is None:continue
        counts['trajectory']+=1
        if not plant._clears_table(stroke,L,w) or min(stroke.center[1],stroke.center[1]+.083*stroke.velocity[1])<.10:continue
        counts['checked']+=1
        idx0=min(np.searchsorted(full_path[:,0],eta-.036),len(full_path)-1)
        final=p.impact.verify_approach(full_path[idx0],stroke)
        if final is not None:
            counts['real_collision_preview']+=1
            out=p._outgoing(*final,min(-1.34,target[1]-.08))
            if len(out):
                cost=cross_cost(out,target)
                if cost is not None:
                    counts['qualified']+=1;s,b=cost
                    s+=.12*score[idx]+.025*speed[idx]
                    if best is None or s<best[0]:
                        best=(s,stroke,dict(eta_s=float(eta),strike_xyz=rows[idx,1:4].tolist(),expected_receive=b,
                                    predicted_departure=final[1].tolist(),predicted_departure_spin=final[2].tolist(),
                                    blade_velocity=drive[idx].tolist()))
                    if counts['qualified']>=2:break
        if counts['checked']>=MAX_NATIVE_CHECKS:break
    if best is None:return None,dict(counts)
    return best[1],dict(counts,**best[2])


def same_aim(p):
    a=p.arena;now=float(a.data.time);req=p.requests[-1];rx=a.data.qpos[p.qpos:p.qpos+3].copy();rv=a.data.qvel[p.qvel:p.qvel+3].copy()
    # Preview only the current measured physical ball. Preserve genuine net clips
    # and actual bounce/side classification via the same native table code.
    path=p.flight.path(a.ball,a.velocity,a.spin,-1,bounced=a._received_bounce,horizon=.90)
    if 'portfolio' in req:
        opts=req['portfolio'] if req['selected_index'] is None else [req['portfolio'][req['selected_index']]]
    else:opts=[dict(target=req['target'],sector=req.get('sector'),rank=0)]
    old_sector=req.get('sector');old_target=req['target'];probes=[];selected=None;stroke=None
    # Limit compute without narrowing any old target/order. A rejected isolated
    # geometry is shared by every option, just as in the original partner.
    if len(path):
        try:
            for o in opts:
                req['target']=o['target']
                if 'sector' in req:req['sector']=o['sector']
                p.qualified=[]
                stroke,detail=solve(p,np.asarray(o['target']),rx,rv,now,path)
                probes.append(dict(rank=o['rank'],accepted=stroke is not None,**detail))
                if stroke is not None:selected=o;break
                if not detail['windows']:break
        finally:
            req['target']=old_target
            if 'sector' in req:req['sector']=old_sector
    if stroke is not None:
        if 'portfolio' in req and req['selected_index'] is None:
            req.update(selected_index=selected['rank'],selected_sector=selected['sector'],selected_target=selected['target'],commit_time_s=now)
        p.target=np.asarray(selected['target']);p.stroke=stroke
        q=a.data.qpos[p.qpos:p.qpos+7];v=a.data.qvel[p.qvel:p.qvel+6]
        plant._drive(a.data.xfrc_applied[p.body],q,v,now,p.impact.dt,stroke,p.home,p.home_quat)
    return stroke is not None,dict(time=now,incoming_ball=a.ball.tolist(),position=rx.tolist(),velocity=rv.tolist(),
                                  previews=len(path),checks=probes,leg=len(p.requests)-1)


@contextmanager
def enabled(audit,*,net_only=False):
    """Opt-in version. Attach around ordinary native arena episodes; never patches the near actor."""
    net_audit=[];attempts={}
    with net_fix.forward_net(net_audit):
        earlier=Native.advance
        def decide(p):
            before=len(p.reports);before_net=len(net_audit);earlier(p)
            a=p.arena
            if len(net_audit)>before_net:audit.extend(dict(mode='tt457_net',**x) for x in net_audit[before_net:])
            if (net_only or p.stroke is not None or len(p.reports)==before or not p.requests or
                p.reception!=a.contacts or a._last_hitter!=1 or a.velocity[1]<=.32):return
            recent=p.reports[-1];stage=recent['stage']
            key=(id(p),getattr(a,'launches',0),p.reception)
            # A missed stock stage or actual net-rescue miss already consumed
            # this same pending physical request, and no own motion is planned.
            if stage not in (1,2,3,'net_same_aim') or attempts.get(key,0)>=2:return
            attempts[key]=attempts.get(key,0)+1;t=process_time()
            accepted,s=same_aim(p);s.update(cpu_s=process_time()-t,mode='extra_physical',stage=stage,accepted=accepted)
            audit.append(s)
        with patch.object(Native,'advance',decide):yield
