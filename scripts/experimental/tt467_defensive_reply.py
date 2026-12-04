"""Optional defensive far reply if the unchanged placement-law plans all fail."""
from collections import Counter
from contextlib import contextmanager
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.stats import qmc

from . import tt243_full_table_opponent as loose
from . import tt463_reactive_repair as ordinary
from .tt253_native_bounce import bounce
from .tt29_partner_fast import NetRescuePracticePartner as Native
from .tt29_rally_physics import DRAG,TABLE_TOP

PROFILE='tt467-far-defensive-native-reply-v1'
P=ordinary.plant
# Fixed continuous directions from common, deterministic quasi-random sampling.
# These are proposed physical blade/ball conditions, never imposed ball states.
Q=qmc.Sobol(d=7,scramble=True,seed=467032).random_base2(9)
LIMIT=96
RANKED=1200


def options(partner,inbound,aim):
    r=np.repeat(inbound,len(Q),axis=0); b=np.tile(Q,(len(inbound),1));g=r[:,1:4];v=r[:,4:7]
    pace=2.18+2.75*b[:,0]
    end_y=-.39-.87*b[:,1]
    span=g[:,1]-end_y;wide=g[:,1]-aim[1];time=np.expm1(DRAG*span)/(DRAG*pace)
    k=DRAG*pace;H=-np.expm1(-k*time)
    z=(TABLE_TOP-g[:,2]+9.81*time/k)*k/H-9.81/k
    x=(aim[0]-g[:,0])*pace/wide
    delta=np.c_[x,-pace,z]-v;norm=np.linalg.norm(delta,axis=-1);u=delta/np.maximum(1e-9,norm[:,None]);
    yaw=np.arctan2(u[:,0],-u[:,1])+.19*(b[:,2]-.50)
    pitch=np.arcsin(np.clip(u[:,2],-1.,1.))+.46*(b[:,3]-.48)
    n=np.c_[np.sin(yaw)*np.cos(pitch),-np.cos(yaw)*np.cos(pitch),np.sin(pitch)]
    tan=np.c_[-np.sin(yaw)*np.sin(pitch),np.cos(yaw)*np.sin(pitch),np.cos(pitch)]
    horizontal=np.c_[np.cos(yaw),np.sin(yaw),np.zeros(len(yaw))]
    strength=np.clip(np.sum(v*n,axis=1)+norm/1.82+(b[:,4]-.5)*1.5,-2.3,2.75)
    drive=strength[:,None]*n + (2.15*b[:,5]-.35)[:,None]*tan + (b[:,6]-.5)[:,None]*1.10*horizontal
    return r,drive,partner.impact.solve(r,n,drive),pace,end_y


def order(rows,near_guess,rank,vy,vz):
    # Interleave distinct physical timing/arc families even when the loose
    # table rank likes thousands of effectively identical low return strokes.
    sets={}
    for i in near_guess[np.argsort(rank[near_guess],kind='stable')[:RANKED]]:
        label=(float(rows[i,0]),int(np.clip(abs(vy[i])-2.,0,3)),int(np.clip(vz[i]+.5,0,5)))
        sets.setdefault(label,[]).append(int(i))
    return [g[n] for n in range(4) for g in sets.values() if n<len(g)]


def bounce_and_reach(p,departure):
    a=p.arena
    hit=bounce(p.flight,departure,half_width=a.table_half_width,half_length=a.table_half_length)
    if hit is None:return None,None
    # Scrutinize the exact same positive atlas geometry, contact phase, inward
    # trajectory, speed and safe CAD reserve as ordinary TT256. Change the
    # achieved pitch/pace/depth, not the receiver's mechanical definition.
    path=p.flight.outgoing(*departure,-1.86)
    return hit,p.atlas.screen(path,timing=True)


def choose(p):
    a=p.arena;req=p.requests[-1];target=np.asarray(req['target']);now=float(a.data.time)
    rx=a.data.qpos[p.qpos:p.qpos+3].copy();rv=a.data.qvel[p.qvel:p.qvel+3].copy()
    Path=p.flight.path(a.ball,a.velocity,a.spin,-1,bounced=a._received_bounce,horizon=.90)
    window=ordinary.windows(Path,a.table_half_width,a.table_half_length)
    t=dict(time=now,leg=len(p.requests)-1,target=target.tolist(),mode=PROFILE,windows=len(window),
           position=rx.tolist(),preview=len(Path),incoming_ball=a.ball.tolist(),accepted=False)
    if not len(window):return t
    rows,drive,(pos,v,w,c,quat),pace,depth=options(p,window,target)
    dx=np.linalg.norm(c-rx,axis=1);sp=np.linalg.norm(drive,axis=1)
    candidates=np.flatnonzero((sp<=P.LINEAR_SPEED)&(dx<rows[:,0]*P.LINEAR_SPEED)&(v[:,1]<-.50))
    t['sampled']=len(rows);t['possible_norm_and_translation']=len(candidates)
    if not len(candidates):return t
    # An approximate court landing is only a cheap rank, not a score. A broad
    # defensive region near the original lateral aim deliberately allows pace,
    # depth and rise to differ, but not physics, legal bounce or receive reach.
    rank=np.full(len(rows),np.inf);guess=np.array([target[0],-.90,3.0,0.])
    rank[candidates]=loose._rank((pos[candidates],v[candidates],w[candidates]),guess,
                                  half_width=a.table_half_width,half_length=a.table_half_length)
    viable=candidates[np.isfinite(rank[candidates])]
    t['approximate_legal_shape']=len(viable)
    counts=Counter();winner=None
    for k in order(rows,viable,rank,v[:,1],v[:,2]):
        dt=rows[k,0];receiver_y=rows[k,2]
        stroke=P._trajectory(now,dt,rx,rv,c[k],drive[k],quat[k],target)
        if stroke is None and receiver_y<1.10:
            stroke=P._short_trajectory(now,dt,rx,rv,c[k],drive[k],quat[k],target)
        if stroke is None or not P._clears_table(stroke,a.table_half_length,a.table_half_width):continue
        if min(stroke.center[1],stroke.center[1]+.083*stroke.velocity[1])<.10:continue
        counts['speed_clearance_trajectory']+=1
        idx=min(np.searchsorted(Path[:,0],dt-.036),len(Path)-1)
        raw=p.impact.verify_approach(Path[idx],stroke)
        if raw is not None:
            counts['native_contact_and_forward']+=1
            hit,support=bounce_and_reach(p,raw)
            if hit is not None:counts['native_legal_outward_bounce']+=1
            if support is not None:
                counts['certified_reachable']+=1;score=abs(support['state'][1]-target[0])+.40*support['radial_m']+.035*sp[k]
                if winner is None or score<winner[0]:winner=(score,stroke,dict(support=support,
                     proposed_bounce_depth=float(depth[k]),proposed_departure_pace=float(pace[k]),
                     native_forecast_bounce=hit.tolist(),predicted_departure=raw[1].tolist(),
                     predicted_departure_spin=raw[2].tolist(),strike_xyz=rows[k,1:4].tolist(),eta_s=float(dt)))
                if counts['certified_reachable']>=3:break
        if counts['speed_clearance_trajectory']>=LIMIT:break
    t.update(counts)
    if winner is not None:
        _,s,record=winner;p.stroke=s;p.target=target
        q=a.data.qpos[p.qpos:p.qpos+7];dq=a.data.qvel[p.qvel:p.qvel+6]
        P._drive(a.data.xfrc_applied[p.body],q,dq,now,p.impact.dt,s,p.home,p.home_quat)
        p.reports.append(dict(stage=PROFILE,defensive=True,time_s=now,**record));t.update(accepted=True,**record)
    return t


@contextmanager
def enabled(audit):
    """Extend the TT463 version once, without modifying its source or legal results."""
    ordinary_audit=[];failed=Counter();used=set()
    with ordinary.enabled(ordinary_audit):
        previous=Native.advance
        def scan(p):
            n=len(ordinary_audit);previous(p);new=ordinary_audit[n:];audit.extend(new)
            if p.stroke is not None or not new or not p.requests:return
            a=p.arena;key=(id(p),getattr(a,'launches',0),p.reception)
            if key in used or a._last_hitter!=1 or a.velocity[1]<=.32:return
            if any(q['mode']=='extra_physical' and not q['accepted'] and
                   any(s.get('real_collision_preview',0)>0 for s in q['checks']) for q in new):
                failed[key]+=1
            # A visible already-contactable approach reached the end of a
            # normal/expanded search phase, still with no usable outgoing plan.
            # Never preempt an existing solution or act on an absent approach.
            if not failed[key] or not any(q['mode']=='extra_physical' and q['stage'] in (2,3,'net_same_aim') and
                                         not q['accepted'] for q in new):return
            used.add(key);start=process_time();r=choose(p);r['cpu_s']=process_time()-start;audit.append(r)
        with patch.object(Native,'advance',scan):yield
