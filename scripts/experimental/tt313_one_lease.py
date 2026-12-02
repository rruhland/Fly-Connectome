"""Forecast a real five-control lease followed by one ordinary public-controller replan."""
from collections import Counter, deque
from copy import copy, deepcopy
from dataclasses import replace
from time import process_time, perf_counter
from types import SimpleNamespace

import mujoco
import numpy as np

from . import tt305_random_weak_slate as practice, tt38_joint_mpc as mpc
from .tt120_native_continuation import ContinuePlayer
from .tt29_rally_physics import BladeIK

DT=mpc.DT
LEASE=mpc.LEASE
LOOK=mpc.HORIZON+mpc.TAIL


def clone_data(model,old):
    data=mujoco.MjData(model)
    mujoco.mj_copyData(data,model,old)
    return data


def clone_filter(old):
    f=copy(old)
    # Read-only trained arrays and lookup trees can be shared. Observation history cannot.
    for k in ('samples','track','turn','spin'):
        if hasattr(old,k):
            setattr(f,k,deepcopy(getattr(old,k)))
    return f


class NextPick:
    def robust(self,goals,rank,nominal):
        winners=super().robust(goals,rank,nominal)
        self.virtual_selection=winners
        return winners


class NextStock(NextPick,ContinuePlayer):
    pass


class NextPractice(NextPick,practice.Player):
    def observe(self,tick,eye,x,q):
        # Disable only the recording tap. OpticalClinic.observe still runs.
        return None


def shadow_actor(actor,plan,tick):
    """Isolated continuation of the same actor; no future native state or command tape."""
    cls=NextPractice if isinstance(actor,practice.Player) else NextStock
    f=cls.__new__(cls);f.__dict__=actor.__dict__.copy()
    e0=actor.engine; t0=e0.twin
    e=copy(e0);t=copy(t0);t.data=clone_data(t0.model,t0.data);e.twin=t
    if e0.body_state is not None:
        e.body_model=copy(e0.body_model);e.body_state=clone_data(e.body_model,e0.body_state)
    e.predict=copy(e0.predict);e.predict.arena=t
    if actor.continuation is not None:
        e.predict.trajectories=actor.continuation.original.__func__.__get__(e.predict,type(e.predict))
    p=copy(actor.priors);p.engine=e;f.priors=p
    f.engine=e;f.geometry=BladeIK(t);f.continuation=None
    f.rng=deepcopy(actor.rng);f.samples=deque((x.copy() for x in actor.samples),maxlen=actor.samples.maxlen)
    f.diag=Counter();f.notes=[];f.reranks=[];f.metrics={};f.nominal_receipts={}
    f.virtual_selection=None;f.regrown=None
    f.best=plan.copy();f.tick=tick;f.lease=LEASE;f.next=tick+LEASE
    if cls is NextPractice:
        f.choice={}   # The original TT305 rule may fire only once per point.
        f.sights=[];f.exposures=[];f.enc=[];f.gates=[];f.weak=Counter()
    return f


def virtual_inputs(path,tick,source_eye):
    """Free-running predicted stereo positions at stock clocks, no future actual tracker."""
    history=clone_filter(source_eye.filter); f=source_eye.latest
    if f is None:
        return []
    new=[]; now_bounced=bool(f.bounced)
    for j,r in enumerate(path[1:LEASE+1],1):
        k=tick+j;t=k*DT
        if k%2==0:
            # An ideal local stereo packet; the unchanged learned observer still ingests
            # its own causal history. This surrogate does not simulate RGB visibility.
            p,v=r[:3].copy(),r[3:6].copy()
            if p[1]<-.1 and p[2]>.774 and v[2]>.55:
                now_bounced=True
            y=history.update(t,p,np.r_[p,v])
            if y is None:
                return []
            f=replace(f,position=y[:3],velocity=y[3:6],time=t,bounced=now_bounced)
        x=np.r_[*f.advance(t)] if t-f.time<.105 and abs(f.velocity[1])>=.9 else None
        # Capture a copy of latest filter state; the physics planner asks for rotation at sync.
        new.append((SimpleNamespace(latest=f,filter=clone_filter(history)),x))
    return new


def evaluate_candidate(actor,goal,tick,q,ref):
    wall=perf_counter();cpu=process_time()
    e=actor.engine;t=e.twin
    goals=np.ascontiguousarray(goal,dtype=float)
    buf=np.full((1,LEASE+1,17),np.nan)
    # This predicts the proposed first lease. The last row is the pre-command state after 5 controls.
    e.predict.trajectories(goals[None,:LEASE+1],mpc.AIM,mpc.HORIZON*DT,traces=buf)
    x=buf[0]
    if not np.isfinite(x).all() or np.any(x[:,4]>=-.9):
        return dict(supported=False,reason='prefix_not_clear_inward',wall_ms=(perf_counter()-wall)*1000)
    inputs=virtual_inputs(x,tick,e.tracker)
    if len(inputs)!=LEASE:
        return dict(supported=False,reason='no_successor_optical_packet',wall_ms=(perf_counter()-wall)*1000)
    f=shadow_actor(actor,goals,tick);prev=np.asarray(ref).copy()
    for j,(eye,held) in enumerate(inputs,1):
        k=tick+j
        angles=np.r_[x[j,6:11],q[5]]
        prev=x[j-1,11:17].copy()  # actual simulator-issued nominal refs from previous step
        base=np.asarray(f.priors.home).copy()
        if held is not None:
            d,conf=f.raw.get(held,angles)
            if d is not None:
                base+=conf*(d-base)
        f.step(k,eye,held,angles,prev,base)
    if f.virtual_selection is None or f.tick!=tick+LEASE or f.best is None:
        return dict(supported=False,reason='no_next_legal_stock_plan',next_notes=f.notes,
                    wall_ms=(perf_counter()-wall)*1000,cpu_ms=(process_time()-cpu)*1000)
    z=np.ascontiguousarray(mpc.tail(f.best,LOOK));fb=np.zeros((1,9))
    _,result=f.engine.predict.trajectories(z[None],mpc.AIM,mpc.HORIZON*DT,feedback=fb)
    y=result[0];lic=bool(np.isfinite(y[0]) and fb[0,1]>0.)
    return dict(supported=lic,reason='ok' if lic else 'virtual_successor_no_legal_departure',next_notes=f.notes,
                next_q=x[-1,6:11].tolist(),next_reference=prev.tolist(),
                next_packet=None if inputs[-1][1] is None else inputs[-1][1].tolist(),
                next_reported_bounce=bool(f.engine.bounced),
                robust=int(f.virtual_selection[1]),stock_loss=float(f.virtual_selection[2]),
                patch_m=float(fb[0,8]),exit_mps=fb[0,2:5].tolist() if lic else None,
                landing=y[3:6].tolist() if lic else None, successor_goal=f.best.tolist(),
                wall_ms=(perf_counter()-wall)*1000,cpu_ms=(process_time()-cpu)*1000)
