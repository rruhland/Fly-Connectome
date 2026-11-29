"""Check numeric dependence on silent far components without removing them."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt196_rollout_cpu as base
from .tt4_transfer_trial import _hash, _read, _write
from .tt120_native_continuation import state_key

ROOT=base.ROOT
OUT=ROOT/"islands.json"
DEEP=ROOT/"islands-full-horizon.json"
IDS=(8056,9550)


def near_columns(m,far_joints,axes):
    near_q=set(range(m.nq)); near_v=set(range(m.nv))
    for x in far_joints:
        q=int(m.jnt_qposadr[x]);qd=int(m.jnt_qposadr[x+1]) if x+1<m.njnt else m.nq
        v=int(m.jnt_dofadr[x]);vd=int(m.jnt_dofadr[x+1]) if x+1<m.njnt else m.nv
        near_q.difference_update(range(q,qd));near_v.difference_update(range(v,vd))
    q=sorted(near_q);v=sorted(near_v);ns=m.nu+m.nq
    npos=[m.nu+x for x in q]
    vel=[ns+x for x in v];warm=[ns+m.nv+x for x in v];geo=list(range(ns+2*m.nv,ns+2*m.nv+12))
    return dict(ctrl=axes.tolist(),qpos=npos,qvel=vel,warmstart=warm,blade_pose=geo),sorted(set(range(m.nv))-near_v)


def topology(kernel):
    a=kernel.arena;m=kernel.model; source=a.data
    body={j:m.body(j).name for j in range(m.nbody)}
    all_far={j for j,n in body.items() if n.startswith("rival_") or n.startswith("tt29_partner_")}
    far={j for j in all_far if int(m.body_treeid[j])>=0}
    joins=[k for k,b in enumerate(m.jnt_bodyid) if b in far]
    far_tendons=[]
    for k in range(m.ntendon):
        adr=int(m.tendon_adr[k]); end=adr+int(m.tendon_num[k])
        if end>adr and all(t==mujoco.mjtWrap.mjWRAP_JOINT and i in joins for t,i in
                           zip(m.wrap_type[adr:end],m.wrap_objid[adr:end],strict=True)):
            far_tendons.append(k)
    hard=[j for j in range(m.neq) if m.eq_type[j]==mujoco.mjtEq.mjEQ_TENDON and int(m.eq_obj1id[j]) in far_tendons
          and (int(m.eq_obj2id[j]) in far_tendons or int(m.eq_obj2id[j])<0)]
    if not hard:
        raise ValueError("The private far-only tendon equality no longer matches the inspected model")
    columns,far_v=near_columns(m,joins,kernel.axes)
    far_geom={i for i,k in enumerate(m.geom_bodyid) if k in all_far}
    paired=far_geom&set(kernel.first.tolist()+kernel.second.tolist())
    collidable={i for i in far_geom if m.geom_contype[i] or m.geom_conaffinity[i]}
    if paired or collidable or m.npair or m.nflex:
        raise ValueError("The compiled far components are not collision/guard silent")
    pending=mujoco.MjData(m);mujoco.mj_copyData(pending,m,source);mujoco.mj_forward(m,pending)
    eq=[dict(index=i,type=int(m.eq_type[i]),objects=[int(m.eq_obj1id[i]),int(m.eq_obj2id[i])],
             active=bool(source.eq_active[i]),far_only=i in hard) for i in range(m.neq)]
    values=dict(bodies=m.nbody,velocity_dofs=m.nv,position_scalars=m.nq,trees=m.ntree,active_motors=m.nu,
                far_body_names=sorted(body[j] for j in far),far_dofs=far_v,far_actuators=kernel.other.tolist(),
                far_joints=[m.joint(i).name for i in joins],far_geometries=len(far_geom),far_collidable=len(collidable),
                far_tendons=[m.tendon(i).name for i in far_tendons],
                far_guard_pairs=len(paired),equality=eq,default_islands=int(pending.nisland),
                tree_island=pending.tree_island.tolist(),dof_island=pending.dof_island.tolist(),
                solver_niter=pending.solver_niter[:pending.nisland].tolist(),
                solver=int(m.opt.solver),jacobian=int(m.opt.jacobian),is_sparse=bool(mujoco.mj_isSparse(m)),
                integrator=int(m.opt.integrator),tolerance=float(m.opt.tolerance),opt_disable=int(m.opt.disableflags),
                opt_enable=int(m.opt.enableflags),position_reflex_autoreset=not bool(m.opt.disableflags&mujoco.mjtDisableBit.mjDSBL_AUTORESET))
    return values,hard,far_v,columns,pending.qacc_smooth[far_v].copy()


class Inspect:
    def __init__(self,rollout,native,stress=None):
        self.r=rollout; self.ordinary=rollout.trajectories;self.native=native;self.stress=stress
        self.first=None;self.receipts={}

    def __call__(self,goals,target,cutoff,*,feedback=None,traces=None,approaches=None):
        ordinary=self.ordinary(goals,target,cutoff,feedback=feedback,traces=traces,approaches=approaches)
        p=self.r; m=p.model;d=p.arena.data; source=state_key(p,target,cutoff)
        if self.first is None:
            self.first=source
        batch_id=("nominal" if source==self.first else "jitter")+f"-{goals.shape[1]}"
        if (self.receipts and self.stress is None) or batch_id in self.receipts:
            return ordinary
        detail,far_eq,far_v,columns,smooth=topology(p)
        n,h=min(3,len(goals)),goals.shape[1];w=m.nu+m.nq+2*m.nv+15
        def run(kernel):
            trace=np.full((n,h*p.micro,w),np.nan); obs=np.zeros((n,9));tk=np.full((n,h,17),np.nan)
            near=np.full((n,19),np.nan)
            with patch.object(p,"trial",lambda *args:kernel(*args,trace.ctypes.data)):
                rates,scores=self.ordinary(goals[:n],target,cutoff,feedback=obs,traces=tk,approaches=near)
            return trace,[rates,scores,obs,tk,near]
        original=run(self.native); results={}; pre_eq=d.eq_active.copy(); pre_warm=d.qacc_warmstart.copy()
        cases=("far_tendon_equality_disabled","far_warmstart_set_to_own_smooth")
        if self.stress is not None:
            cases+= ("far_warmstart_stress_each_step",)
            if 12 not in far_v:
                raise ValueError("The compiled stress index must be exclusively far")
        for mode in cases:
            try:
                if mode==cases[0]:
                    d.eq_active[far_eq]=0
                elif mode==cases[1]:
                    d.qacc_warmstart[far_v]=smooth
                t,output=run(self.native if mode in cases[:2] else self.stress)
            finally:
                d.eq_active[:]=pre_eq;d.qacc_warmstart[:]=pre_warm
            a,_=original
            alive=np.isfinite(a[:,:,-1]); other=np.isfinite(t[:,:,-1]); common=alive&other
            changes={}
            for k,keep in columns.items():
                u=a[:,:,keep];v=t[:,:,keep]
                bad=np.any(u.view(np.uint64)!=v.view(np.uint64),axis=2)&common
                where=np.argwhere(bad)
                changes[k]=dict(changed_candidate_microsteps=len(where),first=(None if not len(where) else where[0].tolist()),
                                max_abs_change=float(np.max(np.abs(u[common]-v[common]),initial=0.)))
            all_names=("rates","scores","feedback","traces","approaches")
            bits={k:int(np.count_nonzero(u.view(np.uint64)!=v.view(np.uint64))) for k,u,v in zip(all_names,original[1],output,strict=True)}
            results[mode]=dict(near_changes=changes,stock_microsteps=int(alive.sum()),perturbed_microsteps=int(other.sum()),
                               common_microsteps=int(common.sum()),rates_scores_and_diagnostics_changed_bits=bits,
                               tendon_equality_changed_indices=far_eq if mode==cases[0] else [])
        if state_key(p,target,cutoff)!=source:
            raise ValueError("Diagnostic did not restore the public snapshot")
        self.receipts[batch_id]=dict(shape=[n,h,p.micro],topology=detail,results=results,
            stock_legal=int(np.isfinite(original[1][1][:,0]).sum()),stock_contact=int(np.count_nonzero(original[1][2][:,1])),
            stock_maximum_simultaneous_contacts=int(np.nanmax(original[0][:,:,-3])))
        return ordinary


def run(deep=False):
    p=base._read(base.PLAN)
    if any(_hash(Path(k))!=v for k,v in p["files"].items()):
        raise ValueError("Saved causal pose or compiled solver changed")
    fork,season,mpc,course,school=base.fork,base.season,base.mpc,base.course,base.school
    with np.load(mpc.BANK) as f:
        raw=mpc.DeepField(f,"local")
    carry=_read(season.CARRY); rank=season.fresh.shot.Coverage(_read(season.fresh.RISK)); output=[]
    with school.enabled(),TemporaryDirectory(prefix="tt196-island-audit-") as tmp:
        kernel=fork.compile_probe(tmp)
        stress=None
        if deep:
            art=Path(tmp)/"stimulus.cpp"
            art.write_text(base.edit(base.CPP.read_text(),(("                    mj_step(model, d);",
                    "                    d->qacc_warmstart[12]=5000.;\n                    mj_step(model, d);"),)))
            secondary=Path(tmp)/"stress";secondary.mkdir()
            with patch.object(fork,"CPP",art):
                stress=fork.compile_probe(secondary)
        for c in (q for q in p["cases"] if q["id"] in IDS):
            d=fork.earlier.source(Path(c["source"]));card=d["cards"][c["i"]];row=d["rows"][c["i"]]
            tick,ready=c["tick"],np.asarray(d["ready"])
            with mpc.centered(ready):
                a=mpc.arena(); cam,rig,*_=mpc.resources(a)
                with patch.object(mpc,"Fragments",lambda b,e:fork.Carried(b,e,practice=[course.PRACTICE],held=set())):
                    actor=season.Player(mpc.BANK,raw,coverage=rank,variant="elastic",budget=28)
                try:
                    course.resume(actor,season.CARRY.with_suffix("").with_suffix(".npz"),carry);actor.begin()
                    eye,x,q,ref,_,encoder,history=school.observed_prefix(a,cam,rig,card,row,tick,a._arm_ids[1][2])
                    if x is None or encoder is None or x[4]>=-.9:
                        raise ValueError("No reviewed public incoming snapshot")
                    fork.warm(actor,a,raw,ready,rig,history,eye,tick,q,ref,row)
                    drive,conf=raw.get(x,q); desired=ready if drive is None else ready+conf*(drive-ready)
                    probe=Inspect(actor.engine.predict,kernel,stress)
                    with patch.object(actor.engine.predict,"trajectories",probe):
                        actor.search(tick,x,q,ref,desired)
                    if deep:
                        output.append(dict(case=c,batches=probe.receipts))
                    else:
                        output.append(dict(case=c,**next(iter(probe.receipts.values()))))
                    print(c["id"],{k:{u:v["near_changes"]["qvel"]["changed_candidate_microsteps"] for u,v in b["results"].items()}
                                   for k,b in probe.receipts.items()},flush=True)
                finally:
                    actor.close();cam.renderer._gl_context.make_current();cam.close();a.close()
    _write(DEEP if deep else OUT,dict(protocol=_hash(base.PLAN),
        review="Far-only diagnostic on separate native numeric trials, not a reduced-model rollout or a change to the actor."
               " Deep diagnostics include a deliberately extreme 5,000 rad/s² overwrite of a far warmstart coordinate"
               " at every microstep. That is a numerical dependence probe, not a natural physical input or an optimized method.",rows=output))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deep",action="store_true")
    run(p.parse_args().deep)
