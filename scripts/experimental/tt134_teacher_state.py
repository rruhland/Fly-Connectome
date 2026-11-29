"""Localize the two committed TT129 forecast errors without offering a new stroke."""

import argparse
import ctypes
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import tt129_commitment as old
from .tt4_transfer_trial import _hash,_read,_write

tt=old.tt
physics=tt.tt.physics
mj=physics.mujoco
CPP=Path(physics.__file__).with_name("tt29_rally_rollout.cpp")
ROOT=Path("artifacts/tt134_teacher_state")
PLAN, OUT = ROOT/"protocol.json", ROOT/"diagnosis.json"


def seal():
    d=_read(old.OUT)
    if not d["complete"] or any(x["actual"]["landed"] for x in d["rows"]):
        raise ValueError("Need original two witnessed false-legal forecasts")
    data=dict(committed=_hash(old.OUT), commitment_plan=_hash(old.PLAN), native=_hash(CPP),
              ids=[r["id"] for r in d["rows"]],
              modes=["public-optical","height-vz-only","whole-ball","whole-body","exact-native"],
              rule="Recover the same current modes and two already issued rate tapes. Real prefix only. Score those exact tapes in the same optical-twin native equations under isolated initial-state substitutions; no new action selected, no real suffix repeated and no teacher/oracle inputs in a live actor. Only continue to a distinct live causal receiver if full native teacher recognition matches both known physical failures.")
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=data:raise ValueError("Changed mechanism qualification")
    _write(PLAN,data)


def kernel(work):
    stock=CPP.read_text()
    a=stock.index("                    const double target_ctrl = std::clamp(goals[k]")
    b=stock.index("                    rates[k] = rate;",a)
    stock=stock[:a]+"                    const double rate = std::clamp(goals[k], -rate_scale, rate_scale);\n"+stock[b:]
    src,target=Path(work)/"rate.cpp",Path(work)/"rate.so"
    src.write_text(stock)
    package=Path(mj.__file__).parent
    library=next(package.glob("libmujoco.so.*"))
    subprocess.run(["c++","-std=c++17","-O3","-ffp-contract=off","-shared","-fPIC","-fopenmp","-I",
                    str(package/"include"),str(src),str(library),f"-Wl,-rpath,{package}","-o",str(target)],check=True)
    trial=ctypes.CDLL(str(target)).trial_strokes_v5
    trial.argtypes=physics._native_trials()[0].argtypes
    trial.restype=None
    return trial


MODE = mj.mjtState.mjSTATE_INTEGRATION


def get(a):
    x=np.zeros(mj.mj_stateSize(a.model,MODE))
    mj.mj_getState(a.model,a.data,x,MODE)
    return x


def compatible(a,b):
    ka=("nq","nv","nu","na","neq","nmocap","nuserdata","npluginstate","njnt")
    return (all(getattr(a.model,k)==getattr(b.model,k) for k in ka) and
            all(a.model.joint(i).name==b.model.joint(i).name for i in range(a.model.njnt)) and
            a._ball_joint==b._ball_joint and a._ball_dof==b._ball_dof)


def teacher(a,actor,rate,tape,modes):
    optic=actor.twin
    if not compatible(a,optic):raise ValueError("Native model state layout does not match live fixture")
    saved=get(optic)
    exact=get(a)
    p0,v0=optic._ball_joint,optic._ball_dof
    ball=slice(p0,p0+7)
    speed=slice(v0,v0+6)
    opt_q,opt_v=optic.data.qpos[ball].copy(),optic.data.qvel[speed].copy()
    true_q,true_v=a.data.qpos[ball].copy(),a.data.qvel[speed].copy()
    old_phase=optic._received_bounce
    start=dict(public_q=opt_q.tolist(),native_q=true_q.tolist(),public_v=opt_v.tolist(),native_v=true_v.tolist(),
               public_bounced=bool(old_phase),exact_bounced=bool(a._received_bounce))
    # Exact same direct rates are the only motion in this diagnostic. A hold
    # takes over at the same index as the previously issued physical tape.
    work=np.ascontiguousarray(tape[None],dtype=float)
    answer={}
    try:
        for state in modes:
            use_full=state in ("whole-body","exact-native")
            mj.mj_setState(optic.model,optic.data,exact if use_full else saved,MODE)
            optic._received_bounce=a._received_bounce if state=="exact-native" else old_phase
            if state=="height-vz-only":
                optic.data.qpos[p0+2]=true_q[2]
                optic.data.qvel[v0+2]=true_v[2]
            elif state=="whole-ball":
                optic.data.qpos[ball]=true_q
                optic.data.qvel[speed]=true_v
                optic._received_bounce=a._received_bounce
            elif state=="whole-body":
                optic.data.qpos[ball]=opt_q
                optic.data.qvel[speed]=opt_v
            feedback=np.zeros((1,9)); approach=np.zeros((1,19))
            with patch.object(actor.predict,"trial",rate):
                rates,y=actor.predict.trajectories(work,tt.school.AIM,(tt.school.H+1)*tt.mpc.DT,
                                                   feedback=feedback,approaches=approach)
            legal=bool(np.isfinite(y[0,0]))
            hit=bool(approach[0,18] == 1.)
            answer[state]=dict(legal=legal,native_ball_contact=hit,
                contact_s=float(approach[0,0]) if hit else None,
                ball_xyz_at_contact=approach[0,1:4].tolist() if hit else None,
                near_face_xyz=approach[0,4:7].tolist() if hit else None,
                separated=bool(feedback[0,1]>.5),radial_m=float(feedback[0,8]) if feedback[0,1]>.5 else None,
                outgoing_mps=feedback[0,2:5].tolist() if feedback[0,1]>.5 else None,
                landing_xy_m=y[0,3:5].tolist() if legal else None,
                explicit_ranked_rollout_end_score=float(y[0,0]) if legal else None)
    finally:
        mj.mj_setState(optic.model,optic.data,saved,MODE)
        optic._received_bounce=old_phase
    return dict(states=start,variants=answer)


def run():
    plan=_read(PLAN); old_data=_read(old.OUT)
    if plan["committed"]!=_hash(old.OUT) or plan["native"]!=_hash(CPP) or plan["commitment_plan"]!=_hash(old.PLAN):
        raise ValueError("Input lockdown changed")
    fixed={r["id"]:r for r in old_data["rows"]}
    output=dict(protocol=_hash(PLAN),rows=[])
    remembered={}
    rank0=tt.opt.few.rank_paths

    def rank(engine,*args,**kw):
        remembered["engine"]=engine
        return rank0(engine,*args,**kw)

    with TemporaryDirectory(prefix="tt134-teacher-") as work:
        rate=kernel(work)

        def evidence(a,snap,card,row,spec,tape,guard):
            prev=fixed[card["id"]]
            if not np.array_equal(tape[:tt.school.H],prev["direct_motion"]):
                raise ValueError("Recovered a different original direct motion")
            result=teacher(a,remembered["engine"],rate,tape,plan["modes"])
            actual=prev["actual"]
            output["rows"].append(dict(id=card["id"],source_tick=spec["tick"],
                physical=dict(legal=actual["landed"],contact_s=actual["actual"]["when"],
                              ball_xyz_at_contact=actual["delivered"]["near_contact"]["ball"],
                              radial_m=actual["actual"]["radius"],reason=actual["events"][-1]["reason"]),**result))
            # Satisfy the previously verified prefix harness without performing
            # another real action. This is explicitly the immutable old tape.
            return actual

        with patch.object(old,"OUT",Path(work)/"deduplicated-prior-physical.json.gz"), \
             patch.object(tt.opt.few,"rank_paths",rank),patch.object(tt.school,"physical",evidence):
            old.run()
    output["complete"]=len(output["rows"])==len(plan["ids"])
    output["exact_native_matches_both"]=output["complete"] and all(r["variants"]["exact-native"]["legal"]==r["physical"]["legal"] for r in output["rows"])
    _write(OUT,output)
    for r in output["rows"]:
        print(r["id"],[(k,j["legal"],j["contact_s"],j["radial_m"]) for k,j in r["variants"].items()],flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("seal","run"))
    globals()[a.parse_args().mode]()
