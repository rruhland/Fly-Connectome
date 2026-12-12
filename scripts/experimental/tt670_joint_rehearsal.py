"""Rehearse both halves of a feedback movement on public data with no intervening encoder reset."""
import sys, os
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
import mujoco

from . import tt669_terminal_feedback as L
from .tt29_rally_physics import NOMINAL_NO_LOAD
from .tt4_transfer_trial import _read,_write,_hash

T,D,F = L.H.T,L.D,L.H.T.F
ROOT = Path("artifacts/tt670_joint_rehearsal")
PLAN = ROOT/"protocol.json"
ONSET = D.T.WINDOW-10


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    L.check()
    r = _read(L.ROOT/"summary.json")
    assert not r["advance"] and r["protocol"]==_hash(L.PLAN)
    assert all(_hash(L.ROOT/f)==v for f,v in r["files"].items())
    files = [Path(__file__),Path(L.__file__),Path(T.__file__),Path(F.__file__),Path(D.T.fast.__file__),
             Path("scripts/experimental/tt37_optical_clinic.py"),F.CPP,L.PLAN,L.BANK,L.ROOT/"summary.json",
             *(L.ROOT/f for f in r["files"])]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Rehearse complete strokes on the 59 TT669 receipts. Use only the first 15 body samples "
               "through onset. In a separate nominal body propagate ten commands with encoder feedback "
               "without further measured arm updates, then sync optical ball at +10 and apply TT656. "
               "Evaluate all four TT669 branches against their native outcomes and joint posture. "
               "Count gains and losses separately and compare within-receive legal/fault ordering by cost. "
               "Supplied complementary movements are only for two diagnostic arms as in TT669.",
        gate="Use for joint practice only with >=90% sensitivity for native legal, >=75% sensitivity "
             "for native faults, >=80% correct on contrasting within-receive cost pairs, RMS joint "
             "error at +10 <=0.015 rad, and >=5x lower CPU time than TT669 including its prefixes "
             "but excluding setup and compilation on both sides. No qualification."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def propagate(e,ref):
    # TT37 optical clinic dynamics without its post-step measured encoder tether.
    d,m = e.body_state,e.body_model
    u = e.actuators
    micro = e.predict.micro
    step = (ref-d.ctrl[u])/micro
    lo,hi = e.twin._joint_low[u],e.twin._joint_high[u]
    for _ in range(micro):
        d.ctrl[u] = np.clip(d.ctrl[u]+step,lo,hi)
        speed = d.qvel[e.dofs]/NOMINAL_NO_LOAD
        m.actuator_forcerange[u,0] = e.limits[:,0]*np.clip(1+speed,0,1)
        m.actuator_forcerange[u,1] = e.limits[:,1]*np.clip(1-speed,0,1)
        mujoco.mj_step(m,d)
    return d.qpos[e.positions].copy()


def prepare(grader,h,limits,control):
    assert len(h)==ONSET+11
    with patch.object(D.T.fast,"WARMUP",ONSET):
        D.T.fast.load_state(grader,h,ONSET)
    e = grader.engine
    stride,lo,hi = limits
    q,ref = [np.array(h[ONSET][k]) for k in ("q","ref")]
    prev = np.array(h[ONSET-1]["q"])
    for i in range(10):
        u = control(i,h[ONSET+i]["x"],q,prev,ref)
        assert u.shape==(6,) and np.max(abs(u))<=.800001
        ref = np.clip(ref+stride*u,lo,hi)
        prev,q = q,propagate(e,ref)
        # Update the optical observer without integrating the model a second time.
        with patch.object(e,"propagate",lambda *_:None):
            x = np.array(h[ONSET+i+1]["x"])
            packet = D.T.fast.SimpleNamespace(time=(ONSET+i+1)*e.twin.control_dt,bounced=False,
                                               advance=lambda _,x=x:(x[:3],x[3:]))
            e.observe(ONSET+i+1,D.T.fast.SimpleNamespace(latest=packet),q,ref)
    assert e.sync()
    grader.decision_tick = e.tick
    return q,prev,ref


def evaluate(grader,h,actor,v,z,limits):
    results = {}
    for name in ("pupil","prior","true_start"):
        def command(i,x,q,prev,ref):
            if name=="true_start":
                return np.array(z["commands"][i])
            if i%5==0:
                command.drive = actor.predict(i,x,v["parent"],name=="pupil")
            return np.r_[np.clip(command.drive[i%5]-actor.k[i]@L.B.body(q,prev,ref),-.8,.8),0.]
        q,prev,ref = prepare(grader,h,limits,command)
        drives = {name:actor.predict(10,h[-1]["x"],v["parent"],name!="prior")}
        if name=="pupil":
            drives["true_end"] = np.array(v["target"]).reshape(10,5)
        grade = T.grade(grader,np.stack(list(drives.values())),actor.gain,q,prev,ref,limits[0])
        for role,y in zip(drives,grade,strict=True):
            results[role] = dict(grade=y.tolist(),q=q[:5].tolist())
    return results


def run(part):
    os.sched_setaffinity(0,{part})
    check()
    f = ROOT/f"study-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    F.compiled()
    actor = L.Student()
    limits = D.prior.limits()
    lessons = {r["i"]:r for r in L.lessons() if r["j"]%4==part}
    rows = []
    with D.E.grade_environment() as grader:
        for i,r in enumerate(D.prior.records("practice")):
            if i not in lessons:
                continue
            v = lessons[i]
            z = _read(L.O.source(v["j"]))
            h = r["history"][:D.T.WINDOW+1]
            assert r["case"]["arrival"]==v["arrival"] and h[ONSET]["q"]==z["cut"]["q"]
            assert h[ONSET-1]["q"]==z["cut"]["prev"]
            start = process_time()
            out = evaluate(grader,h,actor,v,z,limits)
            rows.append(dict(i=i,j=v["j"],out=out,cpu=process_time()-start))
    _write(f,dict(protocol=_hash(PLAN),rows=rows))
    print(len(rows))


if __name__=="__main__":
    design() if sys.argv[1]=="design" else run(int(sys.argv[1]))
