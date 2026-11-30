"""Can the actual loaded arm join a paid stroke from a small generic reference reserve?"""

import argparse
from pathlib import Path
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt228_public_registration as camera
from . import tt228_stock_depth_teacher as native
from . import tt234_attainable_preparation as prior
from .tt186_boundary import Drive
from .tt37_opponent_audit import CourtClearance
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT=Path("artifacts/tt238_modest_reserve")
PLAN=ROOT/"protocol.json"
OUT=ROOT/"physical.json.gz"
DT=native.MP.DT
MIN_PREP=20
END_PREP=26
PROFILES=(0,4)
PHASES=(0,-1,1)
FIT_STEPS=12
IDS=(12968,3395,15285,3234)


def seal():
    q=_read(prior.OUTPUT)["distribution"]["diagnostic_tradeoff"]["straight_extension"][-1]["q"]
    r=_read(native.OUT)
    c=_read(camera.OUT)
    if not (r["complete"] and c["complete"]):
        raise ValueError("Require immutable proven preparation and routine receipts")
    future=Path("artifacts/tt235_public_early_rallies/protocol.json")
    if set(IDS) & {b["id"] for b in _read(future)["cards"]}:
        raise ValueError("TT235 blind live game releases may not enter this docket")
    recorded={x["spec"]["card"]["id"]:x for x in c["rows"]}
    known={x["case"]["id"]:x for x in r["rows"]}
    board=[]
    for ident in IDS:
        if ident in (12968,3395):
            e=recorded[ident]
            arms=e["arms"]
            if arms["ordinary"]["actual_paid"] or not arms["public-warp"]["powered_answer"]:
                raise ValueError("Expected the archived exact miss and independently paid preparation")
            spec=e["spec"]
            sr=camera.recording(spec)
            paid=arms["public-warp"]
            best=paid["first_touch"]["t"]
            data=dict(role="boundary",known_radius=paid["first_touch"]["radius_m"],
                      ord_event=arms["ordinary"]["event_sha256"],paid_event=paid["event_sha256"],
                      impact=best,expected_delivery=arms["ordinary"]["native_incoming_sha256"])
        else:
            e=known[ident]; case=e["case"]
            spec=dict(source=str(native.SOURCE),index=case["index"],card=case["card"])
            sr=camera.recording(spec)
            x=e["result"]["baseline"]
            if not x["qualified"] or not x["answered"]:
                raise ValueError("Expected clean previously paid routine on each side")
            data=dict(role="routine",known_radius=x["actual"]["radius"],
                      ord_event=x["event_sha256"],paid_event=x["event_sha256"],
                      impact=sr["placements"]["delivered"][0]["near_contact"]["time"],
                      expected_delivery=case["delivery_sha256"])
        if camera.fp(sr["placements"]["delivered"][0])!=data["expected_delivery"]:
            raise ValueError("Changed exact source ball")
        data["x_m"]=float(native.flight(sr["placements"]["delivered"][0]["receive_line"])[0])
        board.append(dict(spec,**data))
    if board[-1]["x_m"]*board[-2]["x_m"]>=0.:
        raise ValueError("Require opposing regular controls")
    files=(prior.OUTPUT,native.OUT,native.PLAN,camera.OUT,camera.MODEL,camera.PLAN,
           native.SOURCE,camera.STATION.PLAN,camera.STATION.START,camera.STATION.START_BANK,
           camera.STATION.COURSE.OPTIC,future,Path(__file__).resolve().relative_to(Path.cwd()))
    plan=dict(schema="tt238-modest-reserve-physical-1",cases=board,excluded=sorted(c["id"] for c in _read(future)["cards"]),
       inputs={str(p):_hash(p) for p in files},reserve=q,
       intervention=dict(min_preparation_controls=MIN_PREP,stop_after_controls=END_PREP,
                         normalized_rate_limit=.8,preview_ticks=PROFILES,phase_ticks=PHASES,max_fit_steps=FIT_STEPS),
       online_scope="Use all four fixed development receives only. Prep starts on first ordinary RGB outbound feed cue, "
                    "with the entire unchanged stock arm and real random opponent. Drive five absolute joint references "
                    "to one fixed reachable candidate and keep the gripper stock. Release to ordinary feedback after "
                    "at least 20 controls and a coherent public inward forecast, or blindly after 26. Log actual body "
                    "and commanded reference at handoff, not just the nominal target. Baseline receives and the full "
                    "public TT228 preparation are comparison arms, not exposed actor features.",
       examiner="From both physically achieved preparatory states on each boundary, and from the modest state on "
                "each paying opposing control, fit the same two bounded native loaded continuations using the preimpact "
                "blade pose and velocity of the archived real answer. Issue blind unrefitted catch-up and up to six "
                "fixed fitted/phase variants even when they look bad. These are labeled private teacher actions, not "
                "a controller that accesses hidden ball time. Restart independently to verify new wins.",
       criterion="Only exact same incoming actual legal return plus genuine powered reply, full CAD and no net help "
                 "qualifies. Report radius and clean <=52 mm separately, including the independent known 58.9 mm low. "
                 "Do not replace any blind or routine loss with a fit. Track true-stock, full prep, ordinary-suffix "
                 "after short reserve, stock equal private teacher and modest private teacher separately. "
                 "No broad qualification, held trial or further controller tuning in this assessment.")
    if PLAN.exists() and _read(PLAN)!=plan:
        raise ValueError("Changed sealed physical reserve docket")
    if not PLAN.exists():
        _write(PLAN,plan)
    return plan


def readout(a):
    ids=a._arm_ids[1][2]
    pos=a.model.jnt_qposadr[a.model.actuator_trnid[ids,0]]
    vel=a.model.jnt_dofadr[a.model.actuator_trnid[ids,0]]
    return dict(q=a.data.qpos[pos].tolist(),dq=a.data.qvel[vel].tolist(),ref=a.data.ctrl[ids].tolist())


class Preparation:
    def __init__(self, a, reserve, move, lo, hi, stride):
        self.a,self.target,self.move=a,np.asarray(reserve),move
        self.lo,self.hi,self.stride=lo,hi,stride
        self.start=self.first=self.registration=self.state=None
        self.issued=0
        self.did_prepare=False

    def command(self,tick,q,ref,cue,standard):
        if cue.feed is None:
            return standard
        if self.start is None:
            self.start=tick
        age=tick-self.start
        if self.registration is None and ((age>=MIN_PREP and cue.forecast) or age>=END_PREP):
            current=readout(self.a)
            if self.a.steps!=tick or max(abs(np.asarray(current["q"])-q))>1e-10:
                raise ValueError("The physical handoff and encoder clock changed")
            self.registration=dict(tick=tick,age=age,forecast=cue.forecast,
                                   error_to_reserve=np.max(abs(q[:5]-self.target)).item(),
                                   **current)
            self.state=native.State(self.a)
        if not self.move or self.registration is not None:
            return standard
        self.did_prepare=True
        if self.first is None:
            self.first=dict(tick=tick,**readout(self.a))
        desired=np.r_[self.target, ref[5]]
        self.issued+=1
        return np.clip((np.clip(desired,self.lo,self.hi)-ref)/self.stride,-.8,.8)


def optical(box,case,row,lesson,clear,reserve,move):
    controller=[]
    def construct(mode,known,lo,hi,stride,body):
        controller.append(Preparation(box[0],reserve,move,lo,hi,stride))
        return controller[-1]
    with patch.object(camera,"Borrow",construct):
        result=camera.execute(box,case,row,"modest" if move else "stock",lesson,clearance=clear)
    p=controller[0]
    f=p.registration
    if f is not None and not f["forecast"]:
        # Blind handback is real but no fit may pretend that it was a public forecast.
        state=None
    else:
        state=p.state
    return result,f,state


def compare(result,case):
    if result["native_incoming_sha256"]!=case["expected_delivery"]:
        raise ValueError(f"Actual first delivery changed for {case['card']['id']}")
    return dict(paid=result["actual_paid"], answered=result["powered_answer"],
                valid=bool(result["powered_answer"] and not result["referee_net_help"]
                           and not result["clearance"]["penetration_samples"]),
                radius=None if result["first_touch"] is None else result["first_touch"]["radius_m"],
                clean=result["clean"])


def target_from_real(a,case,row,actions,guard):
    blade=a._racket_ids[1]
    dt=a.model.opt.timestep
    on=round(case["impact"]/dt)-1
    collect={}
    callback=a._contacts
    def observe(i):
        if round(a.data.time/dt)==on:
            v=np.empty(6)
            mujoco.mj_objectVelocity(a.model,a.data,mujoco.mjtObj.mjOBJ_GEOM,blade,v,0)
            collect["y"]=np.r_[a.data.geom_xpos[blade],a.data.geom_xmat[blade].reshape(3,3)[:,2],v]
            collect["t"]=float(a.data.time)
            collect["body"]=readout(a)
        return callback(i)
    s=native.prefix(a,row,case["card"],0)
    with patch.object(a,"_contacts",observe):
        proof=native.replay(a,s,case["card"],row,np.asarray(actions),guard)
    if (proof["event_sha256"]!=case["paid_event"] or not proof["answered"]
            or not proof["same_receive_line"] or proof["clearance"]["penetration_samples"] or not collect):
        raise ValueError("Previously rewarded comparator is not physically reproducible")
    return proof,collect,on


def targets(a,ready,tape):
    ax=a._arm_ids[1][2]
    lo,hi=(x[ax] for x in (a._joint_low,a._joint_high))
    stride=a._joint_increments[ax]*a.control_dt/a.model.opt.timestep
    r=np.asarray(ready).copy(); refs=[]
    for u in tape:
        r=np.clip(r+stride*np.asarray(u),lo,hi)
        refs.append(r.copy())
    return np.asarray(refs),stride,lo,hi


def plan_ramp(goal,fork,k,lead,reference,stride,lo,hi):
    result=[]; r=reference.copy()
    for n in range(k):
        want=goal[fork+n+round(lead*max(0.,1-2*n/max(k,1)))]
        u=np.clip((np.clip(want,lo,hi)-r)/stride,-.8,.8)
        r=np.clip(r+u*stride,lo,hi)
        result.append(u)
    return np.asarray(result)


def terminal_target(goal, measured):
    residual=np.r_[130*(measured[:3]-goal[:3]),6*(measured[3:6]-goal[3:6]),
                   .13*(measured[6:9]-goal[6:9]),2.9*(measured[9:12]-goal[9:12])]
    return residual,dict(blade_center=measured[:3].tolist(),blade_normal=measured[3:6].tolist(),
                         blade_velocity=measured[6:].tolist())


def fitted(a,case,row,actor,hand,snap,reference_tape,measured,micro,guard,profiles):
    if snap is None:
        return dict(reason="No lawful causal forecast at handoff",candidates=[])
    snap.restore(a)
    start=hand["tick"]
    dt=a.model.opt.timestep
    goal,stride,lo,hi=targets(a,_read(native.PLAN)["ready"],reference_tape)
    ref=np.asarray(hand["ref"])
    drive=Drive(a)
    ticks=micro-int(round(start*DT/dt))
    k=int(np.ceil(ticks/drive.micro))
    last=ticks-(k-1)*drive.micro
    if k<8 or not 0<last<=drive.micro:
        raise ValueError("The planned continuation missed its native deadline")
    observed_goal=np.asarray(measured["y"])
    def target(x):
        return terminal_target(observed_goal,x)
    results=[]
    def try_cue(u,name,tag,sh,fit):
        pad=np.zeros((140,6))
        pad[:len(u),:5]=u
        pad[len(u):len(u)+7,:5]=np.linspace(1,0,7)[:,None]*u[-1,:5]
        pad[:len(u)+8,5]=np.r_[np.asarray(reference_tape)[start:start+len(u)+8,5],
                                np.zeros(max(0,start+len(u)+8-len(reference_tape)))]
        if sh!=0:
            pad[:,:5]=np.roll(pad[:,:5],sh,axis=0)
            pad[0 if sh==1 else -1,:5]=0
        s=native.replay(a,snap,case["card"],row,pad,guard)
        s["boundary_valid"]=bool(s["same_receive_line"] and s["landed"] and s["answered"]
                                 and not s.get("near_shot_netted") and not s["clearance"]["penetration_samples"])
        results.append(dict(mode=name,preview=tag,phase=sh,fit=fit,actual=s))
    for lead in profiles:
        u=plan_ramp(goal,start,k,lead,ref,stride,lo,hi)
        initial,error=native.fit_shape(drive,u[:,:5],last,target,FIT_STEPS)
        if lead==0:
            try_cue(u[:,:5],"blind_reference_join",lead,0,None)
        for sh in PHASES:
            try_cue(initial,"private_loaded_fit",lead,sh,error)
    def key(r):
        o=r["actual"]
        return (not o["boundary_valid"],not o["qualified"],
                np.inf if o["actual"] is None else o["actual"]["radius"])
    best=min(results,key=key)
    if best["actual"]["boundary_valid"]:
        tape=np.asarray(actor["actions"][:start]+best["actual"]["controls"])
        fresh=native.prefix(a,row,case["card"],0)
        proof=native.replay(a,fresh,case["card"],row,tape,guard)
        if (proof["event_sha256"]!=best["actual"]["event_sha256"] or not proof["answered"]
                or proof["clearance"]["penetration_samples"]):
            raise ValueError("New paid continuation failed independent full issued-tape replay")
        best["repeat"]=dict(event_sha256=proof["event_sha256"],clearance=proof["clearance"],actions=tape.tolist())
    return dict(candidates=results,best_index=next(i for i,v in enumerate(results) if v is best))


def run():
    camera.STATION.nice_required()
    plan=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in plan["inputs"].items()):
        raise ValueError("Changed reserve method, labels or start world")
    start=process_time()
    old=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[],cpu_s=0.,complete=False)
    if old["protocol"]!=_hash(PLAN) or old["complete"]:
        return old
    bank=_read(camera.MODEL)
    bank["u"]=np.asarray(bank["u"]);bank["next_ref"]=np.asarray(bank["next_ref"])
    prior_cases={v["spec"]["card"]["id"]:v for v in _read(camera.OUT)["rows"]}
    with camera.STATION.actor_resources(_read(camera.STATION.PLAN),"center") as box:
        a=box[0]
        cd=native.MP.arena(width=64,height=48,detail="cad")
        guard=CourtClearance(cd.model,articulated=True)
        try:
            for case in plan["cases"][len(old["rows"]):]:
                t=process_time(); row=camera.recording(case); ident=case["card"]["id"]
                low=case["role"]=="boundary"
                rewarded=prior_cases[ident]["arms"]["public-warp"]["actions"] if low else row["actions"]
                archived,measured,micro=target_from_real(a,case,row,rewarded,guard)
                stock,h0,s0=optical(box,case,row,bank,guard,plan["reserve"],False)
                modest,h1,s1=optical(box,case,row,bank,guard,plan["reserve"],True)
                full=camera.execute(box,case,row,"public-warp",bank,clearance=guard)
                simple=dict(stock=compare(stock,case),modest_blind=compare(modest,case),full=compare(full,case))
                if low and (stock["event_sha256"]!=case["ord_event"] or full["event_sha256"]!=case["paid_event"]):
                    raise ValueError("Exact benchmark reproduction changed on the main boundary cases")
                if low and s0 is not None and s1 is not None and h0["tick"]!=h1["tick"]:
                    raise ValueError("Equal-budget private comparisons need the same public handoff clock")
                phases=dict(modest=fitted(a,case,row,modest,h1,s1,rewarded,measured,micro,guard,PROFILES if low else (0,)))
                if low:
                    phases["stock"]=fitted(a,case,row,stock,h0,s0,rewarded,measured,micro,guard,PROFILES)
                note={k:([(v["actual"]["boundary_valid"],v["actual"]["qualified"]) for v in z["candidates"]])
                      for k,z in phases.items()}
                old["rows"].append(dict(case=case,archived=archived,real_target={**measured,"y":measured["y"].tolist()},
                                        stock=stock,modest_blind=modest,full=full,
                                        handoff=dict(stock=h0,modest=h1),simple=simple,teacher=phases,
                                        cpu_s=process_time()-t))
                _write(OUT,{**old,"cpu_s":old["cpu_s"]+process_time()-start})
                print(ident,case["role"],simple,
                      None if h1 is None else (h1["tick"],h1["error_to_reserve"],h1["q"][:5],h1["dq"][:5]),
                      note,flush=True)
        finally:cd.close()
    old["complete"]=len(old["rows"])==len(plan["cases"])
    old["cpu_s"]+=process_time()-start
    _write(OUT,old)
    return old


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("seal","run"))
    globals()[p.parse_args().stage]()
