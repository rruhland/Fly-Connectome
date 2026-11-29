"""Measure surviving post-stroke body state under ordinary continuous play."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt38_joint_mpc as mpc
from .tt42_learning_course import OPTIC
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt39_opportunity_map import projected_height
from .tt54_training_speedups import enabled


ROOT=Path("artifacts/tt121_recovery_memory")
SOURCE=Path("artifacts/tt107_continued_interception/live.json.gz")
OUT=ROOT/"attained.json.gz"
CLOCK=ROOT/"optical-clock.json.gz"
DT=mpc.DT


def scope(doc):
    # Fixed before observing actual body encoders. Split across separate
    # release IDs from exactly the first genuinely distinct block.
    return sorted(np.random.default_rng(1216733).permutation(24)[:16].tolist())


def meta(mpc_arena):
    a=mpc_arena; axes=a._arm_ids[1][2]
    return axes,a._joint_low[axes],a._joint_high[axes],a._joint_increments[axes]*(a.control_dt/a.model.opt.timestep)


def integrate(a,home,cmd):
    _,lo,hi,stride=meta(a);r=np.empty((len(cmd)+1,len(home))); r[0]=home
    for j,u in enumerate(cmd):r[j+1]=np.clip(r[j]+stride*u,lo,hi)
    return r


def reference_summary(a,source):
    home=np.asarray(source["ready"]); out=[]
    for i,(r,c) in enumerate(zip(source["rows"],source["cards"],strict=True)):
        act=integrate(a,home,r["actions"])
        for j,o in enumerate(r["placements"]["delivered"]):
            if not j:continue
            p=r["placements"]["delivered"][j-1]; far=o["far_contact"]
            if not p["near_landed"]:continue
            h=projected_height(o["receive_line"]) if o["receive_line"] else None
            if far["step"]>=len(act):raise ValueError("Bad actuator clock")
            data=dict(id=c["id"],game=i,leg=j,return_scored=o["near_landed"],h=h,
                      gap=far["time"]-p["near_contact"]["time"],
                      prior_ref=act[p["near_contact"]["step"]].tolist(),far_ref=act[far["step"]].tolist(),
                      bounce_ref=act[o["near_bounce"]["step"]].tolist())
            out.append(data)
    return out


def replay(a,source,index):
    home=source["ready"];c=source["cards"][index];r=source["rows"][index]
    a.launch(r["shot"],card=c);a.partner.reset(seed=c["seed"])
    axes,*_=meta(a); qs=a._arm_ids[1][0]; ds=a._near_dofs
    original=a._event; samples=[]
    def read(e,kind):
        return dict(kind=kind,time=e["time"],step=e["step"],q=a.data.qpos[qs].copy().tolist(),
                    dq=a.data.qvel[ds].copy().tolist(),ref=a.data.ctrl[axes].copy().tolist())
    def watch(kind,**fields):
        z=original(kind,**fields)
        e=a.events[-1]
        if e["time"] > .0001:
            if kind=="contact" and fields.get("side")==-1:samples.append(read(e,"far_contact"))
            if kind=="contact" and fields.get("side")==1:samples.append(read(e,"own_contact"))
            if kind=="separation" and fields.get("collider")=="learner_racket":
                samples.append(read(e,"own_separation"))
            if kind=="legal_return":
                samples.append(read(e,"near_bounce" if fields.get("side")==-1 else "far_bounce"))
        return z
    n=min(len(r["actions"]),r["placements"]["delivered"][8]["near_bounce"]["step"]+1
          if len(r["placements"]["delivered"])>8 else len(r["actions"]))
    with patch.object(a,"_event",watch):
        for u in r["actions"][:n]:a.exchange(u,mpc.FAR_COMMAND)
    if digest_json(a.events)!=digest_json([e for e in r["events"] if e["time"]<=a.data.time+1e-8]):
        raise ValueError(f"Archived native events changed on {c['id']}")
    by={(s["kind"],round(s["time"],8)):s for s in samples}
    rows=[]
    for j in range(1,len(r["placements"]["delivered"])):
        p,o=r["placements"]["delivered"][j-1:j+1];far=o["far_contact"]
        if not p["near_landed"] or far["time"]>a.data.time+1.e-8:continue
        close=o["near_bounce"]
        if close["time"]>a.data.time+1.e-8:continue
        hit=p["near_contact"]; h=projected_height(o["receive_line"]) if o["receive_line"] else None
        seq=by["own_contact",round(hit["time"],8)]
        before=by["far_contact",round(far["time"],8)]
        bounce=by["near_bounce",round(close["time"],8)]
        rows.append(dict(id=c["id"],game=index,leg=j,paid=bool(o["near_landed"]),h=h,
                        outbound_time=far["time"]-hit["time"],near_time=close["time"]-far["time"],
                        at_contact=seq,at_far=before,at_bounce=bounce))
    return dict(id=c["id"],game=index,played_ticks=n,matched_event_prefix=True,rows=rows,
                actuator_order_q=list(map(int,qs)),actuator_order_dq=list(map(int,ds)))


def run():
    source=_read(SOURCE);home=source["ready"]
    receipt=dict(source=_hash(SOURCE),ready=home,selection=scope(source),replays=[],complete=False)
    if OUT.exists():
        d=_read(OUT)
        if any(d[k]!=receipt[k] for k in ("source","ready","selection")):raise ValueError("Changed physical recovery audit")
        receipt=d
    with enabled(),mpc.centered(home):
        a=mpc.arena(width=64,height=48)
        try:
            receipt["reference"]=reference_summary(a,source)
            ROOT.mkdir(exist_ok=True,parents=True)
            for index in receipt["selection"][len(receipt["replays"]):]:
                r=replay(a,source,index); receipt["replays"].append(r)
                receipt["complete"]=len(receipt["selection"])==len(receipt["replays"])
                _write(OUT,receipt)
                print(r["id"],len(r["rows"]),r["played_ticks"],flush=True)
        finally:a.close()


def stats(x):
    if len(x)==0:return {}
    a=np.asarray(x)
    return dict(n=len(a),p10_median_p90=np.quantile(a,[.1,.5,.9]).tolist(),peak=float(a.max()))


def summarize():
    d=_read(OUT);home=np.array(d["ready"]);u=d["reference"];rows=[r for v in d["replays"] for r in v["rows"]]
    desc={k:stats([np.max(np.abs(np.array(r[k])[:5]-home[:5])) for r in u])
          for k in ("prior_ref","far_ref","bounce_ref")}
    physical={}
    for k in ("at_contact","at_far","at_bounce"):
        b=[r[k] for r in rows]
        q=np.asarray([r["q"][:5] for r in b]);dq=np.asarray([r["dq"][:5] for r in b])
        delta=q-home[:5]
        dist=np.max(abs(delta),axis=1);vel=np.max(abs(dq),axis=1)
        prev=np.asarray([r["at_contact"]["q"][:5] for r in rows])-home[:5]
        coef=np.sum(delta*prev,axis=1)/np.maximum(1e-9,np.sum(prev**2,axis=1))
        physical[k]=dict(max_joint_distance=stats(dist),max_joint_speed=stats(vel),prior_posture_alignment=stats(coef),
                         fraction_above_100_mrad=float(np.mean(dist>.1)),
                         fraction_above_05_rad_per_s=float(np.mean(vel>.5)))
    report=dict(source=d["source"],complete=d["complete"],n_replays=len(d["replays"]),reference=desc,
                physical=physical,contact_delay_s=stats([r["outbound_time"] for r in rows]),
                fork_source_hash=_hash(OUT))
    if CLOCK.exists():
        opt=_read(CLOCK); r=[r for v in opt["replays"] for r in v["rows"]]
        both=[v for v in r if v["pair"] is not None and v["motion"] is not None]
        first=[v for v in r if v["one"] is not None and v["motion"] is not None]
        ms=lambda v:1000.*np.asarray(v)
        report["optical_clock"]=dict(source=_hash(CLOCK),holds=len(r),motion_count=sum(v["motion"] is not None for v in r),
                 paired_count=len(both),single_count=len(first),
                 motion_delay_after_far_ms=stats(ms([v["motion"]["tick"]*DT-v["far"] for v in r if v["motion"]])),
                 motor_minus_single_ms=stats(ms([(v["motion"]["tick"]-v["one"]["tick"])*DT for v in first])),
                 motor_minus_pair_ms=stats(ms([(v["motion"]["tick"]-v["pair"]["tick"])*DT for v in both])),
                 leads_pair=sum(v["motion"]["tick"]<v["pair"]["tick"] for v in both),
                 ties_pair=sum(v["motion"]["tick"]==v["pair"]["tick"] for v in both),
                 delayed_over_one_tick_after_pair=sum(v["motion"]["tick"]-v["pair"]["tick"]>1 for v in both),
                 single_v_error=stats([v["one"]["v_error_mps"] for v in first]),
                 motion_v_error=stats([v["motion"]["v_error_mps"] for v in r if v["motion"] and v["motion"]["v_error_mps"] is not None]),
                 pair_v_error=stats([v["pair"]["v_error_mps"] for v in both]),
                 pair_p_error_m=stats([v["pair"]["p_error_m"] for v in both]),
                 motion_p_error_m=stats([v["motion"]["p_error_m"] for v in r if v["motion"] and v["motion"]["p_error_m"] is not None]))
    _write(ROOT/"summary.json",report); print(report,flush=True)


def observe_clock(a,resources,source,index):
    cam,rig,*_=resources; c=source["cards"][index]; game=source["rows"][index]
    home=np.asarray(source["ready"]); cmd=integrate(a,home,game["actions"]); rows=[]
    a.launch(game["shot"],card=c); a.partner.reset(seed=c["seed"])
    eye=mpc.Vision(rig,a.control_dt,raw=True);eye.eye=mpc.LearnedOptics(eye.eye,OPTIC)
    events=game["placements"]["delivered"][1:9]
    k=0; wait=None
    for t,u in enumerate(game["actions"]):
        now=t*DT
        x=mpc.observed(eye,t,cam.capture() if t%2==0 else None,a.joints)
        if k>=len(events):break
        o=events[k]; far=o["far_contact"]["time"]; bounced=o["near_bounce"]["time"]
        if now>=far and now<bounced:
            if wait is None:wait=dict(stage=dict(far=far,bounce=bounced,leg=o["leg"],id=c["id"],
                                                one=None,pair=None,motion=None),last=None)
            r=wait["stage"];last=wait["last"]; frame=eye.eye.latest
            xyz0=a.ball.copy(); vel0=a.velocity.copy()
            p=None if x is None else float(np.linalg.norm(x[:3]-xyz0))
            v=None if x is None else float(np.linalg.norm(x[3:6]-vel0))
            f=None if frame is None else float(frame.time)
            if x is not None and f is not None and far<=f and x[4]<-.90 and 0.<=now-f<.085:
                s=dict(tick=t,sighting=f,x=x.tolist(),p_error_m=p,v_error_mps=v)
                if r["one"] is None:r["one"]=s
                if x[4]<-1.3 and (last is None or last["sighting"]<f):
                    if (r["pair"] is None and last is not None and f-last["sighting"]<=.089
                        and np.linalg.norm(x[3:6]-last["x"][3:6])<1.45):
                        r["pair"]=s
                    wait["last"]=s
            if r["motion"] is None and np.max(abs(cmd[t+1,:5]-home[:5]))>.005:
                r["motion"]=dict(tick=t,p_error_m=p,v_error_mps=v,
                                 max_ref_delta_rad=float(np.max(abs(cmd[t+1,:5]-home[:5]))))
        elif wait is not None and now>=bounced:
            rows.append(wait["stage"]);wait=None;k+=1
        a.exchange(u,mpc.FAR_COMMAND)
    expected=[e for e in game["events"] if e["time"]<=a.data.time+1.e-8]
    if digest_json(a.events)!=digest_json(expected):raise ValueError("Optical clock replay altered native event prefix")
    return dict(id=c["id"],index=index,rows=rows,events=_hash(SOURCE),n_events=len(expected))


def optical():
    d=_read(OUT);source=_read(SOURCE)
    if not d["complete"] or d["source"]!=_hash(SOURCE):raise ValueError("Unverified recovery game prefix")
    selection=d["selection"][::2]; result=dict(source=_hash(OUT),selection=selection,replays=[])
    if CLOCK.exists():
        old=_read(CLOCK)
        if any(old[k]!=result[k] for k in ("source","selection")):raise ValueError("Changed public measurement")
        result=old
    with enabled(),mpc.centered(source["ready"]):
        a=mpc.arena(); res=mpc.resources(a)
        try:
            for i in selection[len(result["replays"]):]:
                q=observe_clock(a,res,source,i);result["replays"].append(q);_write(CLOCK,result)
                print("optical exact",q["id"],len(q["rows"]),flush=True)
        finally:res[0].close();a.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=("run","optical","report"))
    mode=parser.parse_args().mode;{"run":run,"optical":optical,"report":summarize}[mode]()
