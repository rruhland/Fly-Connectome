"""Learn varied legal departures on exact attained bodies and redraw only the next goal."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import qmc

from . import tt55_paired_afterstate as paired
from . import tt105_generate_return_effects as local
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import BallFlight, Rollout
from .tt38_motorcoach import AIM
from .tt39_opportunity_map import projected_height
from .tt40_long_low import same_trace
from .tt55_midline_margin import physical_contacts
from .tt69_clamp_school import physical
from .tt37_opponent_audit import guarded, verify_clearance
from .tt54_training_speedups import enabled


ROOT=Path("artifacts/tt113_outgoing_families")
PLAN=ROOT/"protocol.json"
OUT=ROOT/"paired.json.gz"
SOURCE=Path("artifacts/tt107_continued_interception/live.json.gz")
mpc=paired.mpc
DT=mpc.DT
WINDOW=22
BUDGET=144
BOUNDS=np.array([.36,.28,.36,.36,.50])


def departure(r,j):
    o=r["placements"]["delivered"][j]; contact=o["near_contact"]["time"]
    e=next(e for e in r["events"] if e.get("collider")=="learner_racket" and
           contact<e["time"]<contact+.10)
    land=next(e for e in r["events"] if e["kind"]=="legal_return" and e["side"]==1 and e["time"]>contact)
    return o,e,land


def height(o):
    p=o["receive_line"]
    return None if p is None else float(projected_height(p))


def freeze():
    source=_read(SOURCE); used=set(); registry=[]
    pool={"transition":[],"ordinary":[]}
    for i,c in enumerate(source["cards"][:24]):
        if c["id"]==7935:continue  # no record-game donor or fork
        r=source["rows"][i]
        for j,o in enumerate(r["placements"]["delivered"][:7]):
            h=height(o)
            if (not o["near_landed"] or h is None or h<1.005 or o["near_contact"]["step"]+5>=len(r["actions"])):
                continue
            far=o["far_contact"]["time"]; near=o["near_bounce"]["time"]
            sep=next((e for e in r["events"] if e.get("collider")=="rival_racket" and far<e["time"]<near),None)
            if sep is None:continue
            anchor=sep["step"]+2; hit=o["near_contact"]["step"]; n=hit-anchor
            if n<16 or n>45:continue
            key="ordinary" if h>=1.047 else "transition"
            pool[key].append(dict(game=i,id=c["id"],leg=j,kind=key,h=h,anchor=anchor,contact=hit))
    rng=np.random.default_rng(11340273)
    for s in range(3):
        for key in ("transition","ordinary"):
            options=[r for r in pool[key] if r["id"] not in used]
            x=options[int(rng.integers(len(options)))];used.add(x["id"])
            x["seeds"]=rng.integers(1,2**30,6).tolist();registry.append(x)
    p=dict(source_sha256=_hash(SOURCE),cases=registry,ready=source["ready"],native_per_family=BUDGET,
           layout="Three transition and three ordinary releases from first 24, with a previously scored stroke. No following trajectory or return used for selection. Different native outcomes on original and six common unseen powered independent goals. Two split folds: choose an achieved contender on 3 draws and measure current+next on the other 3. Applies only as private practice, not a causal deployed selector.")
    if PLAN.exists():
        if p!=_read(PLAN):raise ValueError("TT113 sealed physical cohort changed")
    else:ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print("paired assignments",[(r["id"],r["leg"],r["kind"]) for r in registry],flush=True)


def integrate(a,initial,actions):
    axes=a._arm_ids[1][2]; lo=a._joint_low[axes];hi=a._joint_high[axes]
    stride=a._joint_increments[axes]*(a.control_dt/a.model.opt.timestep)
    q=np.empty((len(actions)+1,6));q[0]=initial
    for i,u in enumerate(actions):q[i+1]=np.clip(q[i]+stride*u,lo,hi)
    return q


def basis(a,source,exclude,ready):
    """Phase-normalized, effect-conditioned whole motor directions from other paid moves."""
    X=[]; U=[]; Y=[]; count=set()
    for c,r in zip(source["cards"],source["rows"],strict=True):
        if c["id"] in exclude or c["id"]==7935:continue
        q=integrate(a,ready,r["actions"])
        for j,o in enumerate(r["placements"]["delivered"]):
            h=height(o)
            if not o["near_landed"] or h is None:continue
            o,e,land=departure(r,j); hit=o["near_contact"]["step"]
            if hit<WINDOW+2 or hit+4>=len(q):continue
            z=q[hit-WINDOW:hit+5,:5]; z=z-z[0]
            line=o["receive_line"]
            X.append(np.r_[line["xyz"][::2],line["velocity"],q[hit-WINDOW,:5]])
            U.append(z);Y.append(np.r_[e["velocity"],land["location"][:2],e["spin"][:2]]); count.add(c["id"])
    X,U,Y=map(np.array,(X,U,Y))
    x=(X-X.mean(0))/np.maximum(.025,X.std(0));x=np.c_[np.ones(len(x)),x]
    u=U.reshape(len(U),-1);y=(Y-Y.mean(0))/np.maximum(.065,Y.std(0))
    Q=np.linalg.solve(x.T@x+8*np.eye(x.shape[1]),x.T@np.c_[u,y])
    ru=u-x@Q[:,:u.shape[1]];ry=y-x@Q[:,u.shape[1]:]
    coeff=np.linalg.solve(ry.T@ry+16*np.eye(ry.shape[1]),ry.T@ru)
    _,_,v=np.linalg.svd(ru,full_matrices=False)
    modes=np.concatenate((coeff[:5],v[:3]),axis=0).reshape(-1,WINDOW+5,5)
    modes=modes/np.maximum(.035,np.max(abs(modes/BOUNDS),axis=(1,2),keepdims=True))*0.6
    return modes,dict(windows=len(U),source_releases=sorted(count))


def lex_goal(values,feedback):
    return np.c_[values[:,3]/.32,values[:,4]/.32,values[:,8]/.17,
                 feedback[:,2]/.85,feedback[:,3]/.95,feedback[:,4]/.85]


def sample(a,base,case,modes,family):
    """Generate distinct legal outcomes, not trajectories all aiming at one point."""
    r=Rollout(a,1);eta=case["contact"]-case["anchor"]
    # The batch runs for the number of supplied command frames, not the
    # impact cutoff plus an implicit tail. Give it the entire far flight
    # and rebound. Hold the already issued last reference as needed.
    n=eta+77; base=mpc.tail(base,n)
    x=np.arange(n);naxis=local.WIDTH if family=="local" else len(modes)+3
    grid=qmc.Sobol(naxis,scramble=True,seed=case["id"]+113*int(family=="early")).random_base2(8)
    z=(2*grid[:BUDGET]-1)
    g=np.broadcast_to(base,(len(z),len(base),6)).copy()
    if family=="local":
        on=max(0,case["bounce"]-case["anchor"]+2)
        for i,w in enumerate(z):
            part=local.alternatives(mpc.tail(base[on:],mpc.HORIZON),(eta-on)*DT,1.35*w)
            j=min(n-on,len(part));g[i,on:on+j]=part[:j]
    else:
        clock=np.clip((x-(eta-WINDOW))/max(1,WINDOW)*(WINDOW),0,WINDOW+4)
        env=np.minimum(1.,(x+1)/min(10,.45*eta))**2
        shapes=np.array([np.stack([np.interp(clock,np.arange(WINDOW+5),col) for col in m.T],axis=1)
                         for m in modes])
        for i,w in enumerate(z):
            shift=w[-3]*3.1*env+w[-2]*(x-eta)*.12*env
            rephase=np.clip(x+shift,0,n-1)
            g[i]=np.column_stack([np.interp(rephase,x,col) for col in base.T])
            g[i,:,:5]+=env[:,None]*(np.einsum("i,ijk->jk",1.15*w[:len(modes)],shapes)+
                                         w[-1]*.13*np.r_[.45,-.50,.58,-.41,.64])
    g[0]=base
    f=np.zeros((len(g),9));rates,values=r.trajectories(g,AIM,(eta+11)*DT,feedback=f)
    legal=np.isfinite(values[:,0]);desc=lex_goal(values,f)
    # Filter genuinely legal departures and keep private far-ball returns
    # within a broad physically reachable rectangle, with no fixed aim.
    green=legal & (values[:,5]>.022) & (abs(values[:,3])<.60) & (values[:,4]>.27) & (values[:,8]>.78)
    anchor=desc[0] if green[0] else np.nanmedian(desc[green],axis=0) if green.any() else np.zeros(desc.shape[1])
    support=np.where(green)[0]; scores=[]
    offered=1 if family=="local" else 3
    for j in range(offered):
        if not len(support):break
        other=[anchor,*[desc[k] for k in scores]]
        delta=np.min([np.linalg.norm(desc[support]-p,axis=1) for p in other],axis=0)
        # Physical family diversity first, but no reward for extreme
        # theoretical shapes unlikely to be playable for the far paddle.
        reward=delta+.12*np.clip(values[support,5]/.14,0.,1.)-.25*np.maximum(abs(values[support,6])-.42,0.)
        best=int(support[np.argmax(reward)])
        if max(delta)<.32:break
        scores.append(best);support=support[support!=best]
    rows=[]
    for k in scores:
        end=min(len(rates[k]),int(np.ceil(values[k,1]/DT))+5)
        rows.append(dict(family=family,case_index=int(k),controls=rates[k,:end].tolist(),
                         predicted=values[k].tolist(),departure_proxy=f[k].tolist()))
    return rows,dict(n=len(g),nominal_legal=int(legal.sum()),playable_nominal=int(green.sum()),submitted=len(rows),
                     earliest_nominal_fields=values[0].tolist() if legal[0] else None)


def attain(a,guard,saved,record,c,case,move):
    """Exact physical paid stroke before adding any virtual sensing claims."""
    state=saved[0];state.restore(a);a.sample_clearance(False);guarded(a,guard)
    fork=case["anchor"]; j=case["leg"]; seen=[]; controls=move["controls"]; actual=[]
    start=float(a.data.time)
    try:
        with physical_contacts(a,seen):
            for u in (controls+[[0.]*6]*94):
                actual.append(u)
                _,_,done,cap,info=a.exchange(u,mpc.FAR_COMMAND)
                if any(e["kind"]=="legal_return" and e["side"]==1 for e in info["events"]) or done or cap:break
        placed=a.point_placements(); result=placed["delivered"]; target=record["placements"]["delivered"][j]
        o=result[j] if len(result)>j else None; match=bool(o and all(same_trace(o[k],target[k]) for k in ("far_contact","near_bounce")))
        paid=bool(match and o["near_landed"])
        clearance=a.clearance_result()
        if clearance["samples"]!=round((a.data.time-start)/a.model.opt.timestep):raise ValueError("Missing actual candidate solver clearance")
        inspect=dict(**move,actual_match=match,paid=paid,clearance=clearance,physical_contacts=seen,
                     events=a.events[saved[4]:])
        if not paid or clearance["penetration_samples"]:
            return inspect,None
        row=dict(shot=record["shot"],events=a.events.copy(),placements=placed,
                 actions=record["actions"][:fork]+actual)
        _,dep,land=departure(row,j)
        return inspect,dict(row=row,arm=dict(anchor=fork,leg=j+1,depart=dep,landing=land))
    finally:a.sample_clearance(False)


def run():
    p=_read(PLAN);source=_read(SOURCE);ids={r["id"] for r in p["cases"]}
    if p["source_sha256"]!=_hash(SOURCE):raise ValueError("Changed original full points")
    hold=_read(paired.season.CARRY); rank=paired.season.fresh.shot.Coverage(_read(paired.season.fresh.RISK))
    d=dict(protocol=_hash(PLAN),rows=[])
    if OUT.exists():
        d=_read(OUT)
        if d["protocol"]!=_hash(PLAN):raise ValueError("Changed paired physical test")
    with np.load(mpc.BANK) as bank:raw=mpc.DeepField(bank,"local")
    ready=p["ready"]
    with enabled(),mpc.centered(ready):
        a=mpc.arena(); cad=mpc.arena(width=64,height=48,detail="cad")
        guard=physical.GripClearance(cad.model,stock=True)
        resources=mpc.resources(a); camera=resources[0]; flight=BallFlight(a)
        with patch.object(mpc,"Fragments",lambda f,e:paired.course.Carried(f,e,practice=[paired.course.PRACTICE],held=ids)):
            actor=paired.season.Player(mpc.BANK,raw,variant="elastic",budget=28,coverage=rank)
        try:
            paired.course.resume(actor,paired.season.CARRY.with_suffix("").with_suffix(".npz"),hold)
            modes,train=basis(a,source,ids,ready);d["basis"]=train;d["basis_sha"]=digest_json(modes.tolist())
            for case0 in p["cases"][len(d["rows"]):]:
                c=source["cards"][case0["game"]];rr=source["rows"][case0["game"]]; anchor=case0["anchor"];j=case0["leg"]
                offer=rr["placements"]["delivered"][j];case=dict(case0,bounce=offer["near_bounce"]["step"])
                saved=paired.prepare(a,resources,actor,c,rr,dict(anchor=anchor,leg=j+1),ready)
                issued=rr["actions"][anchor:anchor+100]
                base=integrate(a,a.data.ctrl[a._arm_ids[1][2]].copy(),issued)[1:]
                old=dict(family="original",controls=rr["actions"][anchor:case["contact"]+6]); options=[old]; reports={}
                for k in ("local","early"):
                    found,reports[k]=sample(a,base,case,modes,k);options.extend(found)
                attempts=[]
                for w in options:
                    obs,paid=attain(a,guard,saved,rr,c,case,w)
                    obs["draws"]=[]
                    if w["family"]=="original" and not paid:raise ValueError("Historical paid tape no longer paid")
                    if paid is not None:
                        obs["actual_departure"]=paid["arm"]["depart"]
                        obs["actual_landing"]=paid["arm"]["landing"]
                        for seed in case["seeds"]:
                            v=paired.replay(a,resources,actor,flight,saved,dict(card=c),paid["row"],paid["arm"],seed,ready)
                            obs["draws"].append(v)
                    attempts.append(obs)
                    print("branch",c["id"],j,w["family"],obs["paid"],[v["landed"] for v in obs["draws"]],
                          [None if not v["geometry"] else round(v["geometry"][0],3) for v in obs["draws"]],flush=True)
                if any(a["draws"] and [v["goal"] for v in a["draws"]]!=[v["goal"] for v in attempts[0]["draws"]] for a in attempts):
                    raise ValueError("Unequal independent far requests")
                d["rows"].append(dict(case=case,reports=reports,attempts=attempts));d["complete"]=len(d["rows"])==len(p["cases"])
                _write(OUT,d)
        finally:actor.close();camera.close();cad.close();a.close()


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__);args.add_argument("mode",choices=("plan","run"))
    a=args.parse_args(); freeze() if a.mode=="plan" else run()
