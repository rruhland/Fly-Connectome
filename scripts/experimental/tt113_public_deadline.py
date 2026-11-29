"""Do the earned outgoing alternatives still exist after a causal camera read?"""

from unittest.mock import patch

import numpy as np

from . import tt113_outgoing_families as q
from . import tt102_outgoing_choice as effect
from .tt4_transfer_trial import _hash,_read,_write


ROOT=q.ROOT
OUT=ROOT/"public-deadline.json.gz"
CASES=(11113,9665)


def timing(a,resources,actor,c,row,case,p0):
    cam,rig,stride,lo,hi=resources
    a.launch(row["shot"],card=c);a.partner.reset(seed=c["seed"]);actor.begin()
    eye=q.mpc.Vision(rig,a.control_dt,raw=True)
    eye.eye=q.mpc.LearnedOptics(eye.eye,q.paired.course.OPTIC)
    ref=np.array(p0); last=None; tick_found=None; elapsed=[]
    for t,u in enumerate(row["actions"][:case["contact"]-4]):
        j=a.joints
        x=q.mpc.observed(eye,t,cam.capture() if t%2==0 else None,j)
        actor.engine.observe(t,eye.eye,j,ref.copy())
        frame=eye.eye.latest; now=t*q.DT
        if t>=case["anchor"] and x is not None and x[4]<-1.3 and frame is not None and 0.<=now-frame.time<.085:
            if last is not None and frame.time>last[0] and frame.time-last[0]<=.089 and np.linalg.norm(x[3:6]-last[1][3:6])<1.45:
                tick_found=t;break
            if last is None or frame.time>last[0]:
                last=(frame.time,x.copy());elapsed.append([t,frame.time,x.tolist()])
        ref=np.clip(ref+stride*u,lo,hi)
        a.exchange(u,q.mpc.FAR_COMMAND)
    return tick_found,elapsed


def candidate(a,res,ready,row,case,motion):
    _,_,stride,lo,hi=res; begin=case["anchor"]
    original=q.integrate(a,ready,row["actions"][:case["contact"]+6])
    target=q.integrate(a,original[motion["early_anchor"]],motion["controls"])
    ref=original[begin].copy();u=[]; wanted=[]
    start=begin-motion["early_anchor"]+1
    for i in range(start,len(target)):
        goal=np.clip(target[i],lo,hi)
        cmd=np.clip((goal-ref)/stride,-.8,.8)
        ref=np.clip(ref+stride*cmd,lo,hi);wanted.append(goal);u.append(cmd.tolist())
    return u,np.asarray(wanted)


def own_screen(actor,commands,goals,case):
    if not actor.engine.sync():return dict(available=False,reason="public twin did not synchronize")
    steps=case["contact"]-case["anchor"]+77
    g=np.stack([q.mpc.tail(x,steps) for x in (commands,goals)])
    trans=np.empty((2,steps,17),dtype=float); measure=np.zeros((2,9))
    _,score=actor.engine.trajectories(g,q.AIM,(case["contact"]-case["anchor"]+11)*q.DT,feedback=measure,traces=trans)
    z=effect.Teacher();out=[]
    for i,y in enumerate(score):
        t=effect.from_trace(trans[i],y[2]) if np.isfinite(y[0]) else None
        out.append(dict(predicted_legal=bool(np.isfinite(y[0])),radius=None if not np.isfinite(y[0]) else float(y[12]),
                        effect=None if t is None else z.predict(t).tolist(),
                        observed_contact=bool(measure[i,1])))
    return dict(available=True,arms=out)


def run():
    d=_read(q.OUT); source=_read(q.SOURCE); plan=_read(q.PLAN);j=_read(q.paired.season.CARRY)
    if not d["complete"] or d["protocol"]!=_hash(q.PLAN):raise ValueError("Complete the fixed physical mechanism assay first")
    rank=q.paired.season.fresh.shot.Coverage(_read(q.paired.season.fresh.RISK))
    ready=plan["ready"]; rng=np.random.default_rng(1139055);out=[]
    with np.load(q.mpc.BANK) as f: raw=q.mpc.DeepField(f,"local")
    with q.enabled(),q.mpc.centered(ready):
        a=q.mpc.arena(); cad=q.mpc.arena(width=64,height=48,detail="cad")
        resources=q.mpc.resources(a); guard=q.physical.GripClearance(cad.model,stock=True); flight=q.BallFlight(a)
        with patch.object(q.mpc,"Fragments",lambda f,e:q.paired.course.Carried(f,e,practice=[q.paired.course.PRACTICE],held=set(CASES))):
            model=q.paired.season.Player(q.mpc.BANK,raw,variant="elastic",budget=28,coverage=rank)
        try:
            q.paired.course.resume(model,q.paired.season.CARRY.with_suffix("").with_suffix(".npz"),j)
            for row in d["rows"]:
                k=row["case"]
                if k["id"] not in CASES:continue
                ix=k["game"]; original=source["rows"][ix];card=source["cards"][ix];leg=k["leg"]
                paid=[a for a in row["attempts"] if a["family"]=="early" and a["draws"]]
                best=max(paid,key=lambda a:(sum(v["landed"] for v in a["draws"]),sum(
                    bool(v["geometry"] and v["geometry"][0]>=1.047) for v in a["draws"])))
                on,seen=timing(a,resources,model,card,original,k,ready)
                x=dict(source_case=k["id"],early_anchor=k["anchor"],optical_admission=on,causal_samples=seen,
                       prior_family=best["case_index"],lead_ticks=None if on is None else k["contact"]-on)
                if on is not None:
                    m=dict(best,early_anchor=k["anchor"]); case=dict(k,anchor=on)
                    # Keep the real referee and physical opponent, with
                    # three new common, diagnostic-only random goal seeds.
                    new=rng.integers(1,2**30,3).tolist()
                    saved=q.paired.prepare(a,resources,model,card,original,dict(anchor=on,leg=leg+1),ready)
                    u,g=candidate(a,resources,ready,original,case,m)
                    base=original["actions"][on:k["contact"]+6]
                    base_g=q.integrate(a,a.data.ctrl[a._arm_ids[1][2]].copy(),base)[1:]
                    eye=saved[1].install(model); enc=a.joints
                    q.mpc.observed(eye,on,resources[0].capture() if on%2==0 else None,enc)
                    model.engine.observe(on,eye.eye,enc,saved[2].copy())
                    x["public_twin"]=own_screen(model,base_g,g,case) if len(g) else None
                    options=[]
                    for family,goal in (("reference",base),("delayed-rejoin",u)):
                        w,real=q.attain(a,guard,saved,original,card,case,dict(family=family,controls=goal))
                        w["draws"]=[] if not real else [q.paired.replay(a,resources,model,flight,saved,
                             dict(card=card),real["row"],real["arm"],s,ready) for s in new]
                        if real:w.update(departure=real["arm"]["depart"],landing=real["arm"]["landing"])
                        options.append(w)
                    x.update(seeds=new,arms=options)
                    print(k["id"],"camera lead",x["lead_ticks"],x["public_twin"],
                          [(p["family"],p["paid"],[s["landed"] for s in p["draws"]]) for p in options],flush=True)
                out.append(x)
                _write(OUT,dict(source_sha256=_hash(q.OUT),role="Diagnostic on two known gains, without held performance claims",rows=out))
        finally:model.close();resources[0].close();cad.close();a.close()


if __name__=="__main__":run()
