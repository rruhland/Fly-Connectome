"""Freeze the prior near-side planner and measure its capacity against TT463."""
from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch
import numpy as np

from . import tt381_joint_height_opponent as history
from . import tt458_earned_policy as direct
from . import tt463_reactive_repair as far
from . import tt462_streak_match as match
from . import tt46_continuous_season as season
from . import tt460_opening_repertoire as alignment
from . import tt395_optical_board as optical_board
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

motor=direct.motor
G=history.G
MP=G.MP
ROOT=Path("artifacts/tt476_teacher_capacity")
PLAN=ROOT/"protocol.json"
BANK=history.SOURCE
SEED=4761204
TEACHER=None
RAW=None
SERIAL=None
ROLES=("direct","teacher")


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p["pins"].items()):raise ValueError("A sealed policy, law or native source changed")
        return p
    ROOT.mkdir(exist_ok=True,parents=True)
    pp=G.COURSE
    pool,raw=match.measured()
    _,_,seeds,deny,limits,_=pool.reference.candidate_pool()
    manifests=set(G.manifests(before=476))
    for d in ROOT.parent.glob("tt4[34567][0-9]_*"):
        if d==ROOT:continue
        for pat in ("*plan.json","**/protocol.json","*starts.json"):
            manifests.update(d.glob(pat))
    for p in manifests:
        for r in G.fresh.records(_read(p)):
            i=r.get("id",r.get("release"))
            if isinstance(i,int):deny.add(i)
            seeds.update(r[k] for k in ("seed","reply_seed") if isinstance(r.get(k),int))
    def fp(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    known={fp(i) for i in deny if i in raw};ids=[]
    for i in sorted(pool.eligible(raw,deny,limits)):
        if i%16==12 and fp(i) not in known:ids.append(i);known.add(fp(i))
    rng=np.random.default_rng(SEED);rng.shuffle(ids)
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(s);return s
    cards=[]
    for exposure in ("compact","lateral"):
        sample=[dict(pool.card(i,"full",j,seed()),opening="random",profile="reach",
                     exposure=exposure,reply_seed=seed()) for j,i in enumerate(ids[:64])]
        del ids[:64]
        sample.sort(key=lambda c:motor.draw(c,0)[0])
        for group in np.array_split(np.arange(len(sample)),3):
            cards.extend(sample[int(i)] for i in rng.choice(group,2,replace=False))
    rng.shuffle(cards);cards=[dict(r,index=j) for j,r in enumerate(cards)]
    with np.load(G.weights(BANK)) as old:
        serial=int(old["serial"])
    doc=_read(BANK);old_ready=_read(motor.T.b.SOURCE)["ready"]
    ready=_read(MP.BANK.with_suffix(".json"))["ready"]
    if doc["ready"]!=ready or old_ready!=ready:raise ValueError("The two bodies do not share a prepared posture")
    p=dict(schema="TT476-frozen-planner-teacher-capacity",teacher=str(BANK),teacher_serial=serial,
           teacher_source_gains="TT360 independent ordinary comparison 58 vs 41 for the high-varied bank; "
           "TT381 broad mixed physical results 26 paid on 32 offers, median 3.",
           ready=ready,assessment=cards,shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in cards},
           pins={str(z):_hash(z) for z in (G.FEEDS,BANK,G.weights(BANK),direct.lesson.MODEL,MP.BANK,pp.PRACTICE,
                                          pp.OPTIC,season.fresh.RISK,Path(far.__file__),Path(MP.__file__),
                                          Path(motor.__file__),Path(history.__file__),Path(G.__file__),Path(direct.__file__))},
           status="The near teacher may search the nominal simulator on its sensor-estimated state. The nearer "
           "direct learner never searches. Both are frozen and use the same current physical TT463 far policy.",
           decision="Keep all sealed launches, label genuine missing feeds separately, and do not tune or select an "
           "alternate near planner after viewing any score. Material remaining headroom requires higher legal median, "
           "fewer playable opening faults and more total powered replies on the assigned panel.")
    _write(PLAN,p);return p


def worker(cores,role):
    global TEACHER,RAW,SERIAL
    motor.worker(cores)
    if role!="teacher":return
    p=seal();bank=G.weights(BANK)
    with np.load(MP.BANK) as f:
        RAW=MP.DeepField(f,"local")
    rank=season.fresh.shot.Coverage(_read(season.fresh.RISK))
    with patch.object(MP,"Fragments",lambda f,e:G.COURSE.Carried(
            f,e,practice=[G.COURSE.PRACTICE],held={c["id"] for c in p["assessment"]})):
        TEACHER=G.ContinuePlayer(MP.BANK,RAW,coverage=rank,variant="elastic",budget=28)
    with np.load(bank) as d:SERIAL=int(d["serial"])
    doc=_read(BANK)
    G.COURSE.resume(TEACHER,bank,dict(doc,rows=[None]*(SERIAL-len(doc["rows"]))+doc["rows"]))
    if TEACHER.priors.digest()!=doc["rows"][-1]["memory"]["after"]:
        raise ValueError("The prospective teacher does not contain the exact frozen acquired bank")


def teacher_one(c,shot):
    a,res=motor.WORLD[0]; cam,rig,stride,lo,hi=res
    model=TEACHER;model.serial=SERIAL+c["index"]
    ready=np.asarray(seal()["ready"])
    signed=[];timed=[]
    step=model.step;search=model.search
    def trace(t,eye,x,q,ref,base):
        if t!=len(signed):raise ValueError("Missing actual issued control clock")
        p=dict(t=t,x=None if x is None else np.asarray(x).tolist(),q=np.asarray(q).tolist(),
               ref=np.asarray(ref).tolist(),base_ref=np.asarray(base).tolist())
        out=step(t,eye,x,q,ref,base)
        p["teacher_ref"]=np.asarray(out).tolist();signed.append(p)
        return out
    def measured(*args,**kw):
        start=process_time();v=search(*args,**kw)
        timed.append(process_time()-start);return v
    with (patch.object(model,"step",trace),patch.object(model,"search",measured),
          patch.object(motor.C.core,"draw",motor.draw)):
        row=MP.play(a,cam,rig,stride,lo,hi,ready,c,shot,RAW,model,G.COURSE.OPTIC,"frozen",2**31-1)
    if len(signed)!=len(row["actions"]) or row["memory"]["before"]!=row["memory"]["after"]:
        raise ValueError("Learner changed bank or lost actual observations")
    for z,u in zip(signed,row["actions"],strict=True):
        expected=np.clip((np.clip(z["teacher_ref"],lo,hi)-z["ref"])/stride,-.8,.8)
        if not np.array_equal(expected,u):raise ValueError("Recorded row mismatched actual physically issued action")
        z["u"]=u
    row["public_demonstration"]=signed
    row["near_effort"]=dict(search_calls=len(timed),search_cpu_s=sum(timed),maximum_search_cpu_s=max(timed,default=0.),
                            native_nominal_continuation=model.continuation is not None,planner=row["planner"])
    return row


def direct_one(c,shot):
    field=direct.Player(_read(direct.lesson.MODEL))
    row=motor.play(motor.WORLD[0],c,shot,"proposal",field)
    q=[]
    for (t,x,a,ref,u),v in zip(row["public"],row["actions"],strict=True):
        if u!=v:raise ValueError("TT458 trace does not match actually issued command")
        q.append(dict(t=t,x=x,q=a,ref=ref,u=u))
    row["public_demonstration"]=q
    row["near_effort"]=dict(search_calls=0,search_cpu_s=0.,selected=field.option)
    return row


def terminal_metadata(events, *, truncated=False, seconds=None, clocks=None):
    official=next((e for e in reversed(events) if e["kind"] in ("point","let","timeout")),None)
    if official is not None:return official, bool(truncated or official["kind"]=="timeout")
    if truncated:
        # Wrapper metadata only. Never invent a native score or insert an event into the real tape.
        return dict(kind="timeout",reason="native_truncated_flag",time=seconds,step=clocks,metadata_only=True),True
    raise ValueError("Point ended without a referee event or a native truncation flag")


def censor_sidecar(row):
    q=row["summary"];term=q["terminal"]
    if not q.get("native_truncated",term["kind"]=="timeout"):return
    part=ROOT/"censored"
    part.mkdir(exist_ok=True)
    raw=next((ev for ev in reversed(row["record"]["events"]) if ev["kind"]=="timeout"),None)
    public=rally_outcomes(row["record"]["events"])
    last="none" if not public else ("unresolved_not_arm_fault" if public[-1]["reward"] is None
                                        else "legal_last_return" if public[-1]["legal"] else "scored_arm_fault")
    data=dict(id=row["id"],role=row["role"],native_truncated=True,official_timeout_event=raw,metadata=term,
              actual_signed_clocks=len(row["record"]["actions"]),
              physical_legal_lower_bound=q["legal"],last_offer_status=last,tape_digest=digest_json(row["record"]["actions"]),event_digest=digest_json(row["record"]["events"]))
    _write(part/f"{row['role']}-{row['id']}.json",data)


def run_one(job):
    c,shot,role=job
    intervention=[];a=motor.WORLD[0][0];prev=a.launches
    begin=process_time();wall=perf_counter()
    with far.enabled(intervention):
        row=teacher_one(c,shot) if role=="teacher" else direct_one(c,shot)
    events=row["events"];place=row["placements"]
    if a.launches!=prev+1 or any(d["target"]!=list(motor.draw(c,d["leg"])) for d in place["requested"]):
        raise ValueError("A teacher altered the physical opponent's release or nominal drawing law")
    outcome=rally_outcomes(events)
    if (len(outcome)!=len(place["delivered"]) or
            sum(v["legal"] for v in outcome)!=row["score"]["learner"]):
        raise ValueError("Publicly scored responses diverge from physical adjudication")
    terminal,censored=terminal_metadata(events,truncated=bool(a.truncated),seconds=float(a.data.time),clocks=len(row["actions"]))
    points=sum(v["legal"] for v in outcome)
    powered=sum(v["powered"] for v in outcome)
    if terminal["kind"]=="point" and sum(v["won_on_return"] for v in outcome)!=points-powered:
        raise ValueError("A well-scored unpowered return lacks an actual opponent fault")
    summary=dict(legal=points,powered=powered,point_winning_returns=sum(v["won_on_return"] for v in outcome),
                 missed_opening=bool(outcome and outcome[0]["reward"]==0),opening=None if not outcome else outcome[0]["reward"],
                 offers=len(outcome),eligible_opening=bool(outcome),terminal=terminal,native_truncated=censored,
                 played_s=float(a.data.time),control_dt=a.control_dt,ticks=len(row["actions"]),cpu_s=process_time()-begin,wall_s=perf_counter()-wall,
                 far_recovery_cpu_s=sum(x.get("cpu_s",0.) for x in intervention),far_recovery_attempts=len(intervention),
                 near_effort=row["near_effort"])
    return dict(id=c["id"],field=c["exposure"],role=role,summary=summary,record=row,far_interventions=intervention)


def run(role,cores,start=0,stop=None):
    p=seal();root=ROOT/role;root.mkdir(exist_ok=True);pin=_hash(PLAN)
    def path(c):return root/f"{c['index']:03d}.json.gz"
    cases=[]
    for c in p["assessment"][start:stop]:
        if path(c).exists():
            q=_read(path(c))
            if q["plan"]!=pin or q["id"]!=c["id"]:raise ValueError("Existing point differs from registration")
            censor_sidecar(q)
        else:cases.append((c,p["shots"][str(c["id"])],role))
    if not cases:return
    with get_context("spawn").Pool(len(cores),initializer=worker,initargs=(cores,role)) as pool:
        for r in pool.imap_unordered(run_one,cases,chunksize=1):
            c=next(q for q in p["assessment"] if q["id"]==r["id"])
            _write(path(c),dict(r,plan=pin));censor_sidecar(r);v=r["summary"]
            print(role,r["id"],v["legal"],v["powered"],v["ticks"],round(v["cpu_s"],2),v["near_effort"]["search_calls"],flush=True)


def public_receipt_windows(events):
    """Assign an actual physical outcome to public-visible signals without timing native contacts."""
    offers=[];old_score_time=0.;pending=None
    for v in events:
        if v["kind"]=="legal_return":
            if v["side"]==-1:
                pending=dict(public_slot=len(offers)+1,start=max(old_score_time,v["time"]-.36),end=None)
                offers.append(pending)
            elif v["side"]==1:
                if pending is not None and pending["end"] is None:pending["end"]=v["time"]
                old_score_time=v["time"]
        elif v["kind"] in ("point","let","timeout"):
            if pending is not None and pending["end"] is None:pending["end"]=v["time"]
            break
    return offers


def frame_witnesses(r):
    """Associations from issue-aligned public signals and scores, not teacher predictions."""
    row=r["record"];ev=row["events"];o=rally_outcomes(ev);data=row["public_demonstration"]
    dt=r["summary"]["control_dt"];refs=[]
    optical=optical_board.BodyMap()
    for win,receipt in zip(public_receipt_windows(ev),o,strict=True):
        cut=win["end"]
        clip=[z for z in data if win["start"]<z["t"]*dt<cut] if cut is not None else []
        inward=[z for z in clip if z["x"] is not None and z["x"][4]<-.9 and z["x"][1]<-.72]
        t=inward[-1]["t"] if inward else None
        active=[z for z in clip if t is not None and t-8<=z["t"]<=t+8]
        departure=None
        seen=[z for z in clip if t is not None and z["t"]>=t]
        for a,b in zip(seen,seen[1:]):
            x,y=a["x"],b["x"]
            if (x is not None and y is not None and min(x[4],y[4])>.5 and x[1]<=-.65<y[1]
                    and b["t"]-a["t"]<=3):
                f=(-.65-x[1])/(y[1]-x[1]);z=np.asarray(x)+f*(np.asarray(y)-x)
                departure=z.tolist();break
        body,velocity=None,None
        if active and t is not None:
            earlier=max(active[0]["t"],t-3)
            if t>earlier:
                q0,q1=(data[j]["q"] for j in (earlier,t))
                p0,body=optical.predict([q0,q1])
                velocity=((body[:3]-p0[:3])/(dt*(t-earlier))).tolist()
                body=body.tolist()
        refs.append(dict(public_slot=win["public_slot"],legal=receipt["legal"],answer=receipt["powered"],
                         winner=receipt["won_on_return"],reward=receipt["reward"],last_inward_clock=t,
                         issues=len(active),attained_optical_blade_pose=body,attained_optical_blade_velocity=velocity,
                         q_change_early=(np.asarray(active[-1]["q"])-active[0]["q"]).tolist() if active else None,
                         observed_early_departure=departure))
    return refs



def measured_variety(r):
    """Native audit only. Describe physically received reply trajectories, not requested aims."""
    balls=r["record"]["placements"]["delivered"][1:]
    bounce=np.array([z["near_bounce"]["location"][:2] for z in balls])
    line=[z["receive_line"] for z in balls if z["receive_line"]]
    x=np.array([z["xyz"][0] for z in line])
    vel=np.array([np.linalg.norm(z["velocity"]) for z in line])
    height=np.array([z["xyz"][2] for z in line])
    interval=lambda z:[float(np.min(z)),float(np.max(z))] if len(z) else None
    return dict(actual_replies_excluding_initial_feed=len(balls),measured_receive_lines=len(line),
                near_bounce_x_m=interval(bounce[:,0]) if len(bounce) else None,
                near_bounce_y_m=interval(bounce[:,1]) if len(bounce) else None,receive_line_y_m=-1.10,
                receive_line_x_m=interval(x),receive_line_z_m=interval(height),receive_line_speed_mps=interval(vel),
                receive_line_band_m=.075,receive_line_left=int(sum(x<-.075)),receive_line_middle=int(sum(abs(x)<=.075)),
                receive_line_right=int(sum(x>.075)),median_successive_bounce_x_shift_m=float(np.median(abs(np.diff(bounce[:,0]))))
                     if len(bounce)>1 else None)


def report():
    from statistics import median
    p=seal();cards=p["assessment"];pin=_hash(PLAN)
    rows={a:[_read(ROOT/a/f"{c['index']:03d}.json.gz") for c in cards] for a in ROLES}
    for a,rr in rows.items():
        if [(r["id"],r["plan"]) for r in rr]!=[(c["id"],pin) for c in cards]:
            raise ValueError("Result is not the exact prospectively enrolled panel")
        for r in rr:censor_sidecar(r)
    def summarize(rr):
        s=[r["summary"] for r in rr]
        def censored(v):return v.get("native_truncated",v["terminal"]["kind"]=="timeout")
        med=median(v["legal"] for v in s)
        upper=median(float("inf") if censored(v) else v["legal"] for v in s)
        return dict(points=len(s),legal=sum(v["legal"] for v in s),median=med,
                    median_range_given_censoring=[med,upper if np.isfinite(upper) else None],
                    legal_is_lower_bound=any(censored(v) for v in s),
                    powered=sum(v["powered"] for v in s),longest=max(v["legal"] for v in s),
                    longest_natural=max((v["legal"] for v in s if v["terminal"]["kind"]=="point"),default=0),
                    failed_playable_openings=sum(v["missed_opening"] for v in s),
                    absent_feeds=sum(not v["eligible_opening"] for v in s),at_least_five=sum(v["legal"]>=5 for v in s),
                    first_pay=sum(v["opening"]==1 for v in s),later_pay=sum(v["legal"]-(v["opening"]==1) for v in s),
                    point_winning_returns=sum(v["point_winning_returns"] for v in s),
                    native_timeouts=sum(censored(v) for v in s),
                    lets=sum(v["terminal"]["kind"]=="let" for v in s),
                    censored_count_lower_bounds=[v["legal"] for v in s if censored(v)],
                    total_actual_ticks=sum(v["ticks"] for v in s),
                    total_cpu_s=sum(v["cpu_s"] for v in s),median_cpu_s=median(v["cpu_s"] for v in s),
                    near_search_calls=sum(v["near_effort"]["search_calls"] for v in s),
                    near_search_cpu_s=sum(v["near_effort"]["search_cpu_s"] for v in s),
                    near_nominal_candidates=sum(v["near_effort"].get("planner",{}).get("native_candidates",0) for v in s),
                    near_nominal_candidate_reuses=sum(v["near_effort"].get("planner",{}).get("reused_native_candidates",0) for v in s),
                    simulated_s=sum(v["played_s"] for v in s),far_recovery_attempts=sum(v["far_recovery_attempts"] for v in s),
                    far_recovery_cpu_s=sum(v["far_recovery_cpu_s"] for v in s))
    totals={a:summarize(v) for a,v in rows.items()}
    by_exposure={a:{w:summarize([r for r in rr if r["field"]==w]) for w in ("compact","lateral")}
                 for a,rr in rows.items()}
    physical=[]
    for x,y in zip(rows["direct"],rows["teacher"],strict=True):
        m,n=x["record"],y["record"]
        b,d=(r["placements"]["delivered"] for r in (m,n))
        same=alignment.same_feed(m,n) if b and d else False
        bit_exact=bool(b and d and direct.prior.arrival(m["events"],b[0])==direct.prior.arrival(n["events"],d[0]))
        incoming=course_attrib(m,n)
        physical.append(dict(id=x["id"],exposure=x["field"],same_opening=same,bit_exact_opening_fingerprint=bit_exact,
                             both_no_feed=not b and not d,
                             paired_first_x=[r[0]["near_bounce"]["ball"][0] if r else None for r in (b,d)],
                             paired_first_z=[r[0]["near_bounce"]["ball"][2] if r else None for r in (b,d)],
                             exact_receipt_changes=incoming,
                             earned=[x["summary"]["legal"],y["summary"]["legal"]],
                             outward_answer_rate=[x["summary"]["powered"],y["summary"]["powered"]]))
    witness=[dict(id=r["id"],field=r["field"],receipts=frame_witnesses(r)) for r in rows["teacher"]]
    w=[z for t in witness for z in t["receipts"] if z["legal"]]
    n=[z for t in witness for z in t["receipts"] if z["reward"]==0]
    if len(w)!=totals["teacher"]["legal"]:raise ValueError("A genuinely scored teacher stroke was omitted")
    demo=dict(native_teacher_legal=totals["teacher"]["legal"],public_legal_witnesses=len(w),
              scored_fault_examples=len(n),observed_failed_departures=sum(r["observed_early_departure"] is not None for r in n),
              complete_body_and_early_exit=sum(r["attained_optical_blade_velocity"] is not None and
                                               r["observed_early_departure"] is not None for r in w),
              visible_inward=sum(r["last_inward_clock"] is not None for r in w),
              measured_outward_plane=sum(r["observed_early_departure"] is not None for r in w),
              powered=sum(r["answer"] for r in w),
              one_step_labels_are_not_sufficient="Keep entire acted demonstrations. Test learned phase-conditioned body effect "
                "and measured late-inward to early-outgoing task-space trajectories, with legal negative examples and an "
                "independent student-induced-state curriculum. Nominal plans are separate and unfit as physical rewards.",
              receipts=witness)
    showcase=max(rows["teacher"],key=lambda z:z["summary"]["legal"])
    diffs=[v["earned"][1]-v["earned"][0] for v in physical]
    result=dict(protocol=pin,totals=totals,by_exposure=by_exposure,physical=physical,
                observed_point_deltas=dict(teacher_higher=sum(x>0 for x in diffs),equal=sum(x==0 for x in diffs),
                                           teacher_lower=sum(x<0 for x in diffs),median=median(diffs)),
                longest_teacher_point=dict(id=showcase["id"],**measured_variety(showcase)),
                varied_teacher_points=[dict(id=z["id"],legal=z["summary"]["legal"],**measured_variety(z))
                                       for z in rows["teacher"] if z["summary"]["legal"]>=15],
                material_teacher_advantage=(totals["teacher"]["median"]>totals["direct"]["median"]
                    and totals["teacher"]["failed_playable_openings"]<totals["direct"]["failed_playable_openings"]
                    and totals["teacher"]["powered"]>totals["direct"]["powered"]),demonstration=demo,
                scope="Independent native points with one planner-privileged teacher. Not a learner qualification or a streak.")
    _write(ROOT/"results.json",result)
    print(totals,"matched openings",sum(p["same_opening"] for p in physical),flush=True)


def course_attrib(a,b):
    P,Q=(r["placements"]["delivered"] for r in (a,b))
    z,w=(rally_outcomes(r["events"]) for r in (a,b))
    changes=[]
    for i,(x,y) in enumerate(zip(z,w,strict=False)):
        if x["reward"]==y["reward"]:continue
        lhs=dict(placements={"delivered":P[i:i+1]})
        rhs=dict(placements={"delivered":Q[i:i+1]})
        if alignment.same_feed(lhs,rhs):
            changes.append(dict(offer=i+1,direct=x["reward"],teacher=y["reward"],
                                powered=[x["powered"],y["powered"]],wins=[x["won_on_return"],y["won_on_return"]]))
    return changes


if __name__=="__main__":
    p=ArgumentParser();p.add_argument("stage",choices=("seal","direct","teacher","report"))
    p.add_argument("--cores",nargs="+",type=int,default=[2]);p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int);a=p.parse_args()
    if a.stage=="seal":
        q=seal();print("Sealed",[(c["id"],c["exposure"]) for c in q["assessment"]])
    elif a.stage=="report":report()
    else:run(a.stage,a.cores,a.start,a.stop)
