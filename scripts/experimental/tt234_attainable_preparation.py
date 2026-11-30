"""Does nonanticipative preparation leave enough time to join actually paid strokes?"""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt234_attainable_preparation")
PLAN = ROOT / "protocol.json"
OUTPUT = ROOT / "results.json"
GATES = Path("artifacts/tt160_incoming_warning")
HUB = Path("artifacts/tt56_postures/postures.json")
LESSON = Path("artifacts/tt228_stock_depth_teacher/camera-lesson.json.gz")
CLOCK = Path("artifacts/tt232_early_flow/credit-clock.json")
EARLY, LATE, DT = "0.65", "-0.9", 1 / 60
STRIDE = .8 * .08666666666666667
K = 12
PREP = (0, 8, 12, 16, 20, 24)
SUFFIX = (3, 6, 12)
VPAD = np.array([.05, .07, .045, .40, .48, .44])


def seal():
    sources = [GATES / f"{k}.json.gz" for k in ("train", "exam")]
    p = dict(schema="tt234-distributional-attainable-preparation-1",
             files={str(f): _hash(f) for f in (*sources, HUB, LESSON, CLOCK)},
             gates=[EARLY, LATE], dt=DT, reference_stride_bound=STRIDE,
             prep_ticks=list(PREP), remaining_exact_suffix=list(SUFFIX), diverse_paid_neighbors=K,
             tuning="TT160's 48 train releases only. Have early and late public inward gates. For each queried "
                    "release exclude its whole ID from the donor bank. Each neighbor comes from a distinct "
                    "release. TT160 16 held release recordings never fit a donor, scales or coefficients. Teacher "
                    "12968 is an external branch check, not an input to the held pay model or routine fit.",
             learner_boundary="Only as-of-exposure ordinary camera ball position/velocity, encoders and already "
                    "issued reference lag are used for observed held payout classification. Later data in donor "
                    "labels are from other releases. Hypothetical capability intersection is a separate reference-"
                    "only examiner with all those historical trajectories, not a live decision.",
             advance="An operational preparatory control needs held improvement in both actual-pay Brier and miss "
                     "average precision over the same public ball/encoder baseline. It also needs evidence of "
                     "a shared attainable broad and unusual-branch handoff. No native trial from a reference-"
                     "only outer bound or an uncalibrated acceleration screen alone.",
             structural="Compare the exact reference-value box necessary and sufficient to join the known "
                        "remaining issued-reference suffix if only rate/position limits apply. It is not "
                        "sufficient to attain q, velocity, clearance or valid outgoing flight. The endpoint "
                        "acceleration proxy ignores live dynamics, uses public secants rather than instantaneous "
                        "qdot, and measures an empirical capacity scale, never a physical upper bound.")
    if PLAN.exists() and _read(PLAN) != p:
        raise ValueError("Cannot change the frozen held capability screen")
    if not PLAN.exists():
        _write(PLAN, p)
    return p


def rows(group):
    games = _read(GATES / (group + ".json.gz"))["games"]
    seen = set()
    all_results, work = [], []
    for game in games:
        seen.add(game["id"])
        for i, e in enumerate(game["examples"]):
            g = e["cues"]
            paid = bool(e["paid"])
            all_results.append(paid)
            if EARLY not in g or LATE not in g or "-0.65" not in g:
                continue
            start, end, near = (g[k] for k in (EARLY, LATE, "-0.65"))
            q, qe = np.asarray(start["q"]), np.asarray(end["q"])
            pre = g.get("1.1")
            v = np.zeros(5) if pre is None else (q - pre["q"]) / ((start["tick"]-pre["tick"]) * DT)
            ve = (qe - near["q"]) / ((end["tick"]-near["tick"]) * DT)
            duration = end["tick"]-start["tick"]
            if duration <= 0 or not end["tick"] > near["tick"] >= start["tick"]:
                raise ValueError("Cues must not use a future encoder")
            x = np.asarray(start["ball"])
            late = np.asarray(end["ball"])
            lane_x = late[0] + (late[3]/late[4]) * (-1.53-late[1])
            work.append(dict(id=game["id"], leg=i, paid=paid, x=x, q=q, v=v, qe=qe, ve=ve,
                             lag=np.asarray(start["lag"]), r=q+start["lag"], goal=qe+end["lag"],
                             ticks=duration, lead=(start["tick"]*DT-e["far_time"])*1000,
                             v_observed=pre is not None, lane=int(np.searchsorted([-.14,.14],lane_x))))
    return work, seen, dict(total=len(all_results), paid=sum(all_results), games=len(games),
                            release_count=len(seen), gated=len(work), gated_paid=sum(r["paid"] for r in work),
                            pre_velocity=sum(r["v_observed"] for r in work))


def acceleration(q0, v0, q1, v1, t):
    # Exact peak |acceleration| required by the unconstrained scalar double integrator
    # between fixed endpoint positions and velocities. Ignores all robot dynamics.
    shift = q1-q0-.5*t*(v0+v1)
    return (2*abs(shift) + np.sqrt(4*shift**2 + ((v1-v0)*t)**2))/t**2


def metrics(y, p):
    rank = rankdata(p)
    n, total = int(y.sum()), len(y)
    order = np.argsort(-p, kind="stable")
    yy = y[order]
    top = np.flatnonzero(yy)
    precision = (1+np.arange(len(top)))/(1+top)
    return dict(n=total, misses=n, brier=float(np.mean((y-p)**2)),
                roc_auc=float((rank[y].sum()-n*(n+1)/2)/(n*(total-n))),
                avg_precision=float(np.mean(precision)),
                alarm50=int(np.sum(p>=.5)), true_alarm50=int(np.sum(y & (p>=.5))))


def regression(X, y, held):
    mu, scale = X.mean(0), X.std(0)
    scale = np.where(scale < 1e-8, 1, scale)
    design = lambda u: np.c_[np.ones(len(u)), (u-mu)/scale]
    z = design(X)
    def objective(w):
        t = z @ w
        return (np.logaddexp(0,t).sum() - y @ t + 2*(w[1:] @ w[1:]),
                z.T @ (expit(t)-y) + 4*np.r_[0,w[1:]])
    fit = minimize(objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise ValueError(fit.message)
    return expit(design(held) @ fit.x)


def donor_features(c, train, scale, norm, home, kind):
    near = sorted(((float(np.linalg.norm((c["x"]-a["x"])/scale)),j)
                   for j,a in enumerate(train) if a["paid"] and c["id"]!=a["id"]))
    unique, d, cohort = set(), [], []
    for dist, index in near:
        a = train[index]
        if a["id"] in unique:
            continue
        unique.add(a["id"])
        cohort.append(a)
        d.append(dist)
        if len(cohort)==K:
            break
    if len(cohort)!=K:
        raise ValueError("Need positive demonstrations across distinct donor recordings")
    d = np.asarray(d)
    w = np.exp(-2*(d / max(.1,d[-1]))**2)
    w /= w.sum()
    x = c["x"]
    dx = np.array([a["x"] for a in cohort])
    t = np.array([a["ticks"] for a in cohort],dtype=float)
    t *= (x[1]+.9)/(dx[:,1]+.9) * (dx[:,4]/x[4])
    t = np.clip(t*DT,.12,.70)[:,None]
    r,q,v = (home,home,np.zeros(5)) if kind=="home" else (c["r"],c["q"],c["v"])
    goal,qe,ve = (np.asarray([a[k] for a in cohort]) for k in ("goal","qe","ve"))
    ref_util = np.max(abs(goal-r)/(STRIDE*t/DT),axis=1)
    acc_util = np.max(acceleration(q,v,qe,ve,t)/norm,axis=1)
    return np.r_[d[0], d @ w, ref_util @ w, np.min(ref_util), (ref_util<=1.) @ w,
                 np.log1p(acc_util) @ w, np.log1p(np.min(acc_util)), (acc_util<=1.) @ w]


def fit_held(train, exam, home, norm):
    scale = np.maximum(np.std([r["x"] for r in train],axis=0),VPAD)
    def stack(g):
        x = np.asarray([r["x"] for r in g])
        body = np.asarray([np.r_[r["q"],r["lag"]] for r in g])
        obs = np.asarray([r["v_observed"] for r in g])
        mf = np.asarray([donor_features(r,train,scale,norm,home,"measured") for r in g])
        hf = np.asarray([donor_features(r,train,scale,norm,home,"home") for r in g])
        z = np.c_[x, x**2, x[:,0]*x[:,3],x[:,2]*x[:,5],mf[:,:2]]
        b = np.c_[z,body,obs]
        return dict(optical=z, public_body=b, static_ready_margin=np.c_[b,hf[:,2:]],
                    signed_attained_margin=np.c_[b,mf[:,2:]])
    x,a = stack(train),stack(exam)
    y,paytest = (np.asarray([not r["paid"] for r in group]) for group in (train,exam))
    scores={k:regression(x[k],y,a[k]) for k in x}
    stats = {k:metrics(paytest,p) for k,p in scores.items()}
    outcome = [dict(id=r["id"],leg=r["leg"],paid=r["paid"],
                    miss={k:float(p[j]) for k,p in scores.items()})
               for j,r in enumerate(exam)]
    return stats, outcome


def intersect(box, home, n):
    a,b = np.asarray(box[0]),np.asarray(box[1])
    lo = np.maximum(a.max(0),home-n*STRIDE)
    hi = np.minimum(b.min(0),home+n*STRIDE)
    margin=(hi-lo)*.5
    return dict(low=lo.tolist(), high=hi.tolist(), binding=int(np.argmin(margin)),
                min_slack_rad=float(margin.min()), intersects=bool(np.all(lo<=hi+1e-9)),
                center=(.5*(lo+hi)).tolist())


def actor_refs(samples, lower, upper):
    targets = np.asarray([a["goal"] for a in samples])
    db = STRIDE*np.asarray([a["ticks"] for a in samples])[:,None]
    return np.maximum(targets-db,lower),np.minimum(targets+db,upper)


def acceleration_boxes(samples, lower, upper, norm):
    target,ve = (np.asarray([a[k] for a in samples]) for k in ("qe","ve"))
    t = DT*np.asarray([a["ticks"] for a in samples])[:,None]
    mid = target-.5*t*ve
    width = .25*norm*t*t - .25*ve**2/norm
    return np.maximum(mid-width,lower),np.minimum(mid+width,upper)


def coverage(box, q, candidates):
    achieved = np.all((q>=box[0]-1e-9)&(q<=box[1]+1e-9),axis=1)
    result = {}
    for lane, name in enumerate(("left","middle","right")):
        group = np.asarray([a["lane"] == lane for a in candidates])
        result[name]=[int(np.sum(achieved & group)),int(group.sum())]
    return result


def teacher_trace(home):
    source=_read(LESSON)
    if not source["qualifies"]:
        raise ValueError("This diagnostic requires the authenticated native teacher")
    a=source["capture"]
    control=a["public_rows"]
    if not a["actual_paid"] or not a["powered_answer"] or a["first_touch"]["radius_m"]>.052:
        raise ValueError("Teacher was not physically paid and answered in the original arm")
    cues = {}
    if not np.allclose(np.asarray(source["ledger"]["ready"][0])[:5]*.8, STRIDE, atol=0., rtol=1e-14):
        raise ValueError("Stock actuator slew limit changed")
    if np.max(np.abs(source["u"]))>.8+1e-12:
        raise ValueError("Teacher is outside the normalized control bound")
    for gate in (.65,-.9):
        row=next(r for r in control if r["tick"]%2==0 and r["pv"] is not None
                 and gate-.28<r["pv"][1]<=gate and r["pv"][4]<-.9)
        cues[str(gate)] = row
    u=source["ledger"]["first_usable_forecast"]["at"]
    end=int(np.floor(a["first_touch"]["t"]/DT))
    modes={}
    for name,start in (("first_specific", u), ("normal_gate",cues[EARLY]["tick"])):
        check=[]
        for k in SUFFIX:
            t = end-k
            r=np.asarray(control[t]["ref"][:5])
            need=np.ceil(abs(r-home)/STRIDE-1e-9).astype(int)
            n=t-start
            extra=np.maximum(abs(r-home)-n*STRIDE,0)
            check.append(dict(lead_to_touch_tick=k,tick=t,required_controls=need.tolist(),available_controls=n,
                              latest_start_tick=int(t-need.max()),shortfall_rad=extra.tolist()))
        modes[name]=dict(tick=start, rows=check)
    g,n=cues[EARLY],cues[LATE]
    assert n["tick"] == 72
    a0,a1=np.asarray(g["q"][:5]),np.asarray(n["q"][:5])
    b0,b1=(np.asarray(control[r["tick"]-2]["q"][:5]) for r in (g,n))
    point=dict(goal=np.asarray(n["ref"][:5]),q=a0,qe=a1,v=(a0-b0)/(2*DT),ve=(a1-b1)/(2*DT),
               ticks=n["tick"]-g["tick"],lane=1)
    return point, dict(release=12968,radius_m=a["first_touch"]["radius_m"],first_touch_tick=end,
                       early=g["tick"],late=n["tick"],handoff_ref=g["ref"][:5],
                       handoff_q=g["q"][:5],late_ref=n["ref"][:5],late_q=n["q"][:5],
                       cue_modes=modes)


def pareto(donors, held, teacher, forward_ref, home, lower, upper, norm):
    # Diagnostic only. Traverse the shortest straight reference change that
    # clears the reverse branch's box, and count real archived branches this
    # would make unavailable. Also count unavoidable *individual* conflicts
    # with the teacher box, a lower bound independent of candidate choice.
    b = {"train": actor_refs(donors, lower, upper), "held": actor_refs(held, lower, upper)}
    lo, hi = (z[0] for z in actor_refs([teacher], lower, upper))
    nearest = np.clip(home, lo, hi)
    path = []
    for f in (0., .25, .50, .75, 1.):
        q = home+f*(nearest-home)
        path.append(dict(fraction=f,q=q.tolist(),
                         remaining_teacher_gap_rad=float(np.max(np.maximum(lo-q,q-hi))),
                         prep_reference_ticks=int(np.ceil(np.max(abs(q-home))/STRIDE-1e-9)),
                         train=coverage(b["train"],q,donors),held=coverage(b["held"],q,held)))
    contradictions = {}
    for name, data in (("train",donors),("held",held)):
        c = b[name]
        impossible = np.any(np.maximum(c[0],lo)>np.minimum(c[1],hi)+1e-9,axis=1)
        contradictions[name] = [dict(id=a["id"],leg=a["leg"],lane=a["lane"],ticks=a["ticks"],
                                public_lead_ms=a["lead"], late_ref=a["goal"].tolist(),
                                later_pan_range=[float(c[0][j,0]),float(c[1][j,0])],
                                observed_time_to_late_gate_ms=a["ticks"]*1000*DT)
                                for j,a in enumerate(data) if impossible[j]]
    t=DT*np.asarray([r["ticks"] for r in held])[:,None]
    target,ve=(np.asarray([a[k] for a in held]) for k in ("qe","ve"))
    v0=np.zeros(5)
    body = {}
    for k,q,dq,ref in (("stock_settled",home,v0,home),
                       ("shortest_reverse_ref_settled",nearest,v0,nearest),
                       ("actually_attained_teacher_handoff",teacher["q"],teacher["v"],forward_ref),
                       ("factual_same_route_early",
                        np.asarray([a["q"] for a in held]),np.asarray([a["v"] for a in held]),
                        np.asarray([a["r"] for a in held]))):
        ar=acceleration(q,dq,target,ve,t)/norm
        success=np.max(ar,axis=1)<=1.
        by_lane={}
        for j, name in enumerate(("left","middle","right")):
            mask=np.asarray([a["lane"]==j for a in held])
            by_lane[name]=[int(np.sum(success & mask)),int(mask.sum())]
        body[k]=dict(acceleration_heuristic_pass=by_lane, median_peak_scale=float(np.median(ar.max(1))))
        if np.asarray(ref).ndim==1:
            body[k]["reference_reachable"]=coverage(b["held"],ref,held)
            body[k]["teacher_acceleration_scale"]=float(np.max(
                acceleration(q,dq,teacher["qe"],teacher["ve"],teacher["ticks"]*DT)/norm))
    clocks={}
    for extra in (0,1,2,3,4):
        tplus=dict(teacher,ticks=teacher["ticks"]+extra)
        clocks[extra]={k:intersect(actor_refs(g+[tplus],lower,upper),home,24)
                       for k,g in (("train",donors),("held",held))}
    return dict(straight_extension=path, real_early_state_crosscheck=body,
                irreconcilable_one_by_one=contradictions, extra_teacher_post_cue_controls=clocks)


def geometry(training, exam, norm, home):
    lb, ub = map(lambda a: np.asarray(a[:5]), _read(LESSON)["ledger"]["ready"][1:])
    d  = _read(HUB)
    if not np.array_equal(np.asarray(d["home"][:5]),home):
        raise ValueError("Same physical centered stock ready required")
    tt,teacher=teacher_trace(home)
    donors=[a for a in training if a["paid"]]
    held=[a for a in exam if a["paid"]]
    p={"stock":home, **{f"tt56_{j}":np.asarray(a["q"]) for j,a in enumerate(d["portfolio"])}}
    boxes=actor_refs(donors+[tt],lb,ub)
    out={k:intersect(boxes,home,k) for k in PREP}
    for n in (12,24):
        r=out[n]
        if r["intersects"]:
            p[f"reference_common_{n}"]=np.asarray(r["center"])
    ref,acc=actor_refs(held+[tt],lb,ub),acceleration_boxes(held+[tt],lb,ub,norm)
    track={}
    for k,q in p.items():
        a,b=(coverage((c[0][:-1],c[1][:-1]),q,held) for c in (ref,acc))
        pass_tt=lambda c: bool(np.all((q>=c[0][-1]-1e-9)&(q<=c[1][-1]+1e-9)))
        track[k]=dict(q=q.tolist(),held_reference=a,teacher_reference=pass_tt(ref),
                      held_rest_acceleration=b,teacher_rest_acceleration=pass_tt(acc),
                      from_home_controls=int(np.ceil(np.max(abs(q-home))/STRIDE-1e-9)))
    empirical=acceleration_boxes(donors+[tt],lb,ub,norm)
    return dict(teacher=teacher, train_reference_plus_teacher=out,
                train_reference_routine_only={n:intersect(actor_refs(donors,lb,ub),home,n) for n in PREP},
                train_empirical_rest_joint_plus_teacher={n:intersect(empirical,home,n) for n in PREP},
                tested_hubs=track, held_paid=len(held), diagnostic_tradeoff=pareto(
                    donors,held,tt,np.asarray(teacher["handoff_ref"]),home,lb,ub,norm),
                external_teacher_role="TT228 was not used to fit the held signed-pay model. This separate "
                   "intersection only diagnoses whether retaining the one measured reverse-face path could "
                   "coexist with the routine reference targets. The compromise is not a claimed learner.")


def run():
    plan=seal()
    tr,train_ids,train=rows("train")
    te,exam_ids,exam=rows("exam")
    if train_ids & exam_ids or 12968 in train_ids | exam_ids:
        raise ValueError("Separate full release histories are required")
    norm=np.quantile([acceleration(r["q"],r["v"],r["qe"],r["ve"],r["ticks"]*DT)
                      for r in tr if r["paid"]],.95,axis=0)
    home=np.asarray(_read(HUB)["home"][:5])
    stats,h=fit_held(tr,te,home,norm)
    base,new=(stats[k] for k in ("public_body","signed_attained_margin"))
    pca=geometry(tr,te,norm,home)
    result=dict(schema=1,protocol=_hash(PLAN),train=train,exam=exam,score=stats,
                distribution=pca,empirical_axis_accel_95_rad_s2=norm.tolist(),
                held_gate_pass=bool(new["brier"]<base["brier"] and new["avg_precision"]>base["avg_precision"]),
                forecasts=h)
    _write(OUTPUT,result)
    print(train,exam)
    print(stats)
    print("held metric gate",result["held_gate_pass"])
    for k,v in pca["tested_hubs"].items():
        print(k,v)
    print("reference union",pca["train_reference_plus_teacher"])
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("seal","run"))
    a=p.parse_args()
    seal() if a.stage=="seal" else run()
