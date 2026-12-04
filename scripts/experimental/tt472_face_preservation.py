"""Audit TT468's collateral blade effects before trying a face-preserving inverse."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
from multiprocessing import get_context
from unittest.mock import patch

import numpy as np

from . import tt468_observed_error_servo as servo
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

old=servo.old
course=servo.course
ROOT=Path("artifacts/tt472_face_preservation")
PLAN=ROOT/"protocol.json"
AUDIT=ROOT/"paired-public.json.gz"
GAP_TOL=.017
NEAR_BAND=(-1.54,-1.17)
DT=1./60.


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(x))!=h for x,h in p["pinned"].items()):raise ValueError("Paired optical source changed")
        return p
    ROOT.mkdir(exist_ok=True,parents=True)
    s=servo.seal();r=_read(servo.ROOT/"full-results.json");deck=servo.enroll()
    all_cases=deck["cases"]+deck["retention_controls"]
    cases={z["id"]:z for z in all_cases}
    # Counterexamples are chosen from frozen evaluation results only for mechanism diagnosis.
    # This is never counted as fresh transfer.
    changed=[z for z in r["pairing"] if abs(z["base"]["own"]-z["changed"]["own"])>=2]
    same=[z for z in r["pairing"] if z["base"]["own"]>=1 and z["base"]["own"]==z["changed"]["own"]]
    planned=changed+same[:2]+r["old_complete_controls"]
    p=dict(schema="TT472-observed-collateral-effects",pilot=s["cases"],whole=[cases[z["id"]] for z in planned],
           pinned={str(x):_hash(x) for x in (servo.PLAN,servo.MODEL,servo.PILOT,servo.ROOT/"fresh-plan.json",
                  servo.ROOT/"held-zero.json.gz",servo.ROOT/"held-correct.json.gz",course.DATA)},
           audit="Replay exact signed controls and public sensor frames from 12 signed pilot case triplets and a frozen "
                 "subset of changed complete points. Compare face normal and lateral blade rate in same-camera-frame "
                 "inbound comparisons within 17 mm transverse gap. Only visible inward frames and observed departure; "
                 "no native contact times used for this or subsequent fit.")
    _write(PLAN,p);return p


def sensor(t,obs):
    x,q,_=obs
    return [t,None if x is None else x.tolist(),q[:5].tolist()]


def signed(e):
    traces=[]
    class Watch(servo.Player):
        def __init__(self,*a):
            super().__init__(*a);self.track=None
        def restore(self,s):
            p=super().restore(s)
            self.track=[sensor(self.t,p)];traces.append(self.track)
            return p
        def sense(self):
            p=super().sense()
            if self.track is not None:self.track.append(sensor(self.t,p))
            return p

    with patch.object(servo,"Player",Watch):
        live=servo.pilot_one(e)
    reference={r["id"]:r for r in _read(servo.PILOT)["rows"]}[e["id"]]
    result={}
    for mode,track in zip(servo.ROLES,traces,strict=True):
        exp=reference["arms"][mode];z=live["arms"][mode]
        if z["actions_sha"]!=exp["actions_sha"] or z["events_sha"]!=exp["events_sha"]:
            raise ValueError(f"Signed optical reobservation changed original physical proof {e['id']}:{mode}")
        result[mode]=dict(track=track,first=z["first"],plane=z["outgoing_plane"])
    return result


def whole_pair(e):
    originals={a:{r["id"]:r for r in _read(servo.ROOT/f"held-{a}.json.gz")["rows"]}[e["id"]]
               for a in ("zero","correct")}
    result={}
    for role,z in originals.items():
        with servo.arena(e) as view:
            eye=view.eye;a=view.a;cam=view.res[0];tape=[];far=0
            for t,u in enumerate(z["actions"]):
                q=a.joints.copy()
                x=old.MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
                tape.append(sensor(t,(x,q,None)))
                end=a.exchange(np.asarray(u),old.MP.FAR_COMMAND)
                far+=sum(v["kind"]=="legal_return" and v["side"]==-1 for v in end[-1]["events"])
                if end[2] or end[3] or far>=2:break
            if digest_json(a.events)!=digest_json(z["events"][:len(a.events)]):
                raise ValueError(f"Original action sequence changed its physical prefix {e['id']}:{role}")
            result[role]=dict(track=tape,first=z["first"],length=z["grade"]["own"])
    return result


def work(item):
    group,e=item
    return dict(group=group,id=e["id"],arms=signed(e) if group=="pilot" else whole_pair(e))


def watch(cores):
    p=seal();z=_read(AUDIT) if AUDIT.exists() else dict(protocol=_hash(PLAN),rows=[])
    if z["protocol"]!=_hash(PLAN):raise ValueError("Changed observer assignment")
    todo=[(k,e) for k in ("pilot","whole") for e in p[k]]
    by={(r["group"],r["id"]):r for r in z["rows"]}; jobs=[(k,e) for k,e in todo if (k,e["id"]) not in by]
    if not jobs:return
    with get_context("spawn").Pool(len(cores),initializer=old.worker,initargs=(cores,)) as workers:
        for r in workers.imap_unordered(work,jobs,chunksize=1):
            by[r["group"],r["id"]]=r;z["rows"]=[by[k,e["id"]] for k,e in todo if (k,e["id"]) in by]
            _write(AUDIT,z);print(r["group"],r["id"],len(by),flush=True)


def observations(track):
    pose=servo.map_board().predict([r[2] for r in track])
    frames={}
    for i,(t,x,q) in enumerate(track):
        if i<2 or x is None or x[4]>-.9 or not NEAR_BAND[0]<x[1]<NEAR_BAND[1]:continue
        if track[i-1][1] is None or track[i-1][1][4]>-.8:continue
        anchor=pose[i]; speed=(anchor[:3]-pose[i-2,:3])/(DT*(t-track[i-2][0]))
        n=anchor[3:]*np.sign(anchor[4])
        gap=np.asarray(x)[[0,2]]-anchor[[0,2]]
        # A current optical/encoder measurement, not the future contact timestamp.
        normal=np.rad2deg(np.arctan2(n[[0,2]],n[1]))
        frames[t]=dict(camera=x,gap=gap.tolist(),normal_deg=normal.tolist(),velocity=speed.tolist())
    return frames


def joint_latest(a,b):
    x,y=observations(a["track"]),observations(b["track"])
    seen=[]
    for t in sorted(set(x)&set(y)):
        p,q=x[t],y[t]
        if not np.allclose(p["camera"],q["camera"],rtol=0.,atol=.01):continue
        d=np.linalg.norm(np.array(p["gap"])-q["gap"])
        if d<=GAP_TOL:seen.append((t,p,q,d))
    return seen[-1] if seen else None


def outgoing_vector(tape):
    track=tape["track"]
    inward=next((t for t,x,q in track if x is not None and x[4]<-1.0 and NEAR_BAND[0]<x[1]<NEAR_BAND[1]),None)
    if inward is None:return None
    for (ta,a,_),(tb,b,_) in zip(track,track[1:]):
        if ta<=inward or a is None or b is None or a[4]<.6 or b[4]<.6 or a[1]>-.65 or b[1]<=-.65 or tb-ta>3:
            continue
        f=(-.65-a[1])/(b[1]-a[1])
        x=np.asarray(a)+f*(np.asarray(b)-a)
        return np.r_[ta+f*(tb-ta),x[[0,2]],x[3:6]]
    return None


def diagnostic():
    w=_read(AUDIT);p=seal()
    assert len(w["rows"])==len(p["whole"])+len(p["pilot"])
    for row in w["rows"]:
        if row["group"]=="whole":
            for arm in row["arms"].values():arm.pop("plane",None)
    _write(AUDIT,w)
    findings=[]
    for v in w["rows"]:
        for (a,x),(b,y) in combinations(v["arms"].items(),2):
            if x["first"] is None or y["first"] is None:continue
            diff=x["first"]["reward"]-y["first"]["reward"]
            if v["group"]=="pilot" and diff==0 and x["first"]["powered"]==y["first"]["powered"]:continue
            match=joint_latest(x,y); px,py=outgoing_vector(x),outgoing_vector(y)
            item=dict(id=v["id"],group=v["group"],contrast=[a,b],legal=[x["first"]["reward"],y["first"]["reward"]],
                      powered=[x["first"]["powered"],y["first"]["powered"]],
                      length=[x.get("length"),y.get("length")],same_gap=match is not None,
                      outgoing=[None if z is None else z.tolist() for z in (px,py)])
            if match:
                t,g,h,error=match
                item.update(match_clock=t,matched_gap_m=float(error),first_pose=g,second_pose=h,
                            normal_delta_deg=(np.asarray(g["normal_deg"])-h["normal_deg"]).tolist(),
                            surface_center_velocity_delta=(np.asarray(g["velocity"])-h["velocity"]).tolist())
                if px is not None and py is not None:item["outgoing_delta"]=(px-py).tolist()
            findings.append(item)
    out=dict(protocol=_hash(PLAN),physical=_hash(AUDIT),paired=len(findings),same_gap=sum(z["same_gap"] for z in findings),
             rows=findings)
    _write(ROOT/"diagnostic.json",out)
    print("Comparisons, comparable gap",out["paired"],out["same_gap"],flush=True)


PROTECT_SCALE=np.array([3.5,3.5,.28,.28])
PENALTY=.65
PRESERVED=ROOT/"face-servo.json"


def angles(pose):
    normal=pose[3:]*np.sign(pose[4])
    return np.rad2deg(np.arctan2(normal[[0,2]],normal[1]))


def motor_effects(exclude):
    out=[]
    for e in _read(course.DATA)["rows"]:
        if e["id"] in exclude:continue
        for s in e["slots"]:
            if s["slot"]!=1:continue
            for a,b in combinations(s["probes"],2):
                x,y=[{z["changed_clock"]:z for z in p["achieved_encoder_response"]} for p in (a,b)]
                if not all(k in x and k in y and x[k]["tick"]==y[k]["tick"] for k in (3,6)):continue
                q=[x[3]["encoder"],x[6]["encoder"],y[3]["encoder"],y[6]["encoder"]]
                a3,a6,b3,b6=servo.map_board().predict(q)
                u=(np.mean([z["issued"] for z in a["issued"][:6]],axis=0)-
                   np.mean([z["issued"] for z in b["issued"][:6]],axis=0))
                if np.linalg.norm(u)<=.05:continue
                v=(a6[:3]-a3[:3]-b6[:3]+b3[:3])/(3*DT)
                goal=np.r_[a6[0]-b6[0],a6[2]-b6[2],v[1]]/servo.SCALE
                nuisance=np.r_[angles(a6)-angles(b6),v[[0,2]]]/PROTECT_SCALE
                out.append((u,np.r_[goal,nuisance],e["id"]))
    return out


def inverse(goal,nuisance,weight):
    return np.linalg.solve(goal.T@goal+weight*(nuisance.T@nuisance)+.20*np.eye(5),goal.T)



def direction_data():
    d=_read(ROOT/"diagnostic.json");f=[]
    for r in d["rows"]:
        if "outgoing_delta" not in r:continue
        a,b=r["first_pose"],r["second_pose"]
        v=np.asarray(r["surface_center_velocity_delta"])
        gap=(np.asarray(a["gap"])-b["gap"])/GAP_TOL
        nuisance=np.r_[np.asarray(r["normal_delta_deg"])/PROTECT_SCALE[:2],v[[0,2]]/PROTECT_SCALE[2:]]
        z,y=map(np.asarray,r["outgoing"])
        Y=z[[3,5]]/z[4]-y[[3,5]]/y[4]
        f.append((np.r_[gap,v[1]/.44],nuisance,Y,r["id"]))
    return tuple(np.asarray(q) for q in zip(*f,strict=True))


def learn_direction():
    G,N,Y,h=direction_data()
    history={}
    for name,X in (("gap",G),("pose_velocity",N),("combined",np.c_[G,N])):
        e=[];z=[]
        for k in np.unique(h):
            keep=h!=k
            a=X[keep];b=Y[keep];W=np.linalg.solve(a.T@a+3.*np.eye(a.shape[1]),a.T@b)
            e.append(np.mean((Y[~keep]-X[~keep]@W)**2,axis=0));z.append(np.mean(Y[~keep]**2,axis=0))
        history[name]=(np.mean(e,axis=0)/np.mean(z,axis=0)).tolist()
    beta=np.linalg.solve(N.T@N+3.*np.eye(N.shape[1]),N.T@Y[:,0])
    return beta,dict(contrasts=len(h),releases=len(set(h)),direction_mse_relative_to_zero=history)


def fit():
    plan=seal();excluded={r["id"] for r in plan["pilot"]+plan["whole"]}
    U,W,h=(np.asarray(v) for v in zip(*motor_effects(excluded),strict=True))
    learn=lambda x:servo.regression(U[x],W[x],h[x],.19).T
    M=learn(np.ones(len(U),bool));goal,nuisance=M[:3],M[3:]
    orig=_read(servo.ROOT/"servo-public.json")
    if not np.allclose(goal,orig["body"],rtol=0,atol=1.e-12):
        raise ValueError("This intervention must keep the original goal matrix")
    base_inv=np.asarray(orig["inverse"]); full=inverse(goal,nuisance,PENALTY)
    beta,diagnostic=learn_direction()
    # Preserve the observable combination associated with horizontal exit, not all four
    # pose/velocity coordinates separately. Scale 0.10 is an outgoing lateral/forward ratio.
    direction=(beta@nuisance)[None,:]/.10
    keep=inverse(goal,direction,PENALTY)
    native=[];empty=[]
    for q in np.unique(h):
        train=h!=q
        m=learn(train);pred=U[~train]@m.T
        native.append(np.mean((pred-W[~train])**2,axis=0));empty.append(np.mean(W[~train]**2,axis=0))
    vv=dict(train_contrasts=len(U),train_releases=len(set(h)),calibration_relative_to_zero=(np.mean(native,0)/
            np.maximum(1.e-8,np.mean(empty,0))).tolist(),norm_penalty=PENALTY,scaled_collateral_authority=
            [float(np.linalg.norm(nuisance@base_inv)),float(np.linalg.norm(nuisance@keep)),float(np.linalg.norm(nuisance@full))],
            scaled_goal_authority=[float(np.linalg.norm(goal@base_inv)),float(np.linalg.norm(goal@keep)),float(np.linalg.norm(goal@full))],
            scaled_lateral_authority=[float(np.linalg.norm(direction@base_inv)),float(np.linalg.norm(direction@keep))])
    orig.update(inverse=keep.tolist(),base_servo_sha=_hash(servo.ROOT/"servo-public.json"),
                measured_motion_effects=M.tolist(),public_calibration=vv,lateral_axis=direction.tolist(),
                learned_departure_direction=beta.tolist(),departure_diagnostic=diagnostic,
                source_observations=_hash(ROOT/"diagnostic.json"))
    _write(PRESERVED,orig);print(vv,flush=True)


MODES=("zero","original","lateral")
TRIALS=ROOT/"transfer-plan.json"


def enroll():
    if TRIALS.exists():
        p=_read(TRIALS)
        if p["model"]!=_hash(PRESERVED) or p["original"]!=_hash(servo.ROOT/"servo-public.json"):
            raise ValueError("Changed a model after enrollment")
        return p
    if not PRESERVED.exists():raise ValueError("Fit then freeze each learned coefficient")
    s=seal();excluded={z["id"] for z in s["pilot"]+s["whole"]};excluded.update(z[2] for z in motor_effects(excluded))
    o=old.seal()
    # None of these physically played states trained the gap servo, joint inverse or lateral head.
    none=lambda g:[r for r in g if r["id"] not in excluded]
    orig_fit={r["id"] for f in servo.seal()["geometry"] for r in _read(Path(f))["rows"]
              if any(z["near_landed"] for z in r["placements"]["delivered"])}
    excluded.update(orig_fit)
    failures=none(o["chronological"]); paid=none(o["known_paid"])
    if len(failures)<6 or len(paid)<4:raise ValueError("Too few actually reached disjoint receipts")
    miss=servo.take(failures,6);paid=servo.take(paid,4)
    pool=old.M.C.mixed.h.old.base.low.pool;raw=pool.measured_launches(old.M.G.FEEDS)
    _,_,seeds,deny,limits,_=pool.reference.candidate_pool()
    manifests=set(old.M.G.manifests(before=472))
    for d in ROOT.parent.glob("tt4[34567][0-9]_*"):
        for token in ("*plan.json","**/protocol.json","*starts.json"):
            manifests.update(d.glob(token))
    for p in manifests:
        for z in old.M.G.fresh.records(_read(p)):
            i=z.get("id",z.get("release"))
            if isinstance(i,int):deny.add(i)
            seeds.update(z[k] for k in ("seed","reply_seed") if isinstance(z.get(k),int))
    def fp(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    used={fp(i) for i in deny if i in raw};available=[]
    for i in sorted(pool.eligible(raw,deny,limits)):
        if i%16==3 and fp(i) not in used:available.append(i);used.add(fp(i))
    rng=np.random.default_rng(4721204);rng.shuffle(available)
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(s);return s
    deck=[]
    for band in old.BANDS:
        r=[dict(pool.card(i,"full",j,seed()),opening="random",profile="reach",width_band=band,reply_seed=seed())
           for j,i in enumerate(available[:64])]
        del available[:64];r.sort(key=lambda c:old.graded.draw(c,0)[0])
        deck.extend(r[int(rng.choice(block))] for block in np.array_split(np.arange(len(r)),4))
    rng.shuffle(deck)
    held=[dict(id=r["id"],card=dict(r,index=j),shot=pool.rotate(raw[r["id"]]),law="graded") for j,r in enumerate(deck)]
    p=dict(model=_hash(PRESERVED),original=_hash(servo.ROOT/"servo-public.json"),cut=paid+miss,held=held,
           scope="First-approach-only TT468 correction unchanged except neutralizing learned lateral departure in its "
                 "inverse. No sign threshold, phase, rail, gain or observation timing changes. Compare unchanged, "
                 "unrestrained original, and lateral-preserving across ten truly reached disjoint practice cuts and "
                 "12 newly measured complete points.")
    _write(TRIALS,p);return p


def paired_one(e):
    r=old.archive(e["file"])[e["id"]]
    m={k:_read(PRESERVED if k=="lateral" else servo.ROOT/"servo-public.json") for k in MODES}
    with servo.arena(e) as run:
        while not run.terminal:
            p=run.sense()
            if p[2] is not None and run.cue(p[2]) is not None:
                snap=run.capture(p);break
            run.control(p,m["zero"],0)
        else:raise ValueError("Expected genuinely reached starting state")
        output={}
        for a in MODES:
            p=run.restore(snap);track=[]
            while not run.terminal and run.credit.far<2 and run.t<run.a.max_steps:
                track.append(sensor(run.t,p));run.control(p,m[a],0 if a=="zero" else 1)
                if not run.terminal and run.credit.far<2:p=run.sense()
            place=run.a.point_placements();z=course.target(run.a.events,place,1)
            if z is None or z["reward"] is None or not course.matched(r["placements"],place,1):
                raise ValueError(f"A matched physically playable receipt was required: {e['id']} {a}")
            if a=="zero" and (digest_json(run.actions)!=digest_json(r["actions"][:len(run.actions)])
                               or digest_json(run.a.events)!=digest_json(r["events"][:len(run.a.events)])):
                raise ValueError("Original native point failed parity")
            opt=outgoing_vector(dict(track=track))
            output[a]=dict(first=z,track=track,signed=run.changed,observed=None if opt is None else opt.tolist(),
                           actions=digest_json(run.actions),events=digest_json(run.a.events))
    return dict(id=e["id"],native_x=e["x"],arms=output)


def played_one(job):
    e,role=job
    with patch.object(servo,"MODEL",PRESERVED if role=="lateral" else servo.ROOT/"servo-public.json"):
        return servo.whole((e,"zero" if role=="zero" else "correct"))


def transfer(cores,stage,role):
    p=enroll();cases=p[stage]
    path=ROOT/("matched-physical.json.gz" if stage=="cut" else f"held-{role}.json.gz")
    pin=_hash(TRIALS)
    out=_read(path) if path.exists() else dict(plan=pin,rows=[])
    if out["plan"]!=pin:raise ValueError("Transfer must use the exact enrolled physical cases")
    rows={r["id"]:r for r in out["rows"]};remain=[r for r in cases if r["id"] not in rows]
    if not remain:return
    with get_context("spawn").Pool(len(cores),initializer=old.worker,initargs=(cores,)) as workers:
        f=paired_one if stage=="cut" else played_one
        jobs=remain if stage=="cut" else [(e,role) for e in remain]
        for r in workers.imap_unordered(f,jobs,chunksize=1):
            rows[r["id"]]=r;out["rows"]=[rows[z["id"]] for z in cases if z["id"] in rows];_write(path,out)
            print(stage,role,len(rows),r["id"],[a["first"]["reward"] for a in r["arms"].values()]
                  if stage=="cut" else r["grade"],flush=True)


def report():
    from statistics import median
    p=enroll(); model=_read(PRESERVED)
    pair=_read(ROOT/"matched-physical.json.gz")["rows"]
    assert [r["id"] for r in pair]==[r["id"] for r in p["cut"]]
    hold={k:_read(ROOT/f"held-{k}.json.gz")["rows"] for k in MODES}
    assert all([r["id"] for r in z]==[e["id"] for e in p["held"]] for z in hold.values())
    native=[];read_slope=[]
    for r in pair:
        a=r["arms"]
        slopes={}
        for k,v in a.items():
            x=v["observed"];slopes[k]=None if x is None else x[3]/x[4]
        if all(x is not None for x in slopes.values()):
            read_slope.append({k:abs(v-slopes["zero"]) for k,v in slopes.items() if k!="zero"})
        details=dict(id=r["id"],baseline_touched=a["zero"]["first"]["touch"],
                     legal={k:a[k]["first"]["reward"] for k in MODES},
                     powered={k:a[k]["first"]["powered"] for k in MODES},
                     winner={k:a[k]["first"]["won_on_return"] for k in MODES},actual_outgoing_lateral_ratio=slopes)
        data={}
        for k in ("original","lateral"):
            m=joint_latest(a["zero"],a[k])
            if m is not None:
                t,g,h,v=m
                data[k]=dict(matched_gap_m=v,earlier_clock=t,
                             normal_delta_deg=(np.asarray(h["normal_deg"])-g["normal_deg"]).tolist(),
                             center_velocity_delta=(np.asarray(h["velocity"])-g["velocity"]).tolist())
        native.append(dict(details,matched_observed=data))
    summary={}
    for k,z in hold.items():
        g=[u["grade"] for u in z]
        summary[k]=dict(legal=sum(u["own"] for u in g),median=median(u["own"] for u in g),
                        powered=sum(u["powered"] for u in g),opening_faults=sum(u["opening"]==0 for u in g),
                        missing_feed=sum(u["opening"] is None for u in g),wins=sum(u["won_on_return"] for u in g),
                        zeros=sum(u["own"]==0 for u in g),moved=sum(bool(u["signed"]) for u in z))
    whole=[]
    for baseline,old_field,new_field in zip(hold["zero"],hold["original"],hold["lateral"],strict=True):
        assert baseline["id"]==old_field["id"]==new_field["id"]
        compared={}
        for k,z in (("original",old_field),("lateral",new_field)):
            same=course.matched(baseline["placements"],z["placements"],1)
            t=z["signed"][0]["t"] if z["signed"] else len(baseline["actions"])
            compared[k]=dict(physical_first_match=same,identical_signed_prefix=baseline["actions"][:t]==z["actions"][:t],
                             grade=z["grade"],first=z["first"],actual_motion=len(z["signed"]))
        whole.append(dict(id=baseline["id"],band=baseline["band"],zero=dict(grade=baseline["grade"],first=baseline["first"]),
                          **compared))
    result=dict(calibration=model["public_calibration"],departure_diagnostic=model["departure_diagnostic"],
                matched=dict(legal={k:sum(z["legal"][k] for z in native) for k in MODES},
                             powered={k:sum(z["powered"][k] for z in native) for k in MODES},
                             measured_lateral_slope_change_n=len(read_slope),
                             median_abs_lateral_change_from_zero={k:median([r[k] for r in read_slope]) for k in
                                                              ("original","lateral")} if read_slope else {},cases=native),
                held=summary,whole_cases=whole,
                scope="Fresh independent full points. Not a prospectively continued streak.")
    _write(ROOT/"results.json",result)
    print({k:v for k,v in result["matched"].items() if k!="cases"},summary,flush=True)


if __name__=="__main__":
    cli=ArgumentParser();cli.add_argument("stage",choices=("seal","watch","diagnostic","fit","enroll","cut","held","report"))
    cli.add_argument("--cores",type=int,nargs="+",default=[3]);cli.add_argument("--role",choices=MODES,default="zero")
    a=cli.parse_args()
    if a.stage=="seal":
        p=seal();print("Cases",len(p["pilot"]),len(p["whole"]))
    elif a.stage=="watch":watch(a.cores)
    elif a.stage=="diagnostic":diagnostic()
    elif a.stage=="fit":fit()
    elif a.stage=="enroll":
        p=enroll();print("Transfer",len(p["cut"]),len(p["held"]))
    elif a.stage in ("cut","held"):transfer(a.cores,a.stage,a.role)
    else:report()
