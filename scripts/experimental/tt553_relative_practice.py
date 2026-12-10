"""Price teacher help on the pupil's own physical receipt before distilling a correction."""
from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch
import numpy as np

from . import tt476_teacher_capacity as mentor, tt537_dense_streaks as S
from . import tt547_signed_innovation as rails
from .tt258_matched_receives import arrival
from .tt_rally_credit import rally_outcomes
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT=Path("artifacts/tt553_relative_practice")
PLAN=ROOT/"protocol.json";RESULT=ROOT/"practiced-preference.json"
SEED=5530604;HALF=.5
DOSES=("mentor","half")
CAP=340


def archive_rows():
    root=Path("artifacts")
    files=[*S.ROOT.glob("streak-*-stock.json.gz"),
           *root.glob("tt549_signed_onset/fresh-*-stock.json.gz"),
           *root.glob("tt503_factored_servo/retention/streak-*-phased.json.gz")]
    Rs=[]
    for f in sorted(files):
        tape=_read(f)
        if not tape["complete"]:continue
        p=tape["points"][0];id_=p["card"]["id"]
        for j,(x,y) in enumerate(zip(p['placements']['delivered'],rally_outcomes(p["events"]),strict=True)):
            if j>6 or not x['near_bounce'] or y["reward"] is None:continue
            if y['legal'] and (j==0 or not y["powered"]):continue
            if not y['legal'] and x['near_contact'] is None:continue
            if j and not p['placements']['delivered'][j-1]["near_landed"]:continue
            Rs.append(dict(id=id_,source=str(f),leg=j,width=p["card"]["exposure"],
                paid=y["legal"],arrived=arrival(p["events"],x),far_tick=int(x["far_contact"]["step"]),
                no_contact_until=int((x["near_contact"] or p['terminal'])["step"])))
    return Rs


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p["pins"].items()):
            raise ValueError("Changed physical sources or comparison policy")
        return p
    q=archive_rows()
    chosen=[];groups=[];seen=set()
    for width in ("compact","lateral"):
        for paid in (False,True):
            R=sorted((r for r in q if r["width"]==width and r["paid"]==paid),
                     key=lambda r:digest_json([SEED,r["id"],r["leg"]]))
            group=[]
            for r in R:
                if r["id"] in seen:continue
                group.append(r);seen.add(r["id"])
                if len(group)==4:break
            if len(group)!=4:raise ValueError("Insufficient disjoint hard and paid receipts on both widths")
            groups.append(group)
    for a in zip(*groups):
        chosen.extend(a)
    for i,c in enumerate(chosen):c["index"]=i
    files=[Path(__file__),Path(S.__file__),Path(mentor.__file__),mentor.PLAN,mentor.BANK,
           rails.stock.PLAN,rails.stock.WEIGHTS,S.V.CAM_CHECKPOINT,Path(S.C.NEAR.local.partner.__file__),
           *[Path(q["source"]) for q in chosen]]
    p=dict(schema="tt553-physical-relative-cost-on-student-receipts",assignments=chosen,pins={str(f):_hash(f)for f in files},
        practice="Purposefully enriched reached TT503 compact/lateral paid and touched-fault receipts, one per source release, at most sixth later ball. Replay stock camera/body and all signed actions exactly until first ordinary public phase-0 decision on target receipt. Compare factual actual complete TT503 receive, equal real pupil/mentor rate mixture, and actual full teacher until that receipt clears. Keep the live far side, then fully restore original pupil for next own receipt. Teacher is acquisition only, no score/margin from nominal future rewards is fitted. Continue until next own official return and its outcome or the native endpoint. Record no-feed, missing support and preference ties.",
        price="Immediate official return earns one regardless of a far miss. Only when both arms legally return and both are physically answered, compare whether the following actual own received ball is also legal. Do not infer an effect on an unreceived ball. Equal or worse coaching favors the exact zero-change action. Prefer minimum actual issued perturbation among helped choices attaining equally strong known outcomes.",
        advance="First eight must give two genuine better actual mentor/half receipts on distinct releases with at least one help at half dose. Otherwise stop. If cleared, all 16 run, then a supervised candidate must activate with positive benefit on >=2 whole-release-excluded states but spoil <=1 profiled paid control to open independent teacher-free whole-point games. No hyperparameter sweep. Do not use the whole forecast cost as if it were physical credit.",
        policy_scope="The mentor owns the selected actual return with full physically issued choices before the paid outcome, or mixed current feedback at half amplitude. Both keep stock camera geometry, body/ref, first physical far delivery and opponent law. Native reward is used only to close practice interventions and assign achieved labels. An eventual direct actor may see only optical/body/ref and its own motor history.")
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p


def role_path(entry,role):
    return ROOT/f"{entry['index']:02}-{entry['id']}-{role}.json.gz"


def features(x,q,ref,raw,prev):
    x=np.asarray(x)
    return np.clip(np.r_[(x-np.array([0.,-1.,.96,0.,-3.5,0.]))/[.24,.55,.20,1.45,1.5,2.3],
        q[:5]/.9,(ref[:5]-q[:5])/.16,(q[:5]-prev[:5])/.05,raw[:5]/.65],-4.,4.)


def prefix_digest(events,t):
    return digest_json([v for v in events if v["time"]<=t/60.+1.e-9])


def pair_result(record,j):
    R=rally_outcomes(record["events"])
    if len(R)<=j or R[j]["reward"] is None:return None
    D=record["placements"]["delivered"]
    return dict(legal=bool(R[j]["legal"]),powered=bool(R[j]["powered"]),won=bool(R[j]["won_on_return"]),
                next_legal=(bool(R[j+1]["legal"]) if j+1<len(R) and R[j+1]["reward"] is not None else None),
                incoming=arrival(record["events"],D[j]),touch=bool(D[j]["near_contact"]))


def acquire_one(entry,mode):
    source=_read(Path(entry["source"]))["points"][0]
    C=S.C;a,resources=S.M.WORLD[0];cam,rig,stride,lo,hi=resources
    card,shot=source["card"],source["shot"]
    coach=mentor.TEACHER
    if coach is None:raise ValueError("Worker lacks authorized instructional motor")
    before=coach.priors.digest();coach.begin();coach.serial=mentor.SERIAL+card["index"]
    pupil=C.servo.Expanded("phased")
    ref=np.asarray(_read(C.NEAR.source.PLAN)["ready"]).copy()
    a.launch(shot,card=card);a.partner.reset(seed=card["seed"])
    eye=S.MP.Vision(rig,a.control_dt,raw=True);eye.eye=S.MP.LearnedOptics(eye.eye,S.V.CAM_CHECKPOINT)
    cut=None;A=[];moves=[];current_earned=False;terminal=False;bounded=False;leg=entry['leg']
    own=sum(0 for _ in []);far=0
    prev=a.joints.copy();t0=process_time();wall=perf_counter()
    with patch.object(S.M.C.core,"draw",C.plan.DRAW),C.NEAR.local.partner.enabled([]):
        for t in range(a.max_steps):
            if cut is not None and t>=cut["t"]+CAP:
                bounded=True;break
            q=a.joints.copy();x=S.MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
            prior=tuple(pupil.prior.samples)
            raw,key,cheap,age,desired=pupil.inputs(x,q,ref)
            u0=rails.limit_target(desired,ref,stride,lo,hi);u=u0
            if cut is None and entry["far_tick"]<=t<entry["no_contact_until"] and age==0:
                if prefix_digest(source["events"],t)!=prefix_digest(a.events,t):
                    raise ValueError("Reached stock prefix has different native events")
                cut=dict(t=t,q=q.tolist(),ref=ref.tolist(),x=x.tolist(),u=u0.tolist(),
                         key=features(x,q,ref,u0,prev).tolist(),
                         stock_exact_prefix=True,actual_signed_prefix_sha256=digest_json(A))
                coach.samples=deque(prior,maxlen=7)
            if cut is None:
                if t>=len(source["actions"]) or not np.array_equal(u0,source["actions"][t]):
                    raise ValueError(f"Original pupil signed prefix changes at {card['id']}/{t}")
                coach.engine.observe(t,eye.eye,q,ref.copy())
            elif not current_earned:
                n=len(coach.notes)
                desired_coach=coach.step(t,eye.eye,x,q,ref,raw)
                u1=rails.limit_target(desired_coach,ref,stride,lo,hi)
                u=(u1 if mode=="mentor" else (1.-HALF)*u0+HALF*u1)
                if np.any(abs(u)>.8000001):raise ValueError("Issued beyond original rated actuator envelope")
                if x is not None:
                    moves.append(dict(t=t,x=x.tolist(),q=q.tolist(),ref=ref.tolist(),
                        feature=features(x,q,ref,u0,prev).tolist(),base=u0.tolist(),mentor=u1.tolist(),issued=u.tolist(),
                        inward=x[4]<-.7,decided=len(coach.notes)>n,lease=coach.best is not None and 0<=t-coach.tick<coach.lease))
            else:
                coach.engine.observe(t,eye.eye,q,ref.copy())
            A.append(u.tolist())
            _,_,done,capped,info=a.exchange(u,S.MP.FAR_COMMAND)
            ref=np.clip(ref+stride*u,lo,hi);prev=q
            for e in info["events"]:
                if e["kind"]!="legal_return":continue
                if e["side"]==-1:far+=1
                elif far:own+=1
                if own>=leg+1:current_earned=True
            if capped or done:
                bounded=bool(capped);terminal=bool(done);break
            if own>=leg+2:break
    if coach.priors.digest()!=before:raise ValueError("Mentor weights changed")
    q=dict(actions=A,events=a.events,placements=a.point_placements(),point_terminal=terminal,
        cutoff=bounded,role=mode,cut=cut,public_issued=moves,card=card,shot=shot,
        cpu=process_time()-t0,wall=perf_counter()-wall,mentor_queries=len(coach.notes),
        changed_clocks=sum(np.max(abs(np.asarray(z["issued"])-z["base"]))>.025 for z in moves))
    q["graded"]=pair_result(q,leg)
    q["original"]=pair_result(source,leg)
    q["same_original_incoming"]=bool(q["graded"] is not None and cut and
                                    q["graded"]["incoming"]==q["original"]["incoming"]==entry["arrived"])
    q["usable"]=bool(q["same_original_incoming"] and not bounded)
    if q["usable"] and q["graded"]["legal"] and not (q["graded"]["powered"] or q["graded"]["won"]):
        q["usable"]=False
    if q["usable"] and q["graded"]["powered"] and q["graded"]["next_legal"] is None:q["usable"]=False
    return C.servo.util.normalize(q)


def compare(a,b):
    if a is None or b is None:return None
    if a["legal"]!=b["legal"]:return int(b["legal"])-int(a["legal"])
    if a["legal"] and a["powered"] and b["powered"] and a["next_legal"] is not None and b["next_legal"] is not None:
        return .35*(int(b["next_legal"])-int(a["next_legal"]))
    return 0.


def summary(p,n):
    rows=[]
    for c in p["assignments"][:n]:
        m={role:_read(role_path(c,role)) for role in DOSES}
        base=m["half"]["original"]
        v={k:compare(base,q["graded"]) if q["usable"] and q["changed_clocks"] else None for k,q in m.items()}
        winner=None
        good=[k for k,d in v.items() if d is not None and d>0.]
        if good:
            best=max(v[k] for k in good);winner="half" if v["half"]==best else "mentor"
        row=dict(id=c["id"],leg=c["leg"],width=c["width"],enrolled_paid=c["paid"],stock=base,
            value=v,winner=winner,pairs={k:r["graded"] for k,r in m.items()},
            eligible={k:r["usable"] for k,r in m.items()},changed={k:r["changed_clocks"] for k,r in m.items()},
            cpu={k:r["cpu"] for k,r in m.items()})
        rows.append(row)
    gate=dict(useful_two_releases=sum(r["winner"] is not None for r in rows)>=2,
              useful_half=any(r["winner"]=="half" for r in rows))
    return dict(protocol_sha256=_hash(PLAN),n=n,rows=rows,advance=all(gate.values()),gate=gate)


def practice(core):
    p=seal()
    with S.C.speed.fast_court():
        mentor.worker([core],"teacher")
        advance=True
        for c in p["assignments"]:
            for role in (DOSES if c["index"]%2 else DOSES[::-1]):
                f=role_path(c,role)
                if not f.exists():
                    r=acquire_one(c,role)
                    _write(f,dict(r,protocol_sha256=_hash(PLAN),source_sha256=_hash(Path(c["source"]))))
                else:
                    r=_read(f)
                    if r["protocol_sha256"]!=_hash(PLAN):raise ValueError("Resume from different study")
                print("TT553",c["index"],c["id"],c["leg"],role,r["usable"],
                      compare(r["original"],r["graded"]) if r["usable"] else None,r["mentor_queries"],round(r["cpu"],2),flush=True)
            # Both alternatives must reach the same actual observation before actuation.
            a,b=[_read(role_path(c,r)) for r in DOSES]
            if a["cut"]!=b["cut"]:raise ValueError("Roles did not share first reached public camera/body/input")
            if c["index"]==7:
                test=summary(p,8);_write(RESULT,test);advance=test["advance"]
                print("TT553 initial course",test["gate"],flush=True)
                if not advance:break
        if advance:_write(RESULT,summary(p,len(p["assignments"])))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("stage",choices=("seal","practice"))
    p.add_argument("--core",type=int,default=0)
    a=p.parse_args();practice(a.core) if a.stage=="practice" else seal()
