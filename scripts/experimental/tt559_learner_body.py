"""Train only on improved physical alternatives at states TT553 itself reached."""
from argparse import ArgumentParser
from collections import Counter,deque
from pathlib import Path
from time import perf_counter,process_time
from unittest.mock import patch
import numpy as np

from . import tt556_relative_replication as H, tt553_relative_practice as R
from . import tt553_preference_fit as P
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=Path("artifacts/tt559_learner_body")
PLAN=ROOT/"protocol.json";HALF=ROOT/"half-enrollment.json";FULL=ROOT/"full-enrollment.json"
RESULT=ROOT/"actual-relative-outcomes.json"
SEED=5591204;MAX_HALF=16;MAX_FULL=6
S=H.S;teacher=R.mentor


def first_arrival(case):
    return _read(Path(case["source"]))["points"][case["point_index"]]


def candidates(block):
    denied={r["id"] for r in P.R.seal()["assignments"]}
    if block.exists():
        denied.update(r['id']for r in _read(block)["assignments"])
    sources=[]
    for stage in ("fresh","retention"):
        for i in range(24):
            f=H.path(stage,i,"learned");a=_read(f)
            if not a["complete"]:continue
            for j,p in enumerate(a["points"]):
                id_=p["card"]["id"];changed=[v['t']for v in p["onsets"]if v["max_delta"]>.025]
                if id_ in denied or not changed:continue
                for n,(v,r) in enumerate(zip(p["placements"]["delivered"],rally_outcomes(p["events"]),strict=True)):
                    if n==0 or n>7 or not v["near_bounce"] or r["reward"] is None:continue
                    if changed[0]>=v["far_contact"]["step"]:continue
                    if not p["placements"]["delivered"][n-1]["near_landed"]:continue
                    if r["legal"] and not r["powered"]:continue
                    depth=float(v["near_bounce"]["location"][1])
                    sources.append(dict(id=id_,stage=stage,stream=i,point_index=j,source=str(f),leg=n,
                         width=p["card"]["exposure"],paid=r["legal"],actual_landed_depth=depth,
                         actual_contact=v["near_contact"] is not None,deep=depth<=-.55,
                         last_changed_before_far=max(t for t in changed if t<v["far_contact"]["step"]),
                         arrival=R.arrival(p["events"],v),cut_start=int(v["far_contact"]["step"]),
                         cut_end=int((v["near_contact"] or p["terminal"])["step"])))
    return sources


def seal():
    if PLAN.exists():
        q=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in q["pins"].items()):raise ValueError("Changed TT553 reached body, law or teaching baseline")
        return q
    H.seal()
    block=Path("artifacts/tt558_broader_practice/protocol.json")
    seen=set()
    sources=candidates(block)
    base=[]
    for width in ("lateral","compact"):
        for paid in (False,True):
            A=sorted((r for r in sources if (r["width"],r["paid"])==(width,paid)),
                key=lambda v:(not v["deep"],digest_json([SEED,v["id"],v["leg"]])))
            rows=[]
            for r in A:
                if r["id"] in seen:continue
                rows.append(r);seen.add(r["id"])
                if len(rows)==6:break
            if len(rows)!=6:raise ValueError(f"Insufficient reached {width} paid={paid}")
            base.append(rows)
    cases=[x for row in zip(*base)for x in row]
    for id_ in (8368,6992):
        B=next(r for r in _read(H.RESULT)["fresh"]["rows"] if r["id"]==id_)
        replace=next((z for z in B["paired"]["exact_receipts"]if z["legal"]==[True,False]),None)
        if replace is None:raise ValueError("Existing exact formerly paid discordance changed")
        path=H.path("fresh",B["index"],"learned");a=_read(path)["points"][replace["point"]]
        i=replace["receipt"]-1;v=a["placements"]["delivered"][i]
        y=float(v["near_bounce"]["location"][1])
        cases.append(dict(id=id_,stage="fresh",stream=B["index"],point_index=replace["point"],source=str(path),
            leg=i,width=a["card"]["exposure"],paid=False,deep=y<=-.55,actual_landed_depth=y,
            actual_contact=bool(v["near_contact"]),arrival=R.arrival(a["events"],v),
            cut_start=int(v["far_contact"]["step"]),cut_end=int((v["near_contact"] or a["terminal"])["step"]),
            known_exact_regression_diagnostic=True))
    for j,r in enumerate(cases):r["index"]=j
    deps=(Path(__file__),H.PLAN,H.RESULT,P.TRAIN,Path(P.__file__),teacher.PLAN,teacher.BANK,
         S.V.CAM_CHECKPOINT,Path(S.C.NEAR.local.partner.__file__),*([block]if block.exists()else[]),
         *(Path(r["source"])for r in cases))
    p=dict(schema="tt559-learned-body-actual-preference-course",seed=SEED,cases=cases,half_ceiling=MAX_HALF,full_ceiling=MAX_FULL,
       pins={str(f):_hash(f)for f in deps},
       scope="TT556 physical states actually visited by the learned TT553 after its material changed command during an earlier receipt. Six paid and six failed later receipts from each original width, prioritize deeper actual measured bounces, source-disjoint, plus two diagnosed exact restoration checks kept separate from model fit. Existing TT553 lesson and TT558 study sources excluded.",
       intervention="Force the exact empirical TT553 prefix, advance same public motor state, then physically issue the original cheap TT503 causal direct controller for this receive only. Follow with TT553 again. Do not send coaching to any already satisfactory current+following pair by either actor, or a legal winner. Only try actual half/whole mentor for unresolved physically reached contexts, without changing native opposition. With mixed feedback choose one bounded current command each tick, not a future plan as learner. Zero teacher score information.",
       credit="Compare native legal current first, then real paid next if both current returns are powered-answered. Legal winners not penalized for no opponent answer. Among equal measured acceptable options prefer no change or least attained signed intervention. Do not manufacture a fault for unavailable feeds. Acquisition-only referee stops the targeted treatment, no privileged state in deployed learner.",
       deployment="Fixed compact extra direct signed residual from actual relative outcomes only. Evaluate a confidently changed current option on real reached whole-release-excluded cuts before producing any independent ordinary games. Measure paid early and later control retention, learned-origin future receptions, teacher vs TT503-acquired lessons and scope of expensive support.")
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p


def path(c,role):
    return ROOT/f"{c['index']:02}-{c['id']}-{role}.json.gz"


def satisfactory(r):
    return bool(r and r["legal"] and (r["won"] or (r["powered"] and r["next_legal"])))


def cases(which):
    p=seal()
    if which=="fallback":return p["cases"]
    return [p["cases"][i]for i in _read(HALF if which=="half" else FULL)["indexes"]]


def next_plan(which):
    p=seal()
    if which=="half":
        A=[]
        for c in p["cases"]:
            if c.get("known_exact_regression_diagnostic"):continue
            q=_read(path(c,"fallback"))
            if q["matched"] and not any(satisfactory(q[k])for k in ("original","graded")):A.append(c)
        f=HALF;cap=MAX_HALF
    else:
        A=[]
        for c in cases("half"):
            h=_read(path(c,"half"));b=_read(path(c,"fallback"))
            if not (h["matched"] and b["matched"]):continue
            if any(satisfactory(q)for q in (h["original"],h["graded"],b["graded"])):continue
            if R.compare(h["original"],h["graded"])>0 or R.compare(b["original"],b["graded"])>0:continue
            A.append(c)
        f=FULL;cap=MAX_FULL
    g=dict(role=which,protocol_sha256=_hash(PLAN),incomplete_satisfactory=len(A),indexes=[r["index"]for r in A[:cap]],
           actual_eligible_ids=[r["id"]for r in A],untested_after_ceiling=[r["id"]for r in A[cap:]],
           factual_result_hashes={str(path(c,"fallback")):_hash(path(c,"fallback"))for c in p["cases"]})
    if which=="mentor":g["half_protocol_sha256"]=_hash(HALF)
    if f.exists() and _read(f)!=g:raise ValueError("Existing coach enrollment changed")
    _write(f,g);print("TT559 bounded coaching deck",which,g["indexes"],flush=True)
    return g


def acquire(c,role,*,model=None,original_cut=None):
    cached=first_arrival(c)
    S=H.S;C=S.C;a,res=S.M.WORLD[0];cam,rig,stride,lo,hi=res
    card,shot=cached["card"],cached["shot"]
    a.launch(shot,card=card);a.partner.reset(seed=card["seed"])
    eye=S.MP.Vision(rig,a.control_dt,raw=True);eye.eye=S.MP.LearnedOptics(eye.eye,S.V.CAM_CHECKPOINT)
    ref=np.asarray(_read(C.NEAR.source.PLAN)["ready"]).copy();prev=a.joints.copy()
    pupil=P.Player("learned");base=R.rails.stock.Player("phased")
    alternative=model() if model else None
    coach=teacher.TEACHER if role in ("half","mentor") else None
    if role in ("half","mentor") and not coach:raise ValueError("Missing acquisition coach")
    memory=None
    if coach:
        memory=coach.priors.digest();coach.begin();coach.serial=teacher.SERIAL+card["index"]
    cut=None;actions=[];rows=[];changed=[];far=own=0;done=cap=bounded=False;leg=c["leg"]
    cpu,wall=process_time(),perf_counter()
    with patch.object(S.M.C.core,"draw",C.plan.DRAW),C.NEAR.local.partner.enabled([]):
        for t in range(a.max_steps):
            if cut is not None and t>=cut["t"]+R.CAP:bounded=True;break
            q=a.joints.copy();x=S.MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
            pre=tuple(base.prior.samples)
            u0=pupil.command(x,q,ref,stride,lo,hi)
            u_stock=base.command(x,q,ref,stride,lo,hi)
            u=u0.copy();u_more=alternative.command(x,q,ref,stride,lo,hi) if alternative is not None else None
            if cut is None and c["cut_start"]<=t<c["cut_end"] and base.prior.age==0:
                if (not np.array_equal(u0,cached["actions"][t]) or
                    R.prefix_digest(a.events,t)!=R.prefix_digest(cached["events"],t)):
                    raise ValueError("Reached learner motor history not exact")
                cut=dict(t=t,x=x.tolist(),q=q.tolist(),ref=ref.tolist(),u=u0.tolist(),u_stock=u_stock.tolist(),
                         key=R.features(x,q,ref,u0,prev).tolist(),prefix_sha256=digest_json(actions))
                if original_cut is not None and original_cut!=cut:raise ValueError("Changed matched teacher-free cut")
                if coach:coach.samples=deque(pre,maxlen=7)
            if cut is None:
                if not np.array_equal(u0,cached["actions"][t]):raise ValueError("Retained learned signed prefix cannot be reproduced")
            owns=cut is not None and own<leg+1
            if coach:
                if owns:
                    raw=base.observed.base(x,q)
                    goal=coach.step(t,eye.eye,x,q,ref,raw)
                    alternative_u=R.rails.limit_target(goal,ref,stride,lo,hi)
                    u=alternative_u if role=="mentor" else .5*(u0+alternative_u)
                else:coach.engine.observe(t,eye.eye,q,ref.copy())
            elif owns:
                u=u_more if alternative is not None else u_stock
            if owns and x is not None and x[4]<-.65:
                rows.append(dict(t=t,x=x.tolist(),q=q.tolist(),ref=ref.tolist(),
                                 feature=R.features(x,q,ref,u0,prev).tolist(),
                                 base=u0.tolist(),stock=u_stock.tolist(),issued=u.tolist()))
            if owns and np.max(abs(u-u0))>.025:changed.append(t)
            actions.append(u.tolist());ref=np.clip(ref+stride*u,lo,hi)
            _,_,done,cap,info=a.exchange(u,S.MP.FAR_COMMAND);prev=q
            for e in info["events"]:
                if e["kind"]!="legal_return":continue
                if e["side"]==-1:far+=1
                elif far:own+=1
            if done or cap or own>=leg+2:break
    if coach and coach.priors.digest()!=memory:raise ValueError("Coaching changed its starting frozen memory")
    out=dict(id=c["id"],leg=leg,role=role,cut=cut,actions=actions,events=a.events,placements=a.point_placements(),
        card=card,shot=shot,public_issued=rows,changed_clocks=changed,terminal=bool(done),censored=bool(cap or bounded),
        cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,protocol_sha256=_hash(PLAN),
        coach_searches=len(coach.notes) if coach else 0)
    o,r=R.pair_result(cached,leg),R.pair_result(out,leg)
    out.update(original=o,graded=r,matched=bool(r and cut and r["incoming"]==c["arrival"]==o["incoming"] and
                                             not out["censored"] and not (r["powered"] and r["next_legal"] is None)))
    out["advantage"]=R.compare(o,r) if out["matched"] else None
    return C.servo.util.normalize(out)


def run(role,core,part,parts):
    p=seal()
    with S.C.speed.fast_court():
        teacher.worker([core],"teacher" if role in ("half","mentor") else "direct")
        for c in cases(role):
            if (c["index"]//2)%parts!=part:continue
            f=path(c,role)
            if not f.exists():
                old=_read(path(c,"fallback"))["cut"] if role!="fallback" else None
                q=acquire(c,role,original_cut=old)
                _write(f,q)
            else:q=_read(f)
            if q["protocol_sha256"]!=_hash(PLAN):raise ValueError("Wrong saved learned body experiment")
            print("TT559",role,c["index"],c["id"],c["leg"]+1,q["advantage"],len(q["changed_clocks"]),round(q["cpu_s"],2),flush=True)


def price():
    p=seal();data=[]
    for c in p["cases"]:
        A={role:_read(path(c,role))for role in ("fallback","half","mentor")if path(c,role).exists()}
        o=A["fallback"]["original"]
        r=dict(id=c["id"],leg=c["leg"],width=c["width"],deep=c["deep"],original=o,
               known_regression=c.get("known_exact_regression_diagnostic",False),roles={})
        for role,g in A.items():
            v=g["advantage"];V=[np.asarray(z["issued"])-z["base"]for z in g["public_issued"]]
            r["roles"][role]=dict(advantage=v,paid=g["graded"],native_match=g["matched"],changed=len(g["changed_clocks"]),
                                  cpu_s=g["cpu_s"],rms=float(np.sqrt(np.mean(np.asarray(V)**2))) if V else None)
        helped=[k for k,v in r["roles"].items() if v["advantage"] is not None and v["advantage"]>0.
                 and v["changed"] and v["rms"] is not None]
        winner=None
        for k in helped:
            if winner is None:winner=k;continue
            a,b=[r["roles"][role]for role in (winner,k)]
            v=R.compare(a["paid"],b["paid"])
            if v>0. or (v==0. and b["rms"]<a["rms"]):winner=k
        r["preferred"]=winner
        data.append(r)
    summary={}
    for k in ("fallback","half","mentor"):
        G=[r["roles"][k]for r in data if not r["known_regression"] and k in r["roles"]]
        summary[k]=dict(completed=len(G),matched=sum(g["native_match"]for g in G),gains=sum(g["advantage"] is not None and g["advantage"]>0 for g in G),
                        losses=sum(g["advantage"] is not None and g["advantage"]<0 for g in G),cpu_s=sum(g["cpu_s"]for g in G))
    D=dict(protocol_sha256=_hash(PLAN),fallback_enrollment=len(p["cases"]),rows=data,summary=summary,
           selected_sources=dict(Counter(r["preferred"] or "zero" for r in data if not r["known_regression"])),
           all_planned_saved=all(path(c,k).exists()for k in ("fallback","half","mentor")for c in cases(k)))
    _write(RESULT,D);print(summary,D["selected_sources"],flush=True);return D


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("seal","fallback","enroll-half","half","enroll-mentor","mentor","price"))
    a.add_argument("--core",type=int,default=0);a.add_argument("--part",type=int,default=0);a.add_argument("--parts",type=int,default=2)
    q=a.parse_args()
    if q.stage.startswith("enroll-"):next_plan(q.stage.removeprefix("enroll-"))
    elif q.stage in ("fallback","half","mentor"):run(q.stage,q.core,q.part,q.parts)
    else:globals()[q.stage]()
