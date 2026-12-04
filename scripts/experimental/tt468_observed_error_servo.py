"""Does the measured local blade error tell a direct controller which way to change?"""
from argparse import ArgumentParser
from contextlib import contextmanager
from functools import partial
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import tt465_temporal_benefit as course
from . import tt395_optical_board as optical
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

old=course.old
ROOT=Path("artifacts/tt468_observed_error_servo")
PLAN=ROOT/"protocol.json"
MODEL=ROOT/"servo.json"
PILOT=ROOT/"signed-physical.json.gz"
SCALE=np.array([.045,.040,.44])
DT=1./60.
MAX_RATE=.34
CLOCKS=8
ROLES=("zero","correct","reverse")
BOARD=None


def map_board():
    global BOARD
    if BOARD is None:BOARD=optical.BodyMap()
    return BOARD


def take(group,n):
    q=sorted(group,key=lambda k:k["x"])
    assert n<=len(q)
    return [q[int(i)] for i in np.linspace(0,len(q)-1,n).round()]


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p["pins"].items()):raise ValueError("Changed physical source")
        return p
    ROOT.mkdir(exist_ok=True,parents=True)
    o=old.seal();faults=o["chronological"]
    touch=take([r for r in faults if r["touch"]],7)
    empty=take([r for r in faults if not r["touch"]],2)
    protect=take(o["known_paid"],3)
    cases=sorted(touch+empty+protect,key=lambda r:(not bool(r["grade"]["opening"]),r["x"]))
    graded=[Path("artifacts/tt455_memory_integration")/f"{p}-incumbent.json.gz" for p in ("practice","held")]
    p=dict(schema="TT468-observed-signed-error-v1",cases=cases,geometry=list(map(str,graded)),
           pins={str(q):_hash(q) for q in (old.PLAN,course.DATA,*graded,optical.MAP)},
           scope="Nine genuinely missed and three previously paid physical openings. All experimental releases excluded "
                 "from geometry and actuator effect fitting. No fresh full games unless legal gains repeat.",
           method="Learn the same-frame distribution of ball–blade gap and forward blade rate in actual paid approaches. "
                  "Infer signed local actuation response from real matched movement. Add only bounded feedback to the "
                  "unchanged incumbent, with no supplied intercept, fixed blade pose or motor trajectory.",
           gate="Correct must earn at least two distinct missed openings over zero, have one additional paid opening "
                "over reverse and retain every ordinary paid control before expansion.",max_correction=MAX_RATE,clocks=CLOCKS)
    _write(PLAN,p);return p


def optical_key(x):
    return np.r_[1.,x[0]/.25,(x[1]+1.09)/.30,(x[2]-1.)/.20,x[3]/1.30,(x[4]+3.7)/1.55,x[5]/1.80]


def blade_signals(x,now,past,dt):
    return np.r_[now[0]-x[0],now[2]-x[2],(now[1]-past[1])/dt]



def public_windows(events):
    """Bound a successful reception by public score order, not actual strike timing."""
    windows=[];far=None;previous_score=0.;index=0
    for v in events:
        if v["kind"]!="legal_return":continue
        if v["side"]==-1:
            far=v["time"];index+=1
        elif v["side"]==1:
            if far is not None:
                windows.append((index,max(previous_score,far-.35),v["time"]))
            previous_score=v["time"];far=None
    return windows


def public_segment(sensor,a,b):
    tracks=[]
    for j,(t,x,*_) in enumerate(sensor):
        if j<3 or x is None or not a<(t*DT)<b:continue
        if not old.M.RANGE[0]<x[1]<old.M.RANGE[1] or x[4]>=-1.1:continue
        if not tracks or j-tracks[-1][-1]>3:tracks.append([])
        tracks[-1].append(j)
    return tracks[-1] if tracks else []


def ordinary(plan,excluded,public=False):
    rows=[]
    for f in plan["geometry"]:
        for r in _read(Path(f))["rows"]:
            if r["id"] in excluded:continue
            sensor=r["tt386"]["sensor"]
            pose=map_board().predict([s[2] for s in sensor])
            if public:
                for _,a,b in public_windows(r["events"]):
                    for j in public_segment(sensor,a,b):
                        x=np.asarray(sensor[j][1])
                        rows.append((optical_key(x),blade_signals(x,pose[j],pose[j-2],2*DT),r["id"]))
                continue
            for truth,native in zip(rally_outcomes(r["events"]),r["placements"]["delivered"],strict=True):
                if truth["reward"]!=1 or not native["near_contact"]:continue
                a,b=(native[k]["time"] for k in ("far_contact","near_contact"))
                for j,(tick,x,*_) in enumerate(sensor):
                    if j<3 or x is None or not a<(tick*DT)<b:continue
                    if not old.M.RANGE[0]<x[1]<old.M.RANGE[1] or x[4]>=-1.1:continue
                    rows.append((optical_key(np.asarray(x)),blade_signals(np.asarray(x),pose[j],pose[j-2],2*DT),r["id"]))
    return rows


def effects(excluded):
    """Same actual prefix and same elapsed clocks. The incoming camera position cancels."""
    rows=[]
    for e in _read(course.DATA)["rows"]:
        if e["id"] in excluded:continue
        for s in e["slots"]:
            if s["slot"]!=1:continue
            for a,b in combinations(s["probes"],2):
                x,y=[{q["changed_clock"]:q for q in p["achieved_encoder_response"]} for p in (a,b)]
                if not all(k in x and k in y and x[k]["tick"]==y[k]["tick"] for k in (3,6)):continue
                a3,a6,b3,b6=map_board().predict([x[3]["encoder"],x[6]["encoder"],y[3]["encoder"],y[6]["encoder"]])
                du=(np.mean([v["issued"] for v in a["issued"][:6]],axis=0)
                    -np.mean([v["issued"] for v in b["issued"][:6]],axis=0))
                dp=np.r_[a6[0]-b6[0],a6[2]-b6[2],(a6[1]-a3[1]-b6[1]+b3[1])/(3*DT)]
                if np.linalg.norm(du)>.05:rows.append((du,dp/SCALE,e["id"]))
    return rows


def regression(X,Y,ids,penalty):
    X,Y=np.asarray(X),np.asarray(Y)
    _,i,n=np.unique(ids,return_inverse=True,return_counts=True);w=1/np.sqrt(n[i])
    return np.linalg.solve((X.T*w)@X+penalty*np.eye(X.shape[1]),(X.T*w)@Y)


def fit(public=False):
    p=seal();excluded={r["id"] for r in p["cases"]}
    X,Y,g=(np.asarray(v) for v in zip(*ordinary(p,excluded,public),strict=True))
    geometry=regression(X,Y,g,.48)
    width=np.maximum(np.quantile(abs(Y-X@geometry),.55,axis=0),[.012,.012,.14])
    U,D,h=(np.asarray(v) for v in zip(*effects(excluded),strict=True))
    B=regression(U,D,h,.19).T
    inv=B.T@np.linalg.inv(B@B.T+.20*np.eye(3))
    yy=[];zz=[]
    for label in np.unique(h):
        sel=h!=label
        L=regression(U[sel],D[sel],h[sel],.19)
        yy.append(np.mean((D[~sel]-U[~sel]@L)**2,axis=0));zz.append(np.mean(D[~sel]**2,axis=0))
    diagnostic=dict(optical_prior_rows=len(X),optical_prior_releases=len(set(g)),matched_response_pairs=len(U),
                    response_releases=len(set(h)),held_release_error_relative_to_zero=(np.mean(yy,axis=0)/
                    np.maximum(1.e-9,np.mean(zz,axis=0))).tolist(),singular_values=np.linalg.svd(B,compute_uv=False).tolist())
    m=dict(protocol=_hash(PLAN),geometry=geometry.tolist(),tolerance=width.tolist(),body=B.tolist(),
           inverse=inv.tolist(),calibration=diagnostic)
    if public:m["selection"]="Only public near/far legal return times, camera inward segments, and encoders"
    _write(ROOT/"servo-public.json" if public else MODEL,m);print(diagnostic,flush=True)


def delta(model,x,q,qprior):
    now,past=map_board().predict([q,qprior])
    out=blade_signals(x,now,past,2*DT);center=optical_key(x)@model["geometry"];e=center-out
    outside=np.sign(e)*np.maximum(0.,abs(e)-model["tolerance"])
    raw=np.asarray(model["inverse"])@(outside/SCALE)
    return np.clip(.62*raw,-MAX_RATE,MAX_RATE),dict(achieved=out.tolist(),target=center.tolist(),error=e.tolist(),
                outside=outside.tolist(),rate=raw.tolist())


class Player(course.View):
    def __init__(self,c,shot):
        super().__init__(c,shot)
        self.start_tick=None;self.path=[];self.departure=[]

    def control(self,obs,model,sign):
        x,q,k=obs;t=self.t
        if x is not None and self.start_tick is not None:self.departure.append([t,x.tolist()])
        if (self.credit.next_index()==1 and k is not None and self.cue(k) is not None and len(self.trail)>=3):
            if self.start_tick is None:self.start_tick=t
            if t-self.start_tick<CLOCKS:
                signal,rec=delta(model,x[:6],q[:5],np.asarray(self.trail[-3][2]))
                self.path.append(dict(t=t,ball=x.tolist(),**rec))
                if sign!=0:
                    self.option=0;self.first=k.copy();self.count=0
                    old.Run.move(self,obs,lambda _:0,np.array([sign*signal]))
                    return
        old.Run.move(self,(x,q,None),lambda _:None,np.zeros((1,5)))

    def restore(self,snap):
        p=super().restore(snap)
        self.start_tick=None;self.path=[];self.departure=[]
        return p


@contextmanager
def arena(e):
    with patch.object(old.M.C.core,"draw",partial(old.law,e["law"])):
        yield Player(e["card"],e["shot"])


def one_plane(track):
    for (ta,a),(tb,b) in zip(track,track[1:]):
        if tb-ta<=3 and a[4]>.6 and b[4]>.6 and a[1]<=-.65<b[1]:
            f=(-.65-a[1])/(b[1]-a[1])
            return [ta+f*(tb-ta),a[0]+f*(b[0]-a[0]),a[2]+f*(b[2]-a[2])]
    return None


def pilot_one(e,model_path=MODEL):
    model=_read(model_path);r=old.archive(e["file"])[e["id"]]
    with arena(e) as run:
        while not run.terminal:
            p=run.sense()
            if p[2] is not None and run.cue(p[2]) is not None:
                snap=run.capture(p);break
            run.control(p,model,0)
        else:raise ValueError(f"No causal approach in {e['id']}")
        row=dict(id=e["id"],known_outcome=e["grade"],prefix_clock=run.t,prefix_sha=digest_json(run.actions),
                 native_x=e["x"],actual_initial_touch=e["touch"],arms={})
        for a,sign in zip(ROLES,(0,1,-1),strict=True):
            p=run.restore(snap)
            while not run.terminal and run.credit.far<2 and run.t<run.a.max_steps:
                run.control(p,model,sign)
                if not run.terminal and run.credit.far<2:p=run.sense()
            place=run.a.point_placements();result=course.target(run.a.events,place,1)
            if result is None or result["reward"] is None or not course.matched(r["placements"],place,1):
                raise ValueError(f"Changed or unresolved first physical receipt {e['id']} {a}")
            if a=="zero" and (digest_json(run.actions)!=digest_json(r["actions"][:len(run.actions)])
                   or digest_json(run.a.events)!=digest_json(r["events"][:len(run.a.events)])):
                raise ValueError(f"Incumbent lost native parity on {e['id']}")
            row["arms"][a]=dict(first=result,path=run.path.copy(),actions_sha=digest_json(run.actions),
                events_sha=digest_json(run.a.events),signed_changes=run.changed.copy(),
                outgoing_plane=one_plane(run.departure))
    return row


def pilot(cores,public=False):
    model_path=ROOT/"servo-public.json" if public else MODEL
    path=ROOT/"signed-physical-public.json.gz" if public else PILOT
    p=seal();pin=_hash(model_path)
    o=_read(path) if path.exists() else dict(model=pin,rows=[])
    if o["model"]!=pin:raise ValueError("Changed frozen servo")
    d={r["id"]:r for r in o["rows"]};pending=[r for r in p["cases"] if r["id"] not in d]
    if not pending:return
    with get_context("spawn").Pool(len(cores),initializer=old.worker,initargs=(cores,)) as pool:
        for r in pool.imap_unordered(partial(pilot_one,model_path=model_path),pending,chunksize=1):
            d[r["id"]]=r;o["rows"]=[d[j["id"]] for j in p["cases"] if j["id"] in d];_write(path,o)
            print("native",len(d),r["id"],[(k,z["first"]["reward"],len(z["signed_changes"])) for k,z in r["arms"].items()],flush=True)


def report(public=False):
    physical=_read(ROOT/"signed-physical-public.json.gz" if public else PILOT);plan=seal()
    model=_read(ROOT/"servo-public.json" if public else MODEL)
    if [r["id"] for r in physical["rows"]]!=[r["id"] for r in plan["cases"]]:
        raise ValueError("A signed pilot case is missing")
    rows=[]
    for r in physical["rows"]:
        a=r["arms"]
        index={k:{p["t"]:p for p in v["path"]} for k,v in a.items()}
        times=sorted(set.intersection(*(set(s) for s in index.values())))
        # Only compare contemporaneous motion while corrected and unchanged policies still
        # observe the same incoming ball; no post-hit optical error is counted as steering.
        paired=[t for t in times if all(np.allclose(index[k][t]["ball"],index["zero"][t]["ball"],
                                                    rtol=0,atol=1.e-5) for k in ROLES)]
        norm=lambda k,t:float(np.linalg.norm(np.asarray(index[k][t]["outside"])/SCALE))
        outcomes={k:d["first"]["reward"] for k,d in a.items()}
        rows.append(dict(id=r["id"],outcomes=outcomes,initial_touch=r["actual_initial_touch"],
                         outside_error_at_start=(norm("zero",paired[0]) if paired else None),
                         outside_error_before_contact=({k:norm(k,paired[-1]) for k in ROLES} if paired else None),
                         matched_visible_clocks=len(paired),signed_clocks={k:len(d["signed_changes"]) for k,d in a.items()},
                         powered={k:d["first"]["powered"] for k,d in a.items()},
                         won_on_return={k:d["first"]["won_on_return"] for k,d in a.items()},
                         measured_outgoing_plane={k:d["outgoing_plane"] for k,d in a.items()}))
    total={k:sum(r["outcomes"][k] for r in rows) for k in ROLES}
    rescues=[r["id"] for r in rows if r["outcomes"]["zero"]==0 and r["outcomes"]["correct"]==1]
    correct_over_reverse=[r["id"] for r in rows if r["outcomes"]["reverse"]==0 and r["outcomes"]["correct"]==1]
    losses=[r["id"] for r in rows if r["outcomes"]["zero"]==1 and r["outcomes"]["correct"]==0]
    pass_gate=len(rescues)>=2 and len(correct_over_reverse)>=1 and not losses
    result=dict(calibration=model["calibration"],roles=total,new_rescues=rescues,signed_advantage=correct_over_reverse,
                old_paid_losses=losses,expand_fresh=pass_gate,paired_openings=rows)
    _write(ROOT/("results-public.json" if public else "results.json"),result)
    print({k:v for k,v in result.items() if k!="paired_openings"})


def enroll():
    a=ROOT/"fresh-plan.json";v=_read(ROOT/"results.json")
    if not v["expand_fresh"]:raise ValueError("Repeatable native legal-gain criterion did not pass")
    model_pin=_hash(MODEL)
    if a.is_file():
        z=_read(a)
        if z["model"]!=model_pin:raise ValueError("Changed presealed servo")
        return z
    pool=old.M.C.mixed.h.old.base.low.pool
    raw=pool.measured_launches(old.M.G.FEEDS)
    _,_,seeds,deny,limits,_=pool.reference.candidate_pool()
    manifests=set(old.M.G.manifests(before=468))
    for root in ROOT.parent.glob("tt4[3456][0-9]_*"):
        for token in ("*plan.json","**/protocol.json","*starts.json"):
            manifests.update(root.glob(token))
    for p in manifests:
        for r in old.M.G.fresh.records(_read(p)):
            i=r.get("id",r.get("release"))
            if isinstance(i,int):deny.add(i)
            seeds.update(r[k] for k in ("seed","reply_seed") if isinstance(r.get(k),int))
    def fp(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    seen={fp(i) for i in deny if i in raw};available=[]
    for i in sorted(pool.eligible(raw,deny,limits)):
        if i%16==9 and fp(i) not in seen:available.append(i);seen.add(fp(i))
    rng=np.random.default_rng(4681204);rng.shuffle(available)
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(s);return s
    deck=[]
    for band in old.BANDS:
        ranks=[dict(pool.card(i,"full",j,seed()),opening="random",profile="reach",width_band=band,reply_seed=seed())
               for j,i in enumerate(available[:64])]
        del available[:64]
        ranks.sort(key=lambda c:old.graded.draw(c,0)[0])
        for group in np.array_split(np.arange(len(ranks)),3):
            deck.extend(ranks[int(i)] for i in rng.choice(group,2,replace=False))
    rng.shuffle(deck)
    cases=[dict(id=c["id"],card=dict(c,index=j),shot=pool.rotate(raw[c["id"]]),law="graded") for j,c in enumerate(deck)]
    past=[r for r in seal()["cases"] if r["grade"]["opening"]==1]
    p=dict(schema="TT468-untuned-physical-transfer",model=model_pin,signed_pilot=_hash(PILOT),
           cases=cases,retention_controls=past,
           assessment="Eighteen new complete independent points, six each at the registered graded widths. "
                      "All scores are native per-point legal returns and not a prospective TT462 streak. "
                      "Three separate previously paid controls play their entire archived points.")
    _write(a,p);return p


def whole(job):
    e,role=job
    m=_read(MODEL)
    with arena(e) as run:
        while not run.terminal and run.t<run.a.max_steps:
            run.control(run.sense(),m,0 if role=="zero" else 1)
        if not run.terminal:raise ValueError("Game did not resolve")
        place=run.a.point_placements()
        out=dict(id=e["id"],band=e["card"].get("width_band","standard"),
                 events=run.a.events,placements=place,actions=run.actions,signed=run.changed,path=run.path,
                 first=course.target(run.a.events,place,1))
        out["grade"]=old.P.grade(out)
    return out


def held(cores,role):
    p=enroll()
    path=ROOT/f"held-{role}.json.gz"
    out=_read(path) if path.exists() else dict(plan=_hash(ROOT/"fresh-plan.json"),rows=[])
    if out["plan"]!=_hash(ROOT/"fresh-plan.json"):raise ValueError("Changed held panel")
    cases=p["cases"]+p["retention_controls"]
    d={r["id"]:r for r in out["rows"]};pending=[(r,role) for r in cases if r["id"] not in d]
    if not pending:return
    with get_context("spawn").Pool(len(cores),initializer=old.worker,initargs=(cores,)) as pool:
        for r in pool.imap_unordered(whole,pending,chunksize=1):
            d[r["id"]]=r;out["rows"]=[d[e["id"]] for e in cases if e["id"] in d];_write(path,out)
            print("whole",role,len(d),r["id"],r["grade"],len(r["signed"]),flush=True)


def whole_report():
    from statistics import median
    deck=enroll();cards=deck["cases"]
    tables={a:{r["id"]:r for r in _read(ROOT/f"held-{a}.json.gz")["rows"]} for a in ("zero","correct")}
    cases={a:[t[r["id"]] for r in cards] for a,t in tables.items()}
    def total(rr):
        g=[r["grade"] for r in rr]
        return dict(legal=sum(z["own"] for z in g),median=median(z["own"] for z in g),
                    powered=sum(z["powered"] for z in g),zeros=sum(z["own"]==0 for z in g),
                    opening_faults=sum(z["opening"]==0 for z in g),missing_feed=sum(z["opening"] is None for z in g),
                    near_player_wins=sum(z["won_on_return"] for z in g),changed=sum(bool(z["signed"]) for z in rr))
    def wins(r):
        return [z["won_on_return"] for z in rally_outcomes(r["events"])]
    def compare(a,b,archive=None):
        if archive is not None:
            assert digest_json(a["actions"])==archive["tape"] and digest_json(a["events"])==archive["referee"]
        e,f=(r["placements"] for r in (a,b)); paired=course.matched(e,f,1)
        exact_gain=[];exact_loss=[]
        for i,(x,y) in enumerate(zip(rally_outcomes(a["events"]),rally_outcomes(b["events"])),1):
            if course.matched(e,f,i) and x["legal"]!=y["legal"]:
                (exact_gain if y["legal"] else exact_loss).append(i)
        t=b["signed"][0]["t"] if b["signed"] else len(a["actions"])
        return dict(id=a["id"],band=a["band"],base=a["grade"],changed=b["grade"],
                    matched_first=paired,signed_ticks=len(b["signed"]),
                    physical_prefix_equal=a["actions"][:t]==b["actions"][:t],
                    exact_gain=exact_gain,exact_loss=exact_loss,
                    base_point_won=any(wins(a)),changed_point_won=any(wins(b)))
    comparison=[compare(a,b) for a,b in zip(cases["zero"],cases["correct"],strict=True)]
    retained=[compare(tables["zero"][r["id"]],tables["correct"][r["id"]],r) for r in deck["retention_controls"]]
    final=dict(held={a:total(rr) for a,rr in cases.items()},
               by_width={a:{band:total([r for r in rr if r["band"]==band]) for band in old.BANDS}
                         for a,rr in cases.items()},
               pairing=comparison,old_complete_controls=retained,
               note="Genuinely new independent native games. No continuous counted streak was tested.")
    _write(ROOT/"full-results.json",final)
    print(final["held"],"old",retained)


def qualify():
    p=seal();excluded={r["id"] for r in p["cases"]}
    a=ordinary(p,excluded);b=ordinary(p,excluded,True)
    equal=len(a)==len(b) and all(x[2]==y[2] and np.array_equal(x[0],y[0]) and np.array_equal(x[1],y[1])
                                      for x,y in zip(a,b,strict=True))
    native=_read(MODEL);public=_read(ROOT/"servo-public.json")
    exact={k:native[k]==public[k] for k in ("geometry","tolerance","body","inverse","calibration")}
    output=dict(ordered_feature_and_response_equality=equal,native_selected_frames=len(a),public_selected_frames=len(b),
                coefficient_equality=exact,both_models_identical=equal and all(exact.values()),
                fit_public_inputs=["causal public score order","camera inward-segment samples","encoder-rate traces"],
                other_inputs="TT395 optical body calibration; native state only seals matched physical evaluator branches",
                frozen_primary_unchanged=(enroll()["model"]==_hash(MODEL)))
    _write(ROOT/"public-training-equivalence.json",output);print(output)


if __name__=="__main__":
    p=ArgumentParser();p.add_argument("stage",choices=("seal","fit","pilot","report","enroll","held","whole-report","fit-public","pilot-public","report-public","qualify"));p.add_argument("--cores",type=int,nargs="+",default=[3]);p.add_argument("--role",choices=("zero","correct"),default="correct")
    a=p.parse_args()
    if a.stage=="seal":print(len(seal()["cases"]))
    elif a.stage=="fit":fit()
    elif a.stage=="pilot":pilot(a.cores)
    elif a.stage=="report":report()
    elif a.stage=="enroll":print(len(enroll()["cases"]))
    elif a.stage=="held":held(a.cores,a.role)
    elif a.stage=="whole-report":whole_report()
    elif a.stage=="fit-public":fit(True)
    elif a.stage=="pilot-public":pilot(a.cores,True)
    elif a.stage=="report-public":report(True)
    else:qualify()
