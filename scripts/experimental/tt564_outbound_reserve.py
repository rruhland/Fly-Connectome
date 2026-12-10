"""Causal outbound blade-angle preparation with the next physical ball held fixed."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter,process_time
from unittest.mock import patch
import numpy as np

from . import tt556_relative_replication as H,tt553_relative_practice as R
from . import tt511_departure_action as board
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

ROOT=Path("artifacts/tt564_outbound_reserve")
PLAN=ROOT/"protocol.json";RESULT=ROOT/"physical-results.json"
SEED=5641205;STRATEGIES=("zero","positive","negative")
THETA=.115
OUTBOUND_END=1.02
CAP=350
S=H.S


def available():
    denied=set()
    for name,k in (("tt559_learner_body","cases"),("tt561_signed_advantage","held")):
        f=ROOT.parent/name/"protocol.json"
        if f.exists():denied.update(v["id"]for v in _read(f)[k])
    subsets={}
    base=H.seal()
    for role in ("stock","learned"):
        for stage in ("fresh","retention"):
            for i in range(24):
                f=Path(base["prior_sources"][i]) if role=="stock" and stage=="retention" else H.path(stage,i,role)
                d=_read(f)
                if not d["complete"]:continue
                for j,p in enumerate(d["points"]):
                    id=p["card"]["id"]
                    if id in denied:continue
                    v=p["placements"]["delivered"];E=rally_outcomes(p["events"])
                    for n,o in enumerate(v):
                        if not 1<=n<=6 or not o["near_bounce"] or E[n]["reward"] is None:continue
                        prev=v[n-1]
                        if not prev["near_landed"] or not prev["near_contact"]:continue
                        y=o["far_contact"]["location"][1]
                        lead=o["far_contact"]["time"]-prev["near_contact"]["time"]
                        if y<1.12 or lead<.48:continue
                        item=dict(id=id,stage=stage,role=role,width=p["card"]["exposure"],paid=E[n]["legal"],
                            source=str(f),index_in_stream=i,point_index=j,leg=n,arrival=R.arrival(p["events"],o),
                            own_contact_step=prev["near_contact"]["step"],source_far_step=o["far_contact"]["step"],
                            prior_actual_gap_s=lead,original_far_xyz=o["far_contact"]["location"])
                        key=(role,item["paid"],item["width"]);subsets.setdefault(key,[]).append(item)
    return subsets


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p["pins"].items()):raise ValueError("Changed arm, learned actor or exact source")
        return p
    A=available();cases=[];roots=set()
    # Four interleaved commission cells already span both actor bases, widths and outcome classes.
    cells=(("stock",False,"compact"),("learned",True,"lateral"),("learned",False,"lateral"),("stock",True,"compact"),
           ("learned",False,"compact"),("stock",True,"lateral"),("stock",False,"lateral"),("learned",True,"compact"))
    for k in cells:
        R0=sorted(A.get(k,[]),key=lambda r:digest_json([SEED,r["id"],r["leg"]]))
        q=next((r for r in R0 if r["id"]not in roots),None)
        if q is None:raise ValueError(f"Missing publicly replayable outbound preparation cell {k}")
        roots.add(q["id"]);cases.append(dict(q,case=len(cases)))
    files=(Path(__file__),Path(board.__file__),H.PLAN,H.RESULT,H.F.TRAIN,S.V.CAM_CHECKPOINT,
           Path(S.C.NEAR.local.partner.__file__),board.body.actuator.board.MAP,
           *[Path(c["source"])for c in cases])
    p=dict(schema="tt564-outbound-reference-null-center-authority",seed=SEED,case_list=cases,
       pins={str(f):_hash(f)for f in files},fixed_tilt_rad=THETA,absolute_public_stop_y=OUTBOUND_END,
       commissioning_envelope="Before any physical trial, archived far-side contact depths showed TT478 frequently elects a short-footwork contact. Cutoff 1.02m reflects the broad feasible envelope; enroll archived contacted y≥1.12m, prior real flight≥.48s. Verify every actual role changed only before the physically hashed far strike.",
       intervention="Zero and two opposite signs, one magnitude; not a pose sweep. After the old ball has departed and two genuine even outward camera estimates cross y=.25 m, add a smoothly gained calibrated blade pitch displacement around the current moving ordinary recovery target, regularized to preserve paddle center. Recompute from actual observed optic/body/input reference each clock. Applies only while actual permitted outward evidence is available, finishes at y≥1.02 or detected inward, with no option applied to the next ball.",
       scope="Controlled targeted prior-issued TT503/TT553 receive. Copy no future trajectory and anticipate no lane. Keep the preceding near strike, actual powered far opponent contact and any retarget draw physically identical. Compare exact actual first current input, next official pay and powered reply. Separate observed current body/optic from native geometry and score grading. Validate added commands end before actual far strike.",
       first_stage="First four signed pairs measure physical rate/reserve. Continue second four only when two distinct matched source receipts have at least 1.5deg actual paddle-face or .035rad actuator-state difference at first supported inbound. Do not reinterpret this as paid ability. Fresh/control learning requires at least two different actual answered miss rescues and at least one useful sign not harmful on each previously paid control domain; otherwise close this mechanism without a sweep.")
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p


def vector(mapper, target, radians, lo, hi):
    center,normal,K,J=board.geometry(mapper,target)
    upward=np.array([0.,0.,1.])-normal*normal[2]
    n=np.linalg.norm(upward)
    if n<.24:return target.copy(),0.,0.
    upward/=n
    angle=upward@J
    A=np.vstack((K/.006,angle[None,:]/.070))
    coeff=np.linalg.solve(A.T@A+.12*np.eye(5),A.T@np.array([0.,0.,0.,radians/.070]))
    coeff=np.clip(coeff,np.maximum(-.13,lo[:5]-target[:5]),np.minimum(.13,hi[:5]-target[:5]))
    for _ in range(8):
        aim=target.copy();aim[:5]+=coeff
        m=mapper.predict(aim)[0];disp=float(np.linalg.norm(m[:3]-center))
        normal1=m[3:]/max(.01,np.linalg.norm(m[3:]))
        rise=float(np.arcsin(np.clip(upward@normal1,-1.,1.)))
        if disp<=.008 and abs(rise)<=.14:
            return aim,disp,rise
        coeff*=.5
    return target.copy(),0.,0.


class Window:
    def __init__(self):
        self.confirm=0;self.opened=False;self.finished=False

    def eligible(self,t,x):
        if self.finished:return False
        if x is None:return False
        if self.opened and (x[1]>=OUTBOUND_END or x[4]<-.7):
            self.finished=True;return False
        valid=.25<=x[1]<OUTBOUND_END and x[4]>.92
        if t%2==0 and not self.opened:
            self.confirm=self.confirm+1 if valid else 0
            if self.confirm>=2:self.opened=True
        return bool(self.opened and valid)


def tape(c):
    return _read(Path(c["source"]))["points"][c["point_index"]]


def path(c,role):return ROOT/f"{c['case']:02d}-{c['id']}-{role}.json.gz"


def run_one(c,role):
    original=tape(c);card,shot=original["card"],original["shot"]
    a,res=S.M.WORLD[0];camera,rig,stride,lo,hi=res
    model=H.F.Player("learned") if c["role"]=="learned"else R.rails.stock.Player("phased")
    a.launch(shot,card=card);a.partner.reset(seed=card["seed"])
    eye=S.V.Interleaved(rig,a.control_dt,False)
    ref=np.asarray(_read(S.C.NEAR.source.PLAN)["ready"]).copy()
    stop=cap=bound=False;own=far=0;A=[];traces=[];change=[];activated=[];n=c['leg']
    window=Window();q_last=a.joints.copy();mapper,_=board.body.body()
    g=a.model.geom("learner_racket").id
    dose={"zero":0.,"positive":THETA,"negative":-THETA}[role]
    start=process_time();wall=perf_counter()
    with patch.object(S.M.C.core,"draw",S.C.plan.DRAW),S.C.NEAR.local.partner.enabled([]):
        for t in range(a.max_steps):
            if t>=c["own_contact_step"]+CAP:bound=True;break
            q=a.joints.copy();_,x,_,_,_=eye.step(t,camera,q)
            baseline=model.command(x,q,ref,stride,lo,hi)
            arm=t>=c["own_contact_step"]
            enabled=arm and window.eligible(t,x)
            u=baseline
            if enabled:
                # Ordinary outgoing TT503/553 commands go through the cheap
                # base directly at vy>0; no incoming head supplies a target.
                target=np.clip(model.observed.base(x,q),lo,hi)
                nominal=R.rails.limit_target(target,ref,stride,lo,hi)
                if not np.array_equal(nominal,baseline):raise ValueError("Unexpected stock outgoing action owner")
                if dose:
                    amount=dose*board.smooth((float(x[1])-.27)/.34)
                    target,shift,tilt=vector(mapper,target,amount,lo,hi)
                    u=R.rails.limit_target(target,ref,stride,lo,hi)
                    activated.append(dict(t=t,intended=amount,mapped_shift=shift,mapped_pitch=tilt))
            if arm:
                B=np.array(a.data.geom_xmat[g]).reshape(3,3)
                traces.append(dict(t=t,q=q.tolist(),q_dot=((q-q_last)*60).tolist(),ref=ref.tolist(),x=None if x is None else x.tolist(),
                    center_evaluator_only=a.data.geom_xpos[g].copy().tolist(),normal_evaluator_only=B[:,2].tolist(),
                    current_added=float(np.max(abs(u-baseline)))))
            if np.max(abs(u-baseline))>1.e-10:change.append(t)
            if not change:
                if t>=len(original["actions"]) or not np.array_equal(u,original["actions"][t]):
                    raise ValueError(f"Archived unchanged prefix disagrees at {card['id']}/{t}")
            A.append(u.tolist())
            _,_,stop,cap,info=a.exchange(u,S.MP.FAR_COMMAND)
            ref=np.clip(ref+stride*u,lo,hi);q_last=q
            for k in info["events"]:
                if k["kind"]!="legal_return":continue
                if k["side"]==-1:far+=1
                elif far:own+=1
            if stop or cap or (own>=n+1 and far>=n+2):break
    pl=a.point_placements()
    e=dict(actions=A,events=a.events,placements=pl)
    now=R.pair_result(e,n);old=R.pair_result(original,n)
    offer=pl["delivered"][n] if len(pl["delivered"])>n else None
    far_cut=offer["far_contact"]["step"]if offer else None
    prior_hit=(pl["delivered"][n-1]["near_contact"] if len(pl["delivered"])>=n else None)
    prior_orig=original["placements"]["delivered"][n-1]["near_contact"]
    changed_safe=bool(not change or (far_cut is not None and min(change)>c["own_contact_step"] and max(change)<far_cut))
    repeated=bool(offer and now and now["incoming"]==old["incoming"]==c["arrival"]and prior_hit==prior_orig)
    actual_before_far=[r for r in traces if far_cut is not None and r['t']<far_cut]
    first_in=next((r['t'] for r in traces if far_cut is not None and r['t']>=far_cut and r['t']%2==0
                   and r["x"]is not None and r["x"][4]<-.9),None)
    result=dict(id=c["id"],leg=n,width=c["width"],policy=c["role"],role=role,card=card,shot=shot,
        previous_hit_exact=prior_hit==prior_orig,same_current_incoming=repeated,changed_only_before_far=changed_safe,
        official=now,original=old,actual_far_step=far_cut,first_new_even_inbound=first_in,
        last_clock_before_far=actual_before_far[-1]["t"] if actual_before_far else None,
        trace=traces,activation=activated,changed=change,terminal=bool(stop),censored=bool(cap or bound),
        cpu_s=process_time()-start,wall_s=perf_counter()-wall,**e,protocol_sha256=_hash(PLAN))
    return S.C.servo.util.normalize(result)


def effect(one,two,t):
    if t is None:return None
    a,b=[next((z for z in r["trace"]if z["t"]==t),None)for r in (one,two)]
    if a is None or b is None:return None
    diff=lambda k:np.asarray(b[k])-a[k]
    angle=np.degrees(np.arccos(np.clip(abs(float(np.dot(b["normal_evaluator_only"],a["normal_evaluator_only"]))),-1.,1.)))
    D=diff("q")[:5];us=diff("q_dot")[:5]
    return dict(clock=t,q_max_rad=float(abs(D).max()),q_rate_max_rad_s=float(abs(us).max()),
        ref_max_rad=float(abs(diff("ref")[:5]).max()),
        center_distance_mm=float(np.linalg.norm(diff("center_evaluator_only"))*1000.),
        face_degrees=float(angle),exact_observed_packet=a['x']==b['x'])


def grade(n):
    p=seal();rows=[]
    for c in p["case_list"][:n]:
        A={role:_read(path(c,role))for role in STRATEGIES};base=A["zero"]
        rows.append(dict(id=c["id"],leg=c["leg"],width=c["width"],policy=c["role"],stock=base["original"],
            alternatives={key:dict(changed=len(r["changed"]),scope=r["changed_only_before_far"],
               identical=r["same_current_incoming"],actual=r["official"],
               at_far=effect(base,r,base["last_clock_before_far"]),
               at_inbound=effect(base,r,base["first_new_even_inbound"]),
               paired_return=(int(r["official"]["legal"])-int(base["official"]["legal"])
                  if r["same_current_incoming"] and r["changed_only_before_far"] and r["official"] and base["official"] else None),
                all_cpu_s=r['cpu_s']) for key,r in A.items() if key!="zero"}))
    authority=[r["id"]for r in rows if any(m["scope"]and m["identical"]and m["at_inbound"]is not None and
                (m["at_inbound"]["face_degrees"]>=1.5 or m["at_inbound"]["q_max_rad"]>=.035)for m in r["alternatives"].values())]
    healthy=[{"id":r["id"],"role":k}for r in rows for k,s in r["alternatives"].items()if s["paired_return"]==1 and s["actual"]["powered"]]
    lost=[{"id":r["id"],"role":k}for r in rows for k,s in r["alternatives"].items()if s["paired_return"]==-1]
    return dict(n=n,protocol_sha256=_hash(PLAN),rows=rows,surviving_authority=authority,physically_supported=len(authority)>=2,
                new_real_answered=healthy,paid_lost=lost,
                eligible_new_learning=len({r['id']for r in healthy})>=2 and not lost)


def play(core):
    p=seal();S.C.worker([core])
    for i,c in enumerate(p["case_list"]):
        if i==4:
            f=grade(4);_write(RESULT,f)
            if not f["physically_supported"]:print("TT564 no surviving authority",f["surviving_authority"],flush=True);return
        for role in STRATEGIES:
            f=path(c,role)
            if not f.exists():_write(f,run_one(c,role))
            q=_read(f)
            if q["protocol_sha256"]!=_hash(PLAN):raise ValueError("Foreign trajectory tape")
            print("TT564",i,c["id"],role,"change",len(q["changed"]),"exact",q["same_current_incoming"],"legal",q["official"]["legal"]if q["official"]else None,round(q["cpu_s"],2),flush=True)
    _write(RESULT,grade(len(p["case_list"])))


if __name__=="__main__":
    a=ArgumentParser(description=__doc__);a.add_argument("stage",choices=("seal","play"));a.add_argument("--core",type=int,default=0)
    q=a.parse_args();play(q.core) if q.stage=="play" else seal()
