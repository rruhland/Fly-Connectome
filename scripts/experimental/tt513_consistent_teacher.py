"""Actually teach with student-aligned choices among the strong teacher's robust candidates."""
from argparse import ArgumentParser
from copy import copy, deepcopy
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import tt500_warm_root as harness
from . import tt503_factored_servo as phase
from . import tt507_paid_phase_course as comparable
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

ROOT = Path("artifacts/tt513_consistent_teacher")
PLAN = ROOT / "protocol.json"
SEED = 5131204
N_TRAIN = 6
N_HELD = 10
SLACK = .24
RISK_SLACK = .045
FIRST_DELTA = .05
FIT_GAIN = .012
LEASE = 5
MODES = ("stock", "aligned")
teacher = harness.teacher
base = phase.base
match = phase.incumbent.match


def seal():
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists():
        p = _read(PLAN)
        if any(_hash(Path(f)) != h for f,h in p["pins"].items()):
            raise ValueError("Changed registered mentor, target bank, or physical source")
        return p
    source = teacher.seal()
    g = teacher.G
    pool,raw = match.measured()
    _,_,seeds,deny,limits,_ = pool.reference.candidate_pool()
    manifests = set(g.manifests(before=1000))
    for d in ROOT.parent.glob("tt[45][0-9][0-9]_*"):
        if d == ROOT:
            continue
        for pat in ("*plan.json","**/protocol.json","*allocation.json","*starts.json",
                    "**/streak-*.json.gz","**/stream-*.json.gz","fresh-??-initial.json.gz"):
            manifests.update(d.glob(pat))
    for f in sorted(manifests):
        for r in g.fresh.records(_read(f)):
            i = r.get("id",r.get("release"))
            if isinstance(i,int):
                deny.add(i)
            seeds.update(r[k] for k in ("seed","reply_seed") if isinstance(r.get(k),int))
    def fingerprint(i):
        return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    seen = {fingerprint(i) for i in deny if i in raw}
    rng = np.random.default_rng(SEED)
    ids=[]
    for i in rng.permutation(sorted(i for i in pool.eligible(raw,deny,limits) if i%16==13)):
        i=int(i)
        sign=fingerprint(i)
        if sign in seen:
            continue
        seen.add(sign);ids.append(i)
        if len(ids)==56:
            break
    if len(ids)<N_TRAIN+N_HELD+16:
        raise ValueError("Fresh source/held/continuation IDs insufficiently disjoint")
    def seed():
        while (i:=int(rng.integers(1,2**30))) in seeds:
            pass
        seeds.add(i)
        return i
    def card(i,j):
        return dict(pool.card(i,"full",j,seed()),index=j,opening="random",profile="reach",
                    exposure=("compact","lateral")[j%2],reply_seed=seed())
    train=[card(i,50+j) for j,i in enumerate(ids[:N_TRAIN])]
    held=[card(i,j) for j,i in enumerate(ids[N_TRAIN:N_TRAIN+N_HELD])]
    files=[Path(__file__), Path(__file__).with_name("tt513_consistent_student.py"),
           Path(harness.__file__), teacher.PLAN, phase.PLAN, phase.WEIGHTS,
           base.ROOT/"residual.npz", Path(phase.__file__), Path(base.local.partner.__file__),
           Path(comparable.__file__), teacher.ROOT/"teacher"/"001.json.gz",
           phase.ROOT/"streak-04-phased.json.gz",phase.ROOT/"streak-20-phased.json.gz"]
    p=dict(pins={str(f):_hash(f) for f in files},seed=SEED,ready=source["ready"],
           shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in train+held}, practice=train,
           assessment=held,continuation_ids=ids[N_TRAIN+N_HELD:],answered_cap=harness.CAP,
           retention=[4,20],slack=SLACK,risk_slack=RISK_SLACK,first_delta=FIRST_DELTA,
           method="Change only the strong mentor's last choice among long-screened, same-robustness "
              "near-optimal candidates. Rank using the frozen current TT503 direct feedback law and "
              "teacher nominal trace to estimate command differences for the next five controls. "
              "Nominal continuation only proposes a comparable choice; scores and lesson labels come "
              "from actual actuated opponent/near-arm trajectories. Do not decrease choice distance "
              "unless the alternative's first normalized signed command differs by at least .05. "
              "Run six matched stock/aligned practice points with six-powered cap. Stop after the "
              "first two if there is no altered real paid receive, or aligned loses >2 paid returns. "
              "Learn with matched actually paid data dose by source and phase, preserving both raw and "
              "ordinary coached controls. The held pupil computes one present feedback command and "
              "cannot call either teacher rank or nominal trace.")
    _write(PLAN,p)
    return p


def u_for(target,ref,stride,lo,hi):
    return np.clip((np.clip(target,lo,hi)-ref)/stride,-.8,.8)


def frozen_copy(pupil):
    actor=copy(pupil)
    actor.prior=deepcopy(pupil.prior)
    actor.observed=deepcopy(pupil.observed)
    return actor


class Distillability:
    """Simulator scoring is a training proposal. Only enacted play can credit it."""

    def __init__(self,model,pupil,rails):
        self.m,self.pupil,self.rails=model,pupil,rails
        self.before=None
        self.log=[]
        self.original_step = model.step
        self.original_robust = model.robust

    def step(self,t,eye,x,q,ref,raw):
        if x is not None and x[4]<-.9 and -1.62<x[1]<-.49 and x[2]>.77 and t>=self.m.next:
            self.before=frozen_copy(self.pupil)
        else:
            self.before=None
        b,k,cheap,age,goal=self.pupil.inputs(x,q,ref)
        if not np.array_equal(raw,b):
            raise ValueError("Pupil shadow failed to reproduce teacher's actual cheap field")
        guess=u_for(goal,ref,*self.rails)
        self.state=dict(t=t,x=x,q=q,ref=ref.copy(),guess=guess)
        actual=self.original_step(t,eye,x,q,ref,raw)
        self.state=None
        lease=self.m.best is not None and 0<=t-self.m.tick<self.m.lease
        if lease and age<0:
            raise ValueError("Actual aligned lease outside the public cadence")
        self.log.append(dict(t=t,key=k.tolist(),age=age,cheap=cheap.tolist(),student_u=guess.tolist(),
              search_owned=bool(lease),source_tick=self.m.tick if lease else None))
        return actual

    def cost(self,g,trace):
        s=self.state
        fringe=frozen_copy(self.before)
        ref=s["ref"].copy()
        stride,lo,hi=self.rails
        mismatch=[]
        for j in range(LEASE):
            x,q=s["x"],s["q"]
            if j:
                t=trace[j]
                if not np.isfinite(t[:11]).all() or t[4]>=-.9:
                    break
                x,q=t[:6],np.r_[t[6:11],q[-1]]
            student=fringe.command(x,q,ref,stride,lo,hi)
            if j==0 and not np.array_equal(student,s["guess"]):
                raise ValueError("First proposal did not use the same physical public state")
            nominate=u_for(g[j],ref,stride,lo,hi)
            mismatch.append(np.mean((student[:5]-nominate[:5])**2))
            ref=np.clip(ref+nominate*stride,lo,hi)
        # Earlier signed rates are usually most transferable, but this is a
        # complete lease comparison wherever the nominal ball remains inward.
        w=np.r_[.36,np.repeat(.16,LEASE-1)][:len(mismatch)]
        return float(np.sqrt(w@mismatch/w.sum())),len(mismatch)

    def robust(self,goals,rank,nominal):
        saved=[]
        uncertainty=self.m.uncertainty
        def consume(*a,**k):
            r=uncertainty(*a,**k)
            saved.append(r)
            return r
        with patch.object(self.m,"uncertainty",consume):
            choice,agreement,quality=self.original_robust(goals,rank,nominal)
        if len(saved)!=1:
            raise ValueError("Unreviewed uncertainty screen")
        agree,quality_all=saved[0]
        i=int(np.flatnonzero(rank==choice)[0])
        if self.before is None or agreement<1:
            return choice,agreement,quality
        a=self.state
        metric=np.array([self.m.metrics[np.asarray(g).tobytes()] for g in goals])
        risk,support=self.m.coverage.risk(metric)
        compare=np.array([u_for(g[0],a["ref"],*self.rails) for g in goals])
        separation=np.max(abs(compare-compare[i]),axis=1)
        possible=(agree==agreement)&(quality_all<=quality+SLACK)&(separation>=FIRST_DELTA)
        # Do not overrule a supported physical-reply prior with an unsupported candidate.
        if support[i]:
            possible &= support & (risk<=risk[i]+RISK_SLACK)
        candidates=np.r_[i,np.flatnonzero(possible)]
        self.ranks=getattr(self,"ranks",[])
        event=dict(t=a["t"],stock=int(choice),selected=int(choice),alternatives=len(candidates)-1,
                   stock_quality=float(quality),stock_robust=int(agreement))
        if len(candidates)>1:
            _,_,tr,_,_=self.m.trial([goals[j] for j in candidates],traces=True)
            grade=[self.cost(goals[j],trace) for j,trace in zip(candidates,tr,strict=True)]
            # Compare identical lengths. A candidate cannot look simple only
            # because its simulated contact ended its exposure early.
            scores=np.array([v if n==grade[0][1] else np.inf for v,n in grade])
            j=int(np.argmin(scores))
            k=int(candidates[j])
            event.update(candidate_costs=[float(z) if np.isfinite(z) else None for z in scores],
                         prior_candidate_ids=[int(rank[n]) for n in candidates],
                         cost_frames=[int(n) for _,n in grade])
            if j>0 and scores[0]-scores[j]>=FIT_GAIN:
                event.update(selected=int(rank[k]),first_delta=float(separation[k]),quality=float(quality_all[k]),
                             selected_first=compare[k].tolist(),stock_first=compare[i].tolist(),
                             nominal_risk_delta=float(risk[k]-risk[i]))
                self.ranks.append(event)
                return int(rank[k]),int(agree[k]),float(quality_all[k])
        self.ranks.append(event)
        return choice,agreement,quality


def paid_clock_groups(game):
    """Credit windows only from official legal counts and the live inward optical packet."""
    during=[];waiting=False
    for ev in game["events"]:
        if ev["kind"]=="legal_return":
            if ev["side"]==-1:
                waiting=True
            elif waiting:
                during.append(ev["time"])
                waiting=False
    if len(during)!=game["legal"]:
        raise ValueError("Unissued nominal label or unearned initial service")
    groups=[];last=0.
    for end in during:
        subset=[]
        for b,r in zip(game["optical_body"],game["instruction"],strict=True):
            x=b["x"];t=r["t"]
            if last<=t/60.<end and r["search_owned"] and r["age"]>=0 and x is not None and x[4]<-.9:
                subset.append(t)
        groups.append(subset)
        last=end
    return groups


def role(c,p,variant):
    a,(_,_,stride,lo,hi)=teacher.motor.WORLD[0]
    m=teacher.TEACHER
    controller=Distillability(m,comparable.Expanded("phased"),(stride,lo,hi))
    controller.ranks=[]
    robust=controller.robust if variant=="aligned" else controller.original_robust
    with patch.object(m,"step",controller.step),patch.object(m,"robust",robust):
        row=harness.role(c,p,False,float("inf"))
    if len(row["actions"])!=len(controller.log):
        raise ValueError("Teacher study recorder moved out of sync")
    row.update(teacher_variant=variant,instruction=controller.log,ties=controller.ranks)
    plays=paid_clock_groups(row)
    changed=[r for r in row["ties"] if r["selected"]!=r["stock"]]
    for r in changed:
        if not np.array_equal(row["actions"][r["t"]],r["selected_first"]):
            raise ValueError("Hypothetical aligned label was never actually issued")
    eligible={t for r in plays for t in r}
    issued=np.asarray(row["actions"])
    predicted=np.asarray([r["student_u"] for r in row["instruction"]])
    e=np.mean((issued[:, :5]-predicted[:, :5])**2,axis=1)
    paid_error=[float(np.sqrt(np.mean(e[seq]))) for seq in plays if seq]
    row.update(cue_changes=len(changed),paid_cue_changes=sum(r["t"] in eligible for r in changed),
               paid_receipt_rms=paid_error,paid_instruction_clocks=len(eligible),
               paid_instruction_groups=plays,study_plan=_hash(PLAN))
    return row


def check_initial(a,b):
    x,y = a["placements"]["delivered"],b["placements"]["delivered"]
    if bool(x)!=bool(y):
        raise ValueError("Opening delivery availability changed before first comparison")
    if x and arrival(a["events"],x[0])!=arrival(b["events"],y[0]):
        raise ValueError("Physically distinct opening comparison")
    diverge=next((i for i,(u,v) in enumerate(zip(a["actions"],b["actions"])) if u!=v),None)
    if diverge is not None:
        aa,bb = a["optical_body"][diverge],b["optical_body"][diverge]
        if any(aa[k]!=bb[k] for k in ("x","q","ref")):
            raise ValueError("The first teacher selection was not on the same actual arm")
    return diverge


def tape(c,name):
    return ROOT / f"practice-{c['id']}-{name}.json.gz"


def aggregate(p,count):
    rows=[]
    for c in p["practice"][:count]:
        a,b=[_read(tape(c,m)) for m in MODES]
        t=check_initial(a,b)
        rows.append(dict(id=c["id"],width=c["exposure"],legal=[a["legal"],b["legal"]],
                powered=[a["answered"],b["answered"]],changes=b["cue_changes"],
                paid_changes=b["paid_cue_changes"],paid_rate_rms=[a["paid_receipt_rms"],b["paid_receipt_rms"]],
                opened=[bool(a["offers"]),bool(b["offers"])],first_changed_tick=t,
                capped=[a["censor"],b["censor"]],cpu_s=[a["cpu_s"],b["cpu_s"]]))
    return dict(rows=rows,legal=[sum(r["legal"][j] for r in rows) for j in range(2)],
        powered=[sum(r["powered"][j] for r in rows) for j in range(2)],
        paid_choices=sum(r["paid_changes"] for r in rows),
        nominal_tie_swaps=sum(r["changes"] for r in rows),
        teaching_error=[median(z for r in rows for z in r["paid_rate_rms"][j])
                        if any(r["paid_rate_rms"][j] for r in rows) else None for j in range(2)])


def acquire(core):
    p=seal()
    teacher.worker([core],"teacher")
    src=teacher.seal()
    control=src["assessment"][1]
    sentinel=role(control,dict(ready=p["ready"],answered_cap=p["answered_cap"],
                  shots={str(control["id"]):src["shots"][str(control["id"])]}),"stock")
    if not sentinel["matches_independent_teacher_prefix"] or sentinel["answered"]!=harness.CAP:
        raise ValueError("Unchanged teacher did not reproduce")
    _write(ROOT/"teacher-sentinel.json",dict(id=control["id"],answered=sentinel["answered"],archive_exact=True))
    for n,c in enumerate(p["practice"]):
        for m in MODES:
            f=tape(c,m)
            if not f.exists():
                r=role(c,p,m)
                _write(f,r)
                print("actual",c["id"],m,r["legal"],r["answered"],
                      r["cue_changes"],r["paid_cue_changes"],r["censor"],flush=True)
        if n==1:
            out=aggregate(p,n+1)
            out["advance"]=bool(out["paid_choices"] and out["legal"][1]+2>=out["legal"][0])
            _write(ROOT/"commissioning.json",out)
            if not out["advance"]:
                print("closed at initial exact, actually paid comparison",flush=True)
                return
    out=aggregate(p,len(p["practice"]))
    out["advance"]=out["paid_choices"]>=4 and out["legal"][1]+3>=out["legal"][0]
    _write(ROOT/"acquisition.json",out)
    print({k:v for k,v in out.items() if k!="rows"},flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("seal","acquire"))
    p.add_argument("--core",type=int,default=3)
    a=p.parse_args()
    acquire(a.core) if a.mode=="acquire" else seal()
