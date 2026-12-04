"""Learn direct completion feedback, then remove the already-actuating teacher sooner."""
from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt480_transition_actor as pupil, tt480_coach_fit as units
from . import tt476_teacher_capacity as source, tt462_streak_match as course
from . import tt478_short_footwork as far
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT = Path("artifacts/tt485_completion_fade")
PLAN = ROOT/"protocol.json"
BASE = pupil.ROOT/"initial.npz"
COACH = pupil.ROOT/"practice/0-0.json.gz"
TEACHERS = source.ROOT/"teacher"
SEED=4851203
DEPTH=-.91
ACQUISITION_CAP=420
ASSISTED_CAP=540
SOURCE_CODES=(1,8,9,10)
VALIDATE_CODES=(4,6)
WIDTHS=("compact","lateral")
ROLES={"assisted":("teacher","late","earlier"),"held":("entry","direct")}
SURFACES={"late":-1.11,"earlier":-.94,"direct":-.94}
MAX_RESIDUAL = .57


class Phase:
    """Causal optical phase, never a contact detector or scorer."""
    def __init__(self):
        self.epoch=-1
        self.age=0
        self.active=False
        self.depth=None
        self.blur=0

    def observe(self,x):
        if x is not None and x[4]>.9:
            self.active=False;self.age=0;self.depth=None;self.blur=0
        elif x is not None and x[4]<-.9:
            if not self.active:
                self.epoch+=1;self.active=True;self.age=0;self.depth=None
            self.depth=x[1];self.blur=0
        elif self.active:
            self.blur+=1
        if self.active:self.age+=1

    def near(self,level=DEPTH):
        return (self.active and 6<self.age<=70 and self.depth is not None
                and -1.92<self.depth<=level and self.blur<=5)


class State:
    """Short executed-action history represents the movement already underway."""
    def __init__(self,home):
        self.body=pupil.History(home)
        self.actions=deque(maxlen=3)
        self.phase=Phase()

    def observe(self,x,q,ref,u,stride):
        self.phase.observe(x)
        k,c,v=self.body.observe(x,q,ref,stride)
        a,b,d=list(self.actions)[::-1]+[np.zeros(5)]*(3-len(self.actions))
        anchor=.58*a+.42*u[:5]
        depth=0. if self.phase.depth is None else self.phase.depth
        f=np.r_[k,a/.8,(a-b)/.8,(b-d)/.8,u[:5]/.8,depth,
                min(self.phase.age,65)/36.,min(self.phase.blur,6)/5.]
        return f,anchor

    def issued(self,u):
        self.actions.append(np.asarray(u)[:5].copy())


def enroll():
    if PLAN.exists():
        return _read(PLAN)
    ROOT.mkdir(exist_ok=True)
    pool,raw=course.measured()
    _,_,seen,deny,limits,_=pool.reference.candidate_pool()
    files=set(source.motor.G.manifests(before=485))
    for d in ROOT.parent.glob("tt4[2345678][0-9]_*"):
        if d==ROOT:continue
        for pat in ("*plan.json","*protocol*.json","allocation.json","*starts.json","streak-*.json.gz"):
            files.update(d.glob(pat))
    for f in sorted(files):
        for z in source.motor.G.fresh.records(_read(f)):
            i=z.get("id",z.get("release"))
            if isinstance(i,int):deny.add(i)
            seen.update(z[k] for k in ("seed","reply_seed") if isinstance(z.get(k),int))
    def fp(i):
        return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    known={fp(i) for i in deny if i in raw};ids=[]
    rng=np.random.default_rng(SEED);all_ids=sorted(pool.eligible(raw,deny,limits));rng.shuffle(all_ids)
    for i in all_ids:
        f=fp(i)
        if f not in known:
            ids.append(i);known.add(f)
        if len(ids)==16:break
    if len(ids)!=16:
        raise ValueError("Insufficient disjoint native measured starts")
    def seed():
        while (n:=int(rng.integers(1,2**30))) in seen:pass
        seen.add(n);return n
    cards=[dict(pool.card(i,"full",j,seed()),opening="random",profile="reach",
                exposure=WIDTHS[j%2],reply_seed=seed()) for j,i in enumerate(ids)]
    files=[TEACHERS/f"{i:03d}.json.gz" for i in (*SOURCE_CODES,*VALIDATE_CODES)]
    pins=(Path(__file__),Path(pupil.__file__),Path(source.__file__),Path(far.__file__),BASE,COACH,
          source.PLAN,Path("artifacts/tt478_short_footwork/qualification-results.json"),
          source.motor.G.FEEDS,*files)
    q=dict(schema="TT485-receding-teacher-completion",train=cards[:4],assisted=cards[4:8],held=cards[8:],
           shots={str(i):pool.rotate(raw[i]) for i in ids},pins={str(f):_hash(f) for f in pins},seed=SEED,
           phase=dict(fixed_student_inbound_prefix=6,cut_depths=SURFACES,fit_y_max=-.83),
           training_ticks=ACQUISITION_CAP,assisted_ticks=ASSISTED_CAP,
           training_inputs=[str(COACH)]+[str(TEACHERS/f"{j:03d}.json.gz") for j in SOURCE_CODES],
           archived_diagnostics=[str(TEACHERS/f"{j:03d}.json.gz") for j in VALIDATE_CODES],
           protection="Frozen TT480 initial readout is the operational body controller in recovery and early approach. "
                     "Select it before scheduling new practice, not based on the separate TT480 course's later outcome.",
           learning="Fit one causal local completion readout to actual teacher commands conditional on recent executed "
                    "rates, public stereo and achieved body velocities. Physically hand over four close clocks to the "
                    "stage-one direct completion in each short new practice point, then let the teacher really regain "
                    "control and learn from its issued corrections on the resulting body. One fixed refit only; no "
                    "held readjustment, implicit solver, random new phase choice or motion template at execution.",
           assessment="Fixed short masked points compare first-six then teacher, late cut, and early cut on identical assigned "
                      "TT478 launches. Cap every arm equally; report censored separately from scored terminals. "
                      "On completely separate eight launches, compare frozen inherited pupil and final full-autonomous "
                      "pupil to the actual referee without constructing a near teacher or using expert labels. "
                      "Do not convert an assisted tally into an autonomous streak.")
    _write(PLAN,q);return q


def extract(tape,home,rails,cap=72):
    rows=tape["record"]["public_demonstration"]
    stride,lo,hi=rails
    entrant=pupil.Player(BASE)
    s=State(home)
    groups={}
    for i,o in enumerate(rows):
        if o["t"]!=i:
            raise ValueError("Teacher log is not actual issue-aligned time")
        x=None if o["x"] is None else np.asarray(o["x"])
        q,ref,u=(np.asarray(o[k]) for k in ("q","ref","u"))
        if o["u"]!=tape["record"]["actions"][i]:
            raise ValueError("A non-issued teacher aim entered the fitting archive")
        base=entrant.command(x,q,ref,stride,lo,hi)
        f,anchor=s.observe(x,q,ref,base,stride)
        if s.phase.near(-.83) and o.get("expert",True):
            groups.setdefault(s.phase.epoch,[]).append((f,anchor,u[:5]))
        s.issued(u)
    ids=list(groups)
    ids=[ids[int(i)] for i in np.unique(np.linspace(0,len(ids)-1,min(cap,len(ids))).round().astype(int))]
    if not ids:return None
    chunks=[g for i in ids if (g:=groups[i])]
    A,B,U=map(np.asarray,zip(*(x for g in chunks for x in g),strict=True))
    w=(.68+.65*np.mean(np.abs(U),axis=1))
    return A,B,U,w


def fitting(plan,rails,stage):
    dst=ROOT/f"completion-{stage}.npz"
    if dst.exists():
        return dst
    home=_read(source.PLAN)["ready"]
    packs=[]
    for file in plan["training_inputs"]:
        z=extract(_read(Path(file)),home,rails,56)
        if z is not None:packs.append(z)
    for c in plan["train"] if stage else []:
        z=extract(_read(ROOT/f"training-{c['id']}.json.gz"),home,rails)
        if z is not None:
            A,B,U,W=z;packs.append((A,B,U,W*3.0))
    X,B,U,W=map(np.concatenate,zip(*packs,strict=True))
    base=None
    if stage:
        with np.load(ROOT/"completion-0.npz") as f:
            base={k:f[k].copy() for k in ("center","scale","projection","offset")}
    fit=pupil.Readout.fit(X,U-B,288,SEED+19,weights=W,basis=base)
    np.savez_compressed(dst,**fit.model)
    checks=[]
    for file in plan["archived_diagnostics"]:
        x,b,u,_=extract(_read(Path(file)),home,rails,56)
        y=np.clip(b+np.clip(fit.predict(x),-MAX_RESIDUAL,MAX_RESIDUAL),-.8,.8)
        active=np.abs(u)>.30
        checks.append(dict(source=file,rows=len(x),axes=int(active.sum()),
            anchor_rms=float(np.sqrt(np.mean((b-u)**2))),completed_rms=float(np.sqrt(np.mean((y-u)**2))),
            anchor_wrong_sign=float(np.mean(np.sign(b[active])!=np.sign(u[active]))),
            completed_wrong_sign=float(np.mean(np.sign(y[active])!=np.sign(u[active])))))
    _write(ROOT/f"completion-{stage}.json",dict(protocol=_hash(PLAN),model=_hash(dst),rows=len(X),diagnostic=checks))
    print("TT485 readout",stage,len(X),checks,flush=True)
    return dst


def load(model):
    with np.load(model) as f:
        return pupil.Readout({k:f[k].copy() for k in ("center","scale","projection","offset","coef")})


def correct(model,k,anchor,ref,stride,lo,hi):
    v=np.r_[anchor+np.clip(model.predict(k)[0],-MAX_RESIDUAL,MAX_RESIDUAL),0.]
    return np.clip(v,np.maximum(-.8,(lo-ref)/stride),np.minimum(.8,(hi-ref)/stride))


def native(card,shot,model_path,mode):
    m=source.motor
    MP=source.MP
    a,res=m.WORLD[0];cam,rig,stride,lo,hi=res
    ready=np.asarray(_read(source.PLAN)["ready"])
    a.launch(shot,card=card);a.partner.reset(seed=card["seed"])
    eye=MP.Vision(rig,a.control_dt,raw=True)
    eye.eye=MP.LearnedOptics(eye.eye,source.G.COURSE.OPTIC)
    model=load(model_path) if model_path else None
    student=pupil.Player(BASE);ref=ready.copy();state=State(ready)
    teacher=source.TEACHER if mode in ("practice","teacher","late","earlier") else None
    if mode in ("practice","teacher","late","earlier") and teacher is None:
        raise ValueError("Assisted acquisition requires the actual teacher")
    if teacher is not None:
        teacher.begin();teacher.serial=source.SERIAL+card["index"]
    max_ticks=ACQUISITION_CAP if mode=="practice" else ASSISTED_CAP if teacher is not None else a.max_steps
    audit=[];samples=[];watch=False;seen_late=False;tranche=None;wave=-1;vis=False
    calls=0;started=process_time()
    search=teacher.search if teacher is not None else None
    def measured(*a,**k):
        nonlocal calls
        calls+=1
        return search(*a,**k)
    with patch.object(m.C.core,"draw",m.draw),far.enabled(audit):
        if teacher is not None:
            teacher.search=measured
        try:
            for t in range(max_ticks):
                q=a.joints.copy()
                x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
                u=student.command(x,q,ref,stride,lo,hi)
                features,anchor=state.observe(x,q,ref,u,stride)
                ph=state.phase
                if wave!=ph.epoch or not ph.active:
                    wave=ph.epoch;seen_late=False;tranche=None
                if ph.near(SURFACES.get(mode,-.98)):
                    seen_late=True
                if mode=="practice" and seen_late and tranche is None:
                    tranche=t
                probe=mode=="practice" and tranche is not None and t<tranche+4
                tail=(mode in ("late","earlier","direct") and seen_late and ph.near(SURFACES[mode])) or probe
                appointed=(teacher is not None and ph.active and 6<ph.age<=70 and
                           (mode=="teacher" or mode=="practice" and not probe
                            or mode in ("late","earlier") and not seen_late))
                if tail:
                    if model is None:raise ValueError("Missing fitted direct completion")
                    u=correct(model,features,anchor,ref,stride,lo,hi)
                if teacher is not None:
                    if appointed:
                        if not watch:
                            teacher.best=None;teacher.next=t
                        if x is not None and x[4]<-.9 and x[1]<-.90:
                            vis=True
                        base=ready.copy()
                        if x is not None and (x[4]<-.9 or vis and x[1]<.50):
                            aim,confidence=source.RAW.get(x,q)
                            if aim is not None:
                                base=ready+confidence*(aim-ready)
                        target=teacher.step(t,eye.eye,x,q,ref,base)
                        u=np.clip((np.clip(target,lo,hi)-ref)/stride,-.8,.8)
                    else:
                        teacher.engine.observe(t,eye.eye,q,ref.copy())
                    watch=appointed
                samples.append(dict(t=t,x=None if x is None else x.tolist(),q=q.tolist(),
                    ref=ref.tolist(),u=u.tolist(),expert=bool(appointed),completion=bool(tail),
                    phase_age=ph.age))
                state.issued(u)
                _,_,done,stopped,_=a.exchange(u,MP.FAR_COMMAND)
                ref=np.clip(ref+u*stride,lo,hi)
                if done or stopped:break
        finally:
            if teacher is not None:teacher.search=search
    e=a.events
    terminal=next((v for v in reversed(e) if v["kind"] in ("point","let","timeout")),None)
    if terminal is None and teacher is None:
        raise ValueError("Autonomous evaluation did not reach the unchanged native end")
    ledger=rally_outcomes(e)
    placement=a.point_placements()
    outcomes=[]
    for d,r in zip(placement["delivered"],ledger,strict=True):
        hit=d["near_contact"];idx=None
        if hit is not None:
            idx=max(0,min(len(samples)-1,int(np.ceil(hit["time"]/MP.DT-1e-9))-1))
        # A causal physical attribution, never the model's forecast or
        # solely the formal owner on the frame just after contact.
        contact_tail=bool(idx is not None and samples[idx]["completion"])
        teacher_before=sum(v["expert"] for v in samples[max(0,idx-5):idx+1]) if idx is not None else None
        outcomes.append(dict(**r,completion_at_contact=contact_tail,teacher_last_six=teacher_before,
                             near_contact_clock=idx))
    return dict(id=card["id"],card=card,shot=shot,mode=mode,plan_sha256=_hash(PLAN),
                summary=dict(legal=sum(r["legal"] for r in ledger),powered=sum(r["powered"] for r in ledger),
                    offers=len(ledger),opening=ledger[0]["reward"] if ledger else None,terminal=terminal,
                    experimentally_censored=terminal is None or terminal["kind"]=="timeout",
                    issued_ticks=len(samples),teacher_ticks=sum(v["expert"] for v in samples),
                    completion_ticks=sum(v["completion"] for v in samples),near_plan_calls=calls,
                    pupil_cpu_s=student.cpu,cpu_s=process_time()-started,
                    tail_legal=sum(r["legal"] and r["completion_at_contact"] and r["teacher_last_six"]==0 for r in outcomes),
                    tail_powered=sum(r["powered"] and r["completion_at_contact"] and r["teacher_last_six"]==0 for r in outcomes)),
                record=dict(actions=[s["u"] for s in samples],events=e,placements=placement,
                            public_demonstration=samples,motor_audit=a.motor_audit()),outcomes=outcomes)


def stage(name,core):
    p=enroll()
    if any(_hash(Path(f))!=h for f,h in p["pins"].items()):
        raise ValueError("Frozen teacher or policy input changed")
    coach=name in ("train","assisted")
    source.worker([core],"teacher" if coach else "direct")
    rails=source.motor.WORLD[0][1][2:]
    if not np.array_equal(rails[0],units.stride()):
        raise ValueError("Different executed action scale")
    if name=="train":
        model=fitting(p,rails,0)
        rows=[(c,"practice",model) for c in p["train"]]
    else:
        path=ROOT/"completion-1.npz"
        if not path.exists():
            raise ValueError("Need the fixed-dose trained completion before assessment")
        rows=[(c,role,path if role in SURFACES else None) for c in p[name] for role in ROLES[name]]
    for c,role,model in rows:
        f=ROOT/(f"training-{c['id']}.json.gz" if name=="train" else f"{name}-{c['id']}-{role}.json.gz")
        if f.exists():
            saved=_read(f)
            if saved["plan_sha256"]!=_hash(PLAN) or saved["card"]!=c:
                raise ValueError("The saved lesson is not the sealed assigned point")
            continue
        row=native(c,p["shots"][str(c["id"])],model,role)
        row["completion_model_sha256"]=_hash(model) if model else None
        _write(f,row)
        s=row["summary"]
        print("TT485",c["id"],role,s["legal"],s["powered"],s["offers"],"teach",s["teacher_ticks"],
              "tail",s["completion_ticks"],"owned calls",s["tail_legal"],"CPU",round(s["cpu_s"],2),flush=True)
    if name=="train":
        fitting(p,rails,1)


if __name__=="__main__":
    import os
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("seal","train","assisted","held"))
    p.add_argument("--core",type=int,default=1)
    a=p.parse_args();os.sched_setaffinity(0,{a.core})
    if a.mode=="seal":enroll()
    else:stage(a.mode,a.core)
