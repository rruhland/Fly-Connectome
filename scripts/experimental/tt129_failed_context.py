"""Change direct-joint search after real misses, using only public receiving context."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import ndtr, ndtri

from . import tt124_contact_curriculum as tt
from .tt120_native_continuation import ContinuePlayer
from .tt40_long_low import same_trace
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

mpc, opt, school, course, season = tt.mpc, tt.opt, tt.school, tt.course, tt.season
ROOT = Path("artifacts/tt129_failed_context")
PLAN, REPEAT, PRACTICE, RETEST = (ROOT / n for n in (
    "protocol.json", "repeats.json.gz", "practice.json.gz", "retention.json.gz"))
BASELINE = Path("artifacts/tt111_fresh_continuation/before-live.json.gz")
OLDER = Path("artifacts/tt111_fresh_continuation/live-48.json.gz")
CASES = ((BASELINE,6500),(BASELINE,7776),(OLDER,12968))
SEED = 12920261129
CAP = 6
ROUNDS = 3
RADIUS = .48
PRIMES = np.array([2,3,5,7,11,13,17,19,23,29,31,37,41])
ROTATION = np.sqrt(PRIMES)%1.


def seal():
    previous = _read(tt.PLAN)
    excluded = {r["id"] for r in [*previous["cases"], *previous["games"],
                                  *_read(tt.ROOT/"regulation.protocol.json")["cards"]]}
    rng = np.random.default_rng(SEED)
    roster = []
    for source,release in CASES:
        d = _read(source)
        i,c = next((i,c) for i,c in enumerate(d["cards"]) if c["id"]==release)
        r = d["rows"][i]
        first = r["placements"]["delivered"][0]
        if release in excluded or r["score"]["learner"] or not all(first.get(k) for k in ("far_contact","near_bounce","receive_line")):
            raise ValueError("Expected an independent archived reachable miss")
        home = np.asarray(tt.draw(c,0,"random",None)[0])
        samples = []
        for s in rng.integers(1,2**30,size=512):
            new = dict(c,seed=int(s))
            goal = np.asarray(tt.draw(new,0,"random",None)[0])
            off = goal-home
            if .018<abs(off[0])<.075 and abs(off[1])<.040 and abs(off[2])<.027 and abs(off[3])<.26:
                samples.append((float(np.linalg.norm(off/[.065,.05,.04,.4])), new))
        if not samples:
            raise ValueError("No prospective nearby opponent draw")
        near = min(samples,key=lambda q:q[0])[1]
        future = [int(s) for s in rng.integers(1,2**30,size=2+ROUNDS+2)]
        roster.append(dict(source=str(source),index=i,card=c,shot=r["shot"],ready=d["ready"],
                           archived_opening=first, future_seeds=future, nearby=near))
    schedule = [list(map(int,rng.permutation(len(roster)))) for _ in range(ROUNDS)]
    paths = {tt.CARRY, tt.CARRY_FIELDS, tt.PLAN, tt.ROOT/"regulation.protocol.json", mpc.BANK,
             course.PRACTICE, course.OPTIC, season.fresh.RISK} | {Path(v[0]) for v in CASES}
    result = dict(schema="tt129-real-scoreless-receiving-memory", inputs={str(p):_hash(p) for p in sorted(paths)},
         roster=roster, round_order=schedule, cap=CAP, radius=RADIUS,
         procedure="Three practice-only recorded misses, same measured release and same random first far aim in each repeated challenge, independent future replies. Repeat stock and shared fixed-regulation exposures twice. From the first fixed exposure, both diversity policies inherit the same public context/reward record. Then three interleaved blocks of one new point per context/condition. At most one extra regulation search on the first receiving opportunity and the same proposal width/votes for each profile. Reset only ordinary base motor bank between point starts, keeping online normal referee updates within each point and paid fragments for inspection. Fixed, advancing point-unconditioned, and advancing context-conditional strata select offsets from the identical direction orbit. Keep all assigned drills. Retest frozen across-point parameters on both repeat and a new physically drawn nearby arrival, with shuffled and blind controls, only if at least one context improves after a prior failure. Controlled drills are not full-course outcomes.")
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=result:
        raise ValueError("Changed fixed practice protocol")
    _write(PLAN,result)
    print("sealed",[r["card"]["id"] for r in roster],schedule,flush=True)


def preflight():
    plan = _read(PLAN)
    if any(_hash(Path(p)) != h for p,h in plan["inputs"].items()):
        raise ValueError("Prespecified drill source changed")
    return plan


def public_key(x,q,ref,bounced):
    # Extrapolate public p/v to a comparable inbound y without a future
    # bounce oracle. Keep vertical velocity/phase as separate coordinates.
    phase = float(np.clip((-1.12-x[1])/x[4],0.,.18))
    dynamics = np.r_[x[0]+phase*x[3],x[2]+phase*x[5]-4.905*phase**2,
                     x[3:6],x[1]] / [.055,.040,.37,.5,.44,.24]
    return np.r_[dynamics,q[:5]/.32,(ref-q)[:5]/.16, float(bounced)*2.]


class Orbit:
    """Cranley/Kronecker shifts of a common Gaussian proposal cloud."""
    def __init__(self,tick,ordinal):
        self.random = np.random.default_rng([tt.SALT,int(tick)+1000])
        self.ordinal = int(ordinal)

    def normal(self, *, size):
        z = self.random.normal(size=size)
        if not self.ordinal:
            return z
        u = (ndtr(z) + ((self.ordinal*ROTATION)%1.))%1.
        return ndtri(np.clip(u,1e-7,1-1e-7))


class Book:
    def __init__(self,rows=()):
        self.rows = list(rows)

    def near(self,key):
        return [r for r in self.rows if np.sqrt(np.mean((np.asarray(r["key"])-key)**2)) <= RADIUS]

    def choose(self,key,kind,exposure):
        if kind in ("stock","fixed"):
            return 0
        if kind in ("blind","frozen-blind"):
            return exposure
        relevant = self.near(key)
        # Keep a genuinely scored setting with positive empirical balance.
        win, lose = Counter(), Counter()
        for r in relevant:
            if r["success"] and r["issued"]:
                win[r["ordinal"]] += 1
            elif not r["success"]:
                lose[r["ordinal"]] += 1
        earned = [k for k in win if win[k]>lose[k]]
        if earned:
            return min(earned,key=lambda k:(-(win[k]-lose[k]),k))
        if kind != "memory":
            return 0
        n=0
        while n in lose:
            n+=1
        return n


class Credit(tt.fork.Carried):
    on_pay = None

    def keep(self,tape,leg):
        n = super().keep(tape,leg)
        if self.on_pay is not None:
            self.on_pay()
        return n


class Actor(ContinuePlayer):
    def __init__(self,*args,population,kind,book,**kw):
        super().__init__(*args,**kw)
        self.population, self.kind, self.book = population,kind,book
        self.exposure=0
        self.capture=None
        self.reopen=None
        self.priors.on_pay=self.pay

    def begin(self):
        super().begin()
        self.exposure+=1
        self.first_paid=False
        self.window=None
        self.earned=None
        self.lost=None
        self.first_confident=None
        self.early_ticks=0

    def trial(self,goals,*,long=False,traces=False):
        result = super().trial(goals,long=long,traces=traces)
        if self.capture is not None and not long:
            for ix in np.argsort(result[0],kind="stable")[:3]:
                goal=mpc.tail(np.asarray(goals[ix]),opt.H)
                self.capture[goal.tobytes()]=(float(result[0][ix]),goal)
        return result

    def search(self,tick,x,q,ref,base):
        likely = self.kind!="stock" and self.window is None and not self.first_paid and -1.13<x[1]<-.53 and x[4]<-1.
        early = not self.first_paid and -1.18<x[1]<-.485 and x[4]<-1.
        if self.reopen is not None:
            likely = early and self.window is None
        self.capture={} if likely else None
        try:
            super().search(tick,x,q,ref,base)
        finally:
            found,self.capture=self.capture,None
        if not self.notes or self.notes[-1]["tick"]!=tick:
            return
        previous=self.notes[-1]
        key=public_key(x,q,ref,self.engine.bounced) if early else None
        if early and previous.get("robust") and self.first_confident is None:
            self.first_confident=dict(tick=tick,key=key.tolist(),selected=previous["chosen"],votes=previous["robust"])
        if early:
            self.early_ticks+=1
        if not likely:
            return
        if self.reopen is None:
            if previous.get("robust",0):return
            ordinal=self.book.choose(key,self.kind,self.exposure)
        else:
            if self.kind=="reopen-local":
                if not previous.get("robust") or not self.reopen.had_prediction_error(key):return
            else:
                if self.early_ticks!=self.reopen.arbitrary:return
            ordinal=self.reopen.ordinal
        if not self.engine.sync():return
        ranked=sorted(found.values(),key=lambda r:r[0])[:5]
        roots=opt.stock_anchors(self.raw,self.engine,self.priors.home,x,q,ref,base,[q0-ref for _,q0 in ranked])
        seed_tick=tick if self.reopen is None else 0  # common proposal cloud across gate times
        action,_,note=self.population.search(self.engine,self.geometry,roots,ref,Orbit(seed_tick,ordinal),"regulation")
        self.window=dict(tick=tick,key=key.tolist(),ordinal=ordinal,neighbors=len(self.book.near(key)),issued=action is not None,
                         protected_votes=previous.get("robust",0),search=note)
        if action is not None:
            self.best=school.atlas.reference_path(ref,action,self.population.stride,self.population.lo,self.population.hi)[1:]
            self.tick=tick
            self.lease=mpc.LEASE+3

    def pay(self):
        if not self.first_paid and self.window is not None:
            self.earned={k:self.window[k] for k in ("key","ordinal","issued")}|dict(success=True)
        self.first_paid=True

    def missed(self,tape):
        if not self.first_paid and self.window is not None:
            self.lost={k:self.window[k] for k in ("key","ordinal","issued")}|dict(success=False)


class Course:
    def __init__(self,p):
        self.ready=np.asarray(p["roster"][0]["ready"])
        if any(r["ready"]!=p["roster"][0]["ready"] for r in p["roster"]):
            raise ValueError("Mismatch in nominal body")
        self.arena=mpc.arena()
        self.camera,self.rig,*self.limits=mpc.resources(self.arena)
        self.rank=season.fresh.shot.Coverage(_read(season.fresh.RISK))
        with np.load(mpc.BANK) as f:
            self.raw=mpc.DeepField(f,"local")
        self.excluded={r["card"]["id"] for r in p["roster"]}
        self.actors={}

    def play(self,base,mode,book,card,exposure=0,reopen=None):
        if mode not in self.actors:
            stride,lo,hi=self.limits
            with patch.object(mpc,"Fragments",lambda b,e:Credit(b,e,practice=[course.PRACTICE],held=self.excluded)):
                self.actors[mode]=Actor(mpc.BANK,self.raw,coverage=self.rank,variant="elastic",budget=28,
                                        population=tt.Population(opt.MotorPrior(),lo,hi,stride),kind=mode,book=book)
        actor=self.actors[mode]
        actor.book=book
        actor.reopen=reopen
        actor.exposure=exposure
        tt.resume(actor,tt.CARRY)
        r=mpc.play(self.arena,self.camera,self.rig,*self.limits,self.ready,card,base["shot"],self.raw,
                   actor,course.OPTIC,"live",CAP)
        r["exploration"]=actor.window
        r["outcome"]=actor.earned or actor.lost
        r["first_confident_public_prediction"]=actor.first_confident
        r["earned_fragments"]=[dict(key=s.tolist(),goals=g.tolist(),tag=list(t))
            for s,g,t in actor.priors.online if t[0]=="live" and t[1]==actor.serial]
        arr=r["placements"]["delivered"]
        r["first_pay"]=bool(arr and arr[0]["near_landed"])
        if bool(r["score"]["learner"])!=r["first_pay"]:
            raise ValueError("First own reward did not match first regulation offer")
        if not r["first_pay"] and r["memory"]["before"]!=r["memory"]["after"]:
            raise ValueError("Scoreless point wrote motor rewards")
        if r["outcome"] and r["outcome"]["success"]!=r["first_pay"]:
            raise ValueError("Actor public feedback differs from referee")
        for j,a in enumerate(r["placements"]["requested"]):
            if a["target"]!=list(tt.draw(card,j,"random",None)[0]):
                raise ValueError("Independent opponent draw changed")
        return r

    def close(self):
        for a in self.actors.values():
            a.close()
        self.camera.renderer._gl_context.make_current()
        self.camera.close()
        self.arena.close()


def incoming(a,b):
    x,y=(t["placements"]["delivered"] for t in (a,b))
    return bool(x and y and all(x[0].get(k) and y[0].get(k) and same_trace(x[0][k],y[0][k])
                               for k in ("far_contact","near_bounce")))


def stored(path):
    d=_read(path) if path.exists() else dict(protocol=_hash(PLAN),rows=[],complete=False)
    if d["protocol"]!=_hash(PLAN):
        raise ValueError("Wrong fixed experiment")
    return d


def log(index,mode,r):
    n=r["exploration"] or {}
    print(index,mode,"legal-first",r["first_pay"],"total",r["score"]["learner"],"window",n.get("tick"),
          "proposal",n.get("ordinal"),"issued",n.get("issued"),"cpu",round(r["runtime_cpu_s"],2),flush=True)


def repeat():
    p=preflight()
    d=stored(REPEAT)
    with school.enabled(),mpc.centered(p["roster"][0]["ready"]):
        runner=Course(p)
        try:
            for i,r in enumerate(p["roster"]):
                if i>=len(d["rows"]):d["rows"].append(dict(id=r["card"]["id"],arms={}))
                z=d["rows"][i]
                for mode in ("stock","fixed"):
                    arms=z["arms"].setdefault(mode,[])
                    for j in range(len(arms),2):
                        card=dict(r["card"],reply_seed=r["future_seeds"][j])
                        receipt=runner.play(r,mode,Book(),card)
                        arms.append(receipt)
                        _write(REPEAT,d)
                        log(z["id"],mode,receipt)
                    z.setdefault("paired",{})[mode]=dict(same_first=incoming(*arms),same_commands=arms[0]["actions"]==arms[1]["actions"],
                        same_events=digest_json(arms[0]["events"])==digest_json(arms[1]["events"]))
            d["complete"]=True
            _write(REPEAT,d)
        finally:
            runner.close()


def practice():
    p=preflight()
    base=stored(REPEAT)
    if not base["complete"]:raise ValueError("Need complete repeated-opening control")
    d=stored(PRACTICE)
    common=[r["arms"]["fixed"][0]["outcome"] for r in base["rows"] if r["arms"]["fixed"][0]["outcome"] is not None]
    books={m:Book(common) for m in ("blind","memory")}
    for old in d["rows"]:
        for m,v in old["arms"].items():
            if v["outcome"] is not None:books[m].rows.append(v["outcome"])
    with school.enabled(),mpc.centered(p["roster"][0]["ready"]):
        runner=Course(p)
        try:
            for j,indices in enumerate(p["round_order"]):
                for k,i in enumerate(indices):
                    r=p["roster"][i]
                    slot=j*len(indices)+k
                    if slot>=len(d["rows"]):d["rows"].append(dict(id=r["card"]["id"],case=i,round=j,arms={}))
                    z=d["rows"][slot]
                    modes=("blind","memory") if slot%2==0 else ("memory","blind")
                    for mode in modes:
                        if mode in z["arms"]:continue
                        card=dict(r["card"],reply_seed=r["future_seeds"][j+2])
                        receipt=runner.play(r,mode,books[mode],card,slot)
                        if not incoming(base["rows"][i]["arms"]["fixed"][0],receipt):
                            raise ValueError("Changed repeated physical opening")
                        z["arms"][mode]=receipt
                        if receipt["outcome"] is not None:books[mode].rows.append(receipt["outcome"])
                        d["books"]={k:book.rows for k,book in books.items()}
                        _write(PRACTICE,d)
                        log(z["id"],mode,receipt)
            d["complete"]=True
            _write(PRACTICE,d)
        finally:
            runner.close()


def retest():
    p=preflight(); base=stored(REPEAT); d=stored(PRACTICE)
    if not d["complete"]:raise ValueError("Frozen retest requires completed practice")
    learned=[r["arms"]["memory"] for r in d["rows"] if not base["rows"][r["case"]]["arms"]["fixed"][0]["first_pay"]]
    if not any(r["outcome"] and r["outcome"]["success"] and r["outcome"]["issued"] for r in learned):
        print("No earned rescue after a common failed attempt. No transfer run.",flush=True)
        return
    anchors=[r["arms"]["fixed"][0]["outcome"] for r in base["rows"] if r["arms"]["fixed"][0]["outcome"]]
    keys=np.array([r["key"] for r in anchors]); all_records=d["books"]["memory"]
    moved=[]
    if len(keys)>=2:
        for r in all_records:
            j=int(np.argmin(np.linalg.norm(keys-np.asarray(r["key"]),axis=1)))
            moved.append(dict(r,key=(np.asarray(r["key"])-keys[j]+keys[(j+1)%len(keys)]).tolist()))
    books={"frozen":Book(all_records),"shuffled":Book(moved),"frozen-blind":Book()}
    out=stored(RETEST)
    out["shuffle_anchor_count"]=len(keys)
    with school.enabled(),mpc.centered(p["roster"][0]["ready"]):
        runner=Course(p)
        try:
            for i,r in enumerate(p["roster"]):
                for h,kind in enumerate(("repeat","nearby")):
                    ix=2*i+h
                    if ix>=len(out["rows"]):out["rows"].append(dict(id=r["card"]["id"],kind=kind,arms={}))
                    z=out["rows"][ix]
                    deck=list(books) if ix%2==0 else list(reversed(books))
                    card=dict(r["card"] if h==0 else r["nearby"],reply_seed=r["future_seeds"][2+ROUNDS+h])
                    for mode in deck:
                        if mode in z["arms"]:continue
                        result=runner.play(r,mode,books[mode],card,9+ix)
                        z["arms"][mode]=result
                        _write(RETEST,out)
                        log(z["id"],mode+"-"+kind,result)
                    z["matched_first"]=all(incoming(z["arms"]["frozen"],z["arms"][m]) for m in books)
            out["complete"]=True
            _write(RETEST,out)
        finally:
            runner.close()


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("seal","repeat","practice","retest"))
    globals()[a.parse_args().mode]()
