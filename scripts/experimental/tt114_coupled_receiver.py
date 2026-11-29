"""Practice and compare two attained preparations on one unchanged canted arm."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt106_self_course as school
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

tt = school.tt
mpc = school.mpc
ROOT = Path("artifacts/tt114_coupled_receiver")
PLAN = ROOT / "protocol.json"
PRACTICE = ROOT / "practice.json.gz"
SCOUT = ROOT / "scout.json"
HELD = ROOT / "held.json.gz"
GAMES = ROOT / "games.json.gz"
ARCHIVE = school.PRACTICE
ARMS = ("ordinary", "folded")
SOURCE_IDS = {13760, 5910, 6388, 13250}
DOSE = 12
CAP = 8
EARLY = .86
HANDOFF = -.39
HORIZON = mpc.HORIZON
FOLD = -1.60
BEST = -.54
DT = school.DT
ZERO = school.ZERO
# These are fitted-state distance scales, not measurement truth.
RATE_SCALE = np.array([.30, .30, .30, .30, .30])
PREPARED_ELBOW = -1.49


def locked():
    ROOT.mkdir(parents=True, exist_ok=True)
    d = _read(school.PLAN)
    base = _read(tt.PLAN)
    reserve = set(d["excluded"]) | set(base["excluded"])
    reserve |= {r["id"] for r in d["train"] + d["held"]}
    reserve |= {r["id"] for k in ("learn", "assess", "hard_pool") for r in base[k]}
    # Same-offer evidence discussed in the earlier stance/fixed-prep studies.
    reserve |= {4322,8302,8519,14843,7812,3786,6411,11884,9550,15665,10544}
    sources = {
        Path("artifacts/tt106_self_course/pilot.protocol.json"): ("cards",),
        Path("artifacts/tt100_contact_curriculum/protocol.json"): ("practice", "assessment", "held"),
        Path("artifacts/tt109_checkpoint_efficiency/protocol.json"): ("practice", "assessment", "held"),
        Path("artifacts/tt111_fresh_continuation/protocol.json"): ("practice", "assessment", "held"),
        Path("artifacts/tt112_motor_utility/protocol.json"): ("practice", "assessment", "held"),
    }
    exclusions = {}
    for p, keys in sources.items():
        if p.exists():
            source = _read(p)
            ids = {r["id"] for k in keys for r in source.get(k, []) if isinstance(r, dict) and "id" in r}
            reserve |= ids
            if ids:
                exclusions[str(p)] = sorted(ids)
    # Reopening an existing roster cannot silently add or remove rival studies.
    if PLAN.exists():
        old = _read(PLAN)
        reserve = set(old["excluded"])
        exclusions = old["additional_exclusions"]
    shots = mpc.measured_launches(tt.FEEDS)
    pool = sorted({c["id"] for c in school.opening_candidates(shots)} - reserve)
    if len(pool) < DOSE + 8 + 34:
        raise ValueError("Not enough independent measured releases")
    rng = np.random.default_rng(114241719)
    cards = [
        dict(school.card(int(i), "full", j, int(rng.integers(1,2**30))), profile="reach",
             opening="random", reply_seed=int(rng.integers(1,2**30)))
        for j, i in enumerate(rng.permutation(pool)[:DOSE+8+42])
    ]
    donor = _read(ARCHIVE)
    anchors = []
    for r in donor["rows"]:
        for b in r["lessons"]:
            t = b["teacher"]
            if r["id"] not in SOURCE_IDS or not t or not t["answered"]:
                continue
            s = [v for v in t["dense"] if -.35 < v[0][1] < .0]
            if s:
                v = min(s, key=lambda w: abs(w[0][1]+.2))
                anchors.append(dict(id=r["id"], leg=b["leg"], q=v[1], qdot=v[2], previous_ref=v[3],
                                    optical=v[0], radius=t["contact"]["radial_m"], height=b["height"]))
    if len(anchors) != len(SOURCE_IDS) or max(a["q"][2] for a in anchors) >= -1.49:
        raise ValueError("The alternate drive must be anchored in distinct actually scored motion")
    d = dict(schema="one-canted-plant-two-coupled-receivers-1", launch=_hash(tt.FEEDS), body=_hash(tt.system.BUILD),
             archive=_hash(ARCHIVE), carry=_hash(tt.bank("practice")), anchors=anchors, excluded=sorted(reserve),
             additional_exclusions=exclusions, practice=cards[:DOSE], games=cards[DOSE:DOSE+8],
             scouts=cards[DOSE+8:], practice_cap=CAP, prepare_before_y=EARLY, capture_after_y=HANDOFF,
             prepare_elbow=FOLD, memory=dict(slots=2, capacity=96, warm_after=2, horizon_ticks=HORIZON),
             order="Alternate processing order each point. Identical acquisition roster, physical laws, initial carry, "
                   "teacher budget, pupil trajectory budget and two motor slots. Each individual course learns "
                   "what its own assigned preparation reaches; no outcome labels in release selection.",
             held_rule="Use first 6 independently scouted low wings/shoulders and 6 routine openings including "
                       "at least 2 wings. The class labels never enter the actor. Freeze both memories before held. "
                       "A held extra exact legally answered hard ball and no routine regression opens full games.")
    if not PLAN.exists():
        _write(PLAN, d)
    if _read(PLAN) != d:
        raise ValueError("Body, measured release deck or committed receiver design changed")
    return d, shots


class Replay:
    """Rebuild equally limited paid motion memories from the live journal."""

    def __init__(self, blocks=()):
        self.available = list(blocks)[-96:]
        if self.available:
            self.x = np.asarray([b["key"] for b in self.available])
            self.tree = cKDTree(self.x)

    def offer(self, x, q, qd, ref):
        if not self.available or x is None:
            return []
        key = school.cue(x,q,qd,ref)
        near, index = self.tree.query(key, min(45, len(self.available)))
        closest = {}
        for distance, j in zip(np.atleast_1d(near), np.atleast_1d(index), strict=True):
            if distance > 2.95:
                break
            r = self.available[int(j)]
            if r["id"] not in closest:
                closest[r["id"]] = (r, float(distance))
        if len(closest) < 2:
            return []
        chosen = []
        for r, distance in list(closest.values())[:2]:
            if distance > 2.62:
                break
            seq = np.array(r["path"])
            g = seq + np.maximum(0., 1.-np.arange(HORIZON)[:,None]/8.) * np.clip(
                ref - r["ref"], np.r_[-RATE_SCALE,0.], np.r_[RATE_SCALE,0.])
            chosen.append((g, r["id"], distance))
        return chosen

    def add(self, blocks):
        if blocks:
            self.__init__(self.available + list(blocks))


class Receiver(tt.mount.Registered):
    """Camera-clocked preparation, then fresh search using one receiver's memory."""

    def __init__(self, *a, preparation, memory, change_reward=False, **kw):
        super().__init__(*a, **kw)
        self.preparation, self.memory, self.change_reward = preparation, memory, change_reward
        prior = self.priors.priors

        def candidates(x, q, ref, limit):
            ordinary = prior(x,q,ref,limit)
            matched = self.memory.offer(x,q,self.qd,ref)[:min(2,limit)]
            if matched:
                self.live_paths = [(a,j) for a,j,_ in matched]
                self.proposed.append(dict(tick=self.now, cue_y=float(x[1]),
                                          release=[j for _,j,_ in matched],distance=[t for _,_,t in matched]))
            # Both memorized alternatives consume existing candidate slots.
            return ordinary[:limit-len(matched)] + [(a,True) for a,_,_ in matched]

        self.priors.priors = candidates

    def begin(self):
        super().begin()
        self.qd = np.zeros(6)
        self.q0 = None
        self.now = 0
        self.can_start = True
        self.in_leg = False
        self.prep = []
        self.proposed = []
        self.live_paths = []
        self.prep_clock = None
        self.last_x = None

    def search(self,tick,x,q,ref,base):
        n = len(self.proposed)
        self.live_paths = []
        ans = super().search(tick,x,q,ref,base)
        if len(self.proposed) > n and self.notes and self.notes[-1]["tick"] == tick:
            chosen = self.notes[-1].get("chosen")
            self.proposed[-1]["chosen_any"] = chosen
            self.proposed[-1]["selected"] = [] if self.best is None or self.tick != tick or not chosen else [
                origin for goal,origin in self.live_paths if np.array_equal(goal,self.best)]
        return ans

    def step(self,tick,eye,x,q,ref,base):
        self.now = tick
        self.qd = np.zeros(6) if self.q0 is None else (q-self.q0)/DT
        self.q0 = q.copy()
        if x is not None and x[4]>.9:
            self.can_start = True
            self.in_leg = False
            self.prep_clock = None
        if x is not None and x[4]<-.96:
            self.last_x = x.copy()
            if self.can_start and -.05<x[1]<EARLY:
                self.in_leg = True
                self.can_start = False
                self.prep_clock = tick
                # No receiver inherits an already leased command tape.
                self.best = None
            if self.in_leg:
                self.prep.append(dict(tick=tick,y=float(x[1]),q=q.tolist(),
                                      dq=self.qd.tolist(),ref=ref.tolist(),start=self.prep_clock))
        if self.preparation == "folded" and self.in_leg:
            u = self.last_x
            if u is not None and -.99 < u[1] < EARLY:
                base=base.copy()
                # Smoothly release the early motor goal towards the arrival
                # region. The strike plan must be generated anew from attained q.
                relax=float(np.clip((-.64-u[1])/.35,0.,1.))
                base[2] = (1.-relax)*min(FOLD,base[2]) + relax*base[2]
        desired=super().step(tick,eye,x,q,ref,base)
        if (self.preparation == "folded" and self.in_leg and self.last_x is not None
                and -.49 < self.last_x[1] < EARLY):
            # The common temporal readout can adjust a raw target by .16
            # radians. Keep the chosen elbow approach intact before the
            # first opportunity for a new independent strike plan.
            desired=desired.copy()
            desired[2]=min(FOLD,desired[2])
        return desired


def motion_windows(samples, start, controls, refs, stop, release, leg, stride, hi, lo):
    """Bind the optical/encoder window to exactly its issued motor reference."""
    cursor = 0
    result = []
    for x,q,qd,ref,u in samples:
        if not -.74 > x[1] > -1.57:
            continue
        for k in range(cursor, min(len(controls), len(refs)-1)):
            if (np.max(abs(refs[k]-ref))<2e-10 and np.max(abs(np.asarray(controls[k])-u))<2e-10
                    and np.max(abs(np.clip(np.asarray(ref)+stride*u,lo,hi)-refs[k+1]))<2e-10):
                break
        else:
            raise ValueError(f"Cannot align actual rated action at {release}/{leg}/{start}/{cursor}")
        cursor = k+1
        if 2 <= stop-(start+k) <= 22 and not k%3:
            goal = mpc.tail(refs[k+1:k+1+HORIZON], HORIZON)
            result.append(dict(key=school.cue(x,q,qd,ref).tolist(),ref=ref,path=goal.tolist(),
                               id=release,leg=leg,tick=start+k))
    return result


def credit(a, ready, row):
    added = []
    stride,lo,hi = tt.library.limits(a)
    whole = tt.library.references(row["actions"],ready,stride,lo,hi)
    for b in row["lessons"]:
        leg = b["leg"]
        target = b["target"]
        t = b["teacher"]
        if t:
            hit=t["offer"]["near_contact"]["step"]
            u=t["motion"]
            start=b["tick"]
            refs=tt.library.references(u,whole[start],stride,lo,hi)
            added.extend(motion_windows(t["dense"],start,u,refs,hit,row["id"],leg,stride,hi,lo))
        elif b["on_policy"]["landed"] and target["near_contact"]:
            hit=target["near_contact"]["step"]
            added.extend(motion_windows(b["on_policy"]["dense"],0,row["actions"],whole,hit,
                                        row["id"],leg,stride,hi,lo))
    return added


def point(a,cam,rig,ready,c,shot,raw,actor,capture=False,first_only=False):
    """One continuous native point, optionally collecting attained training states."""
    a.launch(shot,card=c)
    a.partner.reset(seed=c["seed"])
    a.sample_clearance(False)
    step,lo,hi = tt.library.limits(a)
    eye=mpc.Vision(rig,a.control_dt,raw=True)
    eye.eye=mpc.LearnedOptics(eye.eye,tt.COURSE.OPTIC)
    actor.begin()
    ref=ready.copy()
    prev=None
    attempted={}
    actions=[]
    readings=[]
    inbound=False
    memory=[]
    credited=0
    for tick in range(a.max_steps):
        q=a.joints.copy()
        qd=np.zeros(6) if prev is None else (q-prev)/DT
        x=mpc.observed(eye,tick,cam.capture() if tick%2==0 else None,q)
        if x is not None and x[4]<-.9 and x[1]<-.9:
            inbound=True
        if capture and x is not None and x[4]<-.96 and -.62<x[1]<HANDOFF:
            choice=school.first_choice(a)
            if choice:
                leg,z=choice
                if leg not in attempted and len(attempted)<4 and z.get("far_contact") and not z.get("near_bounce"):
                    attempted[leg]=dict(state=school.State(a),eye=deepcopy(eye),tick=tick,first=x.copy(),
                                        previous=None if prev is None else prev.copy(),prefix=actions.copy(),
                                        observed_y=float(x[1]))
        base=ready
        if x is not None and (x[4]<-.9 or (inbound and x[1]<.50)):
            g,conf=raw.get(x,q)
            if g is not None:
                base=ready+conf*(g-ready)
        desired=actor.step(tick,eye.eye,x,q,ref,base)
        u=np.clip((np.clip(desired,lo,hi)-ref)/step,-.8,.8).tolist()
        prior_ref=ref
        ref=np.clip(ref+step*u,lo,hi)
        if capture:
            readings.append(school.context(x,q,qd,prior_ref,u))
            memory.append((tick,x,q,prior_ref,ref))
        prev=q
        actions.append(u)
        _,_,done,cap,info=a.exchange(u,mpc.FAR_COMMAND)
        if capture and any(e["kind"]=="legal_return" and e["side"]==1 for e in info["events"]):
            score=school.audit(a.events,opening_side=1)["learner"]
            # Skip the measured launch. After an earned receive, expose its
            # physically observed suffix to the active learner on THIS point.
            if score>credited:
                credited=score
                hit=next((r["near_contact"]["step"] for r in reversed(a.point_placements()["delivered"])
                          if r["near_landed"] and r.get("near_contact")),None)
                candidate=[]
                if hit is not None:
                    for context in (s for s in memory[-54:] if 3<=hit-s[0]<=20 and not s[0]%3):
                        j,b,k,rr,_=context
                        if b is None or not -1.55 < b[1] < BEST:continue
                        qv=(k-memory[j-1][2])/DT if j else np.zeros(6)
                        refs=tt.library.references(actions[j:j+HORIZON],rr,step,lo,hi)[1:]
                        if len(refs):
                            candidate.append(dict(key=school.cue(b,k,qv,rr).tolist(),ref=rr.tolist(),
                                                  path=mpc.tail(refs,HORIZON).tolist(),id=c["id"],
                                                  leg=score-1,tick=j))
                if actor.change_reward:
                    actor.memory.add(candidate)
        if done or cap or (capture and a.legal_returns+a.rival_returns-1>=CAP):
            break
        if first_only:
            offers=a.point_placements()["delivered"]
            if len(offers)>1 and offers[1]["near_bounce"] and offers[0]["near_landed"]:
                break
    placements=a.point_placements()
    if any(k["draw"]!="random" or k["target"]!=list(tt.draw(c,i,"random",None)[0])
           for i,k in enumerate(placements["requested"])):
        raise ValueError("Changed the continuous ordinary opponent")
    return dict(actions=actions,events=a.events.copy(),placements=placements,score=school.audit(a.events,opening_side=1),
                terminal=a.events[-1]["kind"],preparation=actor.prep,proposed=actor.proposed,
                searches=actor.notes,launch=shot,id=c["id"]),readings,attempted


def teach(a,cam,guard,coach,c,r,raw,events):
    if not events:
        return []
    # One independently tried missed receive per point per receiver. Favor
    # the first final mistake, without looking at whether a coach solves it.
    lost=[i for i in sorted(events) if i<len(r["placements"]["delivered"])
          and not r["placements"]["delivered"][i]["near_landed"]]
    keep=lost[:1]
    found=[]
    if keep:
        with patch.object(school,"DENSITY",1):
            found=school.acquire(a,cam,guard,coach,c,r,raw,{i:events[i] for i in keep},amplify=True)
    for leg,e in sorted(events.items()):
        t = r["placements"]["delivered"][leg] if leg<len(r["placements"]["delivered"]) else None
        if t is None or not t.get("near_bounce") or leg in keep:
            continue
        hit=t.get("near_contact")
        last=min(len(raw),hit["step"] if hit else int(t["near_bounce"]["step"]+32))
        dense=[j for j in raw[e["tick"]:last] if j is not None]
        found.append(dict(leg=leg,tick=e["tick"],target=t,height=height(t),teacher=None,attempts=[],
                          on_policy=dict(landed=bool(t["near_landed"]),dense=dense)))
    return sorted(found,key=lambda b:b["leg"])


def height(o):
    ray=o.get("receive_line")
    return None if not ray else float(tt.optics.projected_height(ray))


def half_scan(a,shots,ready,deck):
    quota=Counter(hard=6,routine=6)
    chosen=[]
    seen=[]
    for c in deck:
        saved,prefix=tt.school.launch(a,c,shots[c["id"]],[],0,ready)
        r=None if saved is None else tt.school.trial(a,saved,c,prefix,0,[ZERO]*126)
        o={} if r is None else r["offer"]
        h=height(o)
        x=None if h is None else float(o["receive_line"]["xyz"][0])
        label=None
        if h is not None:
            if .922<=h<1.005 and abs(x)<=.39:label="hard"
            elif 1.047<=h<1.16 and abs(x)<=.41:label="routine"
        wing=bool(x is not None and (x>=.176 or x<=-.237))
        row=dict(card=c,height=h,x=x,wing=wing,kind=label,
                 offer={k:o.get(k) for k in ("far_contact","near_bounce")})
        seen.append(row)
        if label and quota[label]:
            if label=="routine" and not wing and sum(t["kind"]=="routine" and not t["wing"] for t in chosen)>=4:
                continue
            chosen.append(row)
            quota[label]-=1
        if not any(quota.values()):
            break
    return dict(protocol=_hash(PLAN),rows=seen,cases=chosen,remaining=dict(quota))


def matched_actual(r,case):
    o=r["placements"]["delivered"]
    return bool(o and all(case["offer"][k] and school.same_trace(o[0][k],case["offer"][k])
                          for k in ("far_contact","near_bounce")))


def first_score(r):
    d=r["placements"]["delivered"]
    return bool(d and d[0]["near_landed"] and len(d)>1 and d[1]["near_bounce"])


def first_legal(r):
    d=r["placements"]["delivered"]
    return bool(d and d[0]["near_landed"])


def attainment(row):
    p=row["preparation"]
    legs={}
    for r in p:
        legs.setdefault(r["start"],[]).append(r)
    def sustained(v):
        longest=run=0
        last=None
        for s in v:
            if HANDOFF<s["y"]<.08 and s["q"][2]<=PREPARED_ELBOW:
                run=run+1 if last==s["tick"]-1 else 1
                longest=max(run,longest)
                last=s["tick"]
        return longest
    return [dict(start=k,ticks=len(v),
                 last=v[-1]["tick"],
                 sustained=sustained(v),
                 region=[w for w in v if -.47 < w["y"] < -.14])
            for k,v in legs.items()]


def qualification(practice):
    paid={"hard":set(),"routine":set()}
    for row in practice["rows"]:
        r=row["results"]["folded"]
        reached=[w for w in attainment(r) if w["sustained"]>=6]
        for b in r["lessons"]:
            if not any(w["start"]<=b["tick"]<=w["last"] for w in reached):
                continue
            h=b["height"]
            band=None if h is None else "hard" if h<1.005 else "routine" if h>=1.047 else None
            if band and (b["teacher"] or b["on_policy"]["landed"]):
                paid[band].add(row["id"])
    return dict(paid={k:sorted(v) for k,v in paid.items()},ready=all(len(v)>=2 for v in paid.values()))


def gate(held):
    d=held["rows"]
    rescued=[r["id"] for r in d if r["kind"]=="hard" and r["exact"]
             and r["answered"]["folded"] and not r["legal"]["ordinary"]
             and not r["legal"]["cross"] and r["results"]["folded"]["cad"]["penetration_samples"]==0]
    loss=[r["id"] for r in d if r["kind"]=="routine" and (
          (r["answered"]["ordinary"] and not r["answered"]["folded"]) or
          (r["legal"]["ordinary"] and not r["legal"]["folded"]))]
    unqualified=[r["id"] for r in d if not r["exact"] or any(
        a["cad"]["penetration_samples"] for a in r["results"].values())]
    return dict(rescued=rescued,routine_lost=loss,unqualified=unqualified,
                ready=(len(d)==12 and bool(rescued) and not loss and not unqualified))


def run(stage,maximum):
    design,shots=locked()
    if stage=="plan":return
    m,ready,reg=tt.material()
    ready=np.asarray(ready)
    if stage=="scout":
        if SCOUT.exists():return
        with tt.school.enabled(),tt.system.installed(m["v"],m["mount"]),mpc.centered(ready):
            a=mpc.arena(width=64,height=48)
            try:
                r=half_scan(a,shots,ready,design["scouts"])
                _write(SCOUT,r)
                print("TT114 neutral scout",len(r["rows"]),r["remaining"],flush=True)
            finally:a.close()
        return
    dest={"practice":PRACTICE,"held":HELD,"games":GAMES}[stage]
    training=stage=="practice"
    case_data=design["practice"] if training else design["games"] if stage=="games" else _read(SCOUT)["cases"]
    if stage=="games" and not gate(_read(HELD))["ready"]:
        raise ValueError("No independently scored complementarity with routine coverage")
    if not training and len(_read(PRACTICE)["rows"])<DOSE:
        raise ValueError("Complete both equal-dose courses first")
    signature=dict(protocol=_hash(PLAN),stage=stage,trained=None if training else _hash(PRACTICE))
    out=_read(dest) if dest.exists() else dict(**signature,rows=[])
    if any(out[k]!=v for k,v in signature.items()):
        raise ValueError("Changed signed source or course checkpoint")
    prior=out if training else _read(PRACTICE)
    models={arm:Replay([b for row in prior["rows"] for b in row["results"][arm]["credit"]]) for arm in ARMS}
    if not training:
        q=qualification(prior)
        if not q["ready"]:
            raise ValueError(f"The alternate attained region has insufficient native both-band training rewards: {q}")
        n=min(len(m.available) for m in models.values())
        if not n:
            raise ValueError("No paid motor template support")
        models={arm:Replay(bank.available[-n:]) for arm,bank in models.items()}
        out["bank_windows_per_arm"]=n
    used={r["id"] for k in ("practice","games","scouts") for r in design[k]}
    with np.load(mpc.BANK) as data:
        raw=tt.mount.LocalField(mpc.DeepField(data,"local"),reg)
    rank=tt.SEASON.fresh.shot.Coverage(_read(tt.SEASON.fresh.RISK))
    with tt.school.enabled(),tt.system.installed(m["v"],m["mount"]),mpc.centered(ready):
        a=mpc.arena()
        cam,rig,*_=mpc.resources(a)
        cad=mpc.arena(width=64,height=48,detail="cad")
        guard=tt.school.physical.GripClearance(cad.model,stock=True)
        coach=school.Coach(a) if training else None
        try:
            for j,case in enumerate(case_data[len(out["rows"]):maximum],start=len(out["rows"])):
                c=case["card"] if stage=="held" else case
                results={}
                arms=ARMS if training or stage=="games" else ("ordinary","cross","folded")
                if training and j%2:arms=arms[::-1]
                for arm in arms:
                    prep="folded" if arm in ("folded","cross") else "ordinary"
                    memory=Replay(models["ordinary" if arm=="cross" else arm].available)
                    with patch.object(mpc,"Fragments",lambda b,e:tt.mount.Carried(
                            b,e,practice=[tt.COURSE.PRACTICE],held=used)):
                        actor=Receiver(mpc.BANK,raw,register=reg,variant="elastic",budget=28,coverage=rank,
                                       preparation=prep,memory=memory,change_reward=training)
                    try:
                        actor.priors.home=ready.copy()
                        school.restored(actor)
                        before=actor.priors.digest()
                        r,readings,entries=point(a,cam,rig,ready,c,shots[c["id"]],raw,actor,capture=training,
                                                  first_only=stage=="held")
                        if before!=actor.priors.digest():
                            raise ValueError("Updated the common frozen carry")
                        if training:
                            r["lessons"]=teach(a,cam,guard,coach,c,r,readings,entries)
                            r["credit"]=credit(a,ready,r)
                            models[arm].add(r["credit"])
                        else:
                            r["cad"]=cad_check(cad,guard,c,r)
                        results[arm]=r
                    finally:
                        actor.engine.twin.close()
                row=dict(id=c["id"],results=results)
                if stage=="held":
                    row.update(kind=case["kind"],height=case["height"],x=case["x"],
                               exact=all(matched_actual(r,case) for r in results.values()),
                               answered={k:first_score(r) for k,r in results.items()},
                               legal={k:first_legal(r) for k,r in results.items()})
                out["rows"].append(row)
                out["complete"]=len(out["rows"])==len(case_data)
                _write(dest,out)
                print("TT114",stage,j+1,c["id"],{
                    k:[r["score"]["learner"],len(r["proposed"]),len(r.get("credit",[])),
                       sum(s["sustained"]>=6 for s in attainment(r))]
                    for k,r in results.items()
                },flush=True)
        finally:
            cam.close()
            cad.close()
            a.close()
    if stage=="held":print(gate(out),flush=True)


def cad_check(a,guard,c,row):
    from .tt37_opponent_audit import guarded
    a.launch(row["launch"],card=c)
    a.partner.reset(seed=c["seed"])
    guarded(a,guard)
    start=a.data.time
    for u in row["actions"]:
        a.exchange(u,mpc.FAR_COMMAND)
    if digest_json(a.events)!=digest_json(row["events"]):
        raise ValueError("The issued command tape changed the actual physical events on CAD replay")
    clear=a.clearance_result()
    if clear["samples"]!=round((a.data.time-start)/a.model.opt.timestep):
        raise ValueError("CAD check skipped a native substep")
    a.sample_clearance(False)
    return clear


def report():
    d={}
    for p in (PRACTICE,HELD,GAMES):
        if not p.exists():
            continue
        v=_read(p)
        q={}
        elbow={}
        same_first=0
        for r in v["rows"]:
            deliveries=[s["placements"]["delivered"] for s in r["results"].values()]
            if all(deliveries):
                a=deliveries[0][0]
                same_first+=int(all(a.get(k) and all(school.same_trace(a[k],b[0][k]) for b in deliveries[1:])
                                    for k in ("far_contact","near_bounce")))
            for name,s in r["results"].items():
                arm=q.setdefault(name,Counter())
                arm["returns"]+=s["score"]["learner"]
                arm["paid_motion_windows"]+=len(s.get("credit",[]))
                arm["issued_searches"]+=sum(bool(x.get("selected")) for x in s["proposed"])
                arm["candidate_searches"]+=len(s["proposed"])
                motions=attainment(s)
                arm["observed_preparations"]+=len(motions)
                arm["distinct_receives"]+=sum(a["sustained"]>=6 for a in motions)
                for a in motions:
                    if a["region"]:
                        x=min(a["region"],key=lambda w:abs(w["y"]+.22))
                        elbow.setdefault(name,[]).append([x["q"][2],x["dq"][2],x["ref"][2]])
                for b in s.get("lessons",[]):
                    h=b["height"]
                    band="unmeasured" if h is None else "low" if h<1.005 else "routine" if h>=1.047 else "transition"
                    arm[band+"_available"]+=1
                    arm[band+"_teacher_paid"]+=int(bool(b["teacher"]))
                    arm[band+"_own_paid"]+=int(b["on_policy"]["landed"])
        d[p.name]=dict(points=len(v["rows"]),complete=v.get("complete",False),by_arm=q,
                       same_first=same_first,
                       median_elbow_encoder_rate_reference={a:np.median(x,axis=0).tolist()
                                                           for a,x in elbow.items()})
        if p==PRACTICE:d[p.name]["qualification"]=qualification(v)
        if p==HELD:d[p.name]["gate"]=gate(v)
    _write(ROOT/"summary.json",d)
    print(d,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("plan","practice","scout","held","games","report"))
    p.add_argument("--limit",type=int,default=240)
    s=p.parse_args()
    report() if s.stage=="report" else run(s.stage,s.limit)
