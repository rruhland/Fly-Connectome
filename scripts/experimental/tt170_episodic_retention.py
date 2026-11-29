"""Audit the exact lifetime of a real motor lesson and test bounded recall at natural eviction."""
import argparse
from collections import Counter, deque
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt153_memory_factorial as factor, tt158_continue_short_practice as warm
from .tt111_course_report import paired_delta, summarize, validate
from .tt125_first_three import previous_states

ROOT = Path("artifacts/tt170_episodic_retention")
PLAN = ROOT / "protocol.json"
AUDIT = ROOT / "lifetime.json"
ARMS = ("ordinary", "practice", "older")
N, WIDTH, CAPACITY = 8, 29, 768
_read, _write, _hash = factor._read, factor._write, factor._hash
course, mpc = factor.course, factor.mpc


def snapshot(n):
    return warm.lesson.POST if n==0 else warm.ROOT / f"live-{n:02d}.json.gz"


def serial(path):
    with np.load(factor.weights(path)) as f:
        return int(f["serial"])


def lineage():
    d=_read(warm.OUT)
    if len(d["rows"])!=48 or d["cards"]!=_read(warm.PLAN)["practice"]:
        raise ValueError("The whole actual warm course is required")
    controls=_read(warm.stream.ROOT/"teacher.json.gz")
    old, _, _, lesson, _, s0=factor.split()
    # The explicitly assigned practice session had exactly one actual physical point.
    practice=_read(warm.stream.ROOT/"assessment.json.gz")
    scored=practice["rows"][0]
    roster=_read(warm.lesson.POST)["cards"]
    if practice["cards"][:len(roster)]!=roster or len(roster)!=1 or not 0<scored["score"]["learner"]<=8:
        raise ValueError("Expected the first eligible short, rewarded episode of an explicit practice session")
    if scored["planner"]["credited_fragments"]!=len(lesson) or len(lesson)!=WIDTH:
        raise ValueError("The archived episode is not the exact paid lesson")
    if controls["cards"]!=d["cards"]:
        raise ValueError("Wrong warm comparison")
    life=[]; events=[]; snapshots=[]; first_dead=None; common=None
    last_counts=WIDTH; total=0
    for first in range(0,48,12):
        before,after=snapshot(first),snapshot(first+12)
        a,b=factor.load_rows(before),factor.load_rows(after)
        if serial(before)!=s0+first or serial(after)!=s0+first+12:
            raise ValueError("Point-boundary serial changed")
        chunk=d["rows"][first:first+12]
        counts=sum(r["planner"].get("credited_fragments",0) for r in chunk)
        tail=b[-counts:]
        prefix=list(previous_states(a,b,chunk,s0+first))
        cursor=0
        for j,(row,init) in enumerate(zip(chunk,prefix,strict=True)):
            i=first+j
            card=d["cards"][i]; s=validate(card,row)
            n=row["planner"].get("credited_fragments",0)
            gained=tail[cursor:cursor+n]; cursor+=n
            update=Counter(tag[2] for _,_,tag in gained)
            score_events=[h for h in row["events"] if h["kind"]=="legal_return" and h["side"]==1][1:]
            if len(score_events)!=s["learner"] or any(k<1 or k>s["learner"] for k in update):
                raise ValueError("A memory entry cannot be attributed to the recorded own reward")
            bank=deque(init,maxlen=CAPACITY)
            at=0
            for k,p in enumerate(score_events,1):
                newly=gained[at:at+update[k]]
                if any(t!=("live",s0+i+1,k) for _,_,t in newly):
                    raise ValueError("Order of actual recorded credit must be chronological")
                bank.extend(newly); at+=len(newly); total+=len(newly)
                left=max(0,min(WIDTH,CAPACITY-total))
                evicted=last_counts-left
                if evicted:
                    tick=p["step"]-1
                    states=lambda seq:[dict(sha=factor.signature(x),tag=repr(t),motion=factor.signature(g)) for x,g,t in seq]
                    events.append(dict(index=i+1, card=card, own_reward=k, tick=tick, pulse=p,
                        newly_paid=len(newly), lesson_before=last_counts, lesson_after=left,
                        disappeared=states(lesson[WIDTH-last_counts:WIDTH-left]),
                        signed_actual_controls=row["actions"][max(0,tick-5):tick+7],
                        actual_searches=[e for e in row["searches"] if tick-6<=e["tick"]<=tick+12]))
                last_counts=left
            exact=[r for r in bank if r[2][:2]==("live",s0)]
            assert len(exact)==last_counts
            if exact and not all(factor.identical(x,y) for x,y in zip(exact,lesson[-len(exact):],strict=True)):
                raise ValueError("Surviving exact sensorimotor rows do not have FIFO membership")
            if factor.bank_state(bank,s0+i+1).priors.digest()!=row["memory"]["after"]:
                raise ValueError("Memory digest changed")
            if first_dead is None and not exact:
                first_dead=i+1
                common=list(bank)
            reference=controls["rows"][i]
            change=factor.first_change(reference,row)
            life.append(dict(index=i+1,id=card["id"], lesson_before=len([r for r in init if r[2][:2]==("live",s0)]),
                  lesson_after=last_counts, appended=n, cumulative_appended=total, own=s["learner"],opponent=s["opponent"],
                  ordinary_own=reference["score"]["learner"], ordinary_opponent=reference["score"]["opponent"],
                  first_control_change_vs_no_lesson=change, after_digest=row["memory"]["after"]))
        snapshots.append(dict(end=first+12, appends=counts, lesson=last_counts, weight_sha256=_hash(factor.weights(after))))
    if first_dead is None:
        return life,events,snapshots,None,None,lesson,old
    return life,events,snapshots,first_dead,common,lesson,old


def audit():
    life,events,blocks,dead,_,_,_=lineage()
    ROOT.mkdir(exist_ok=True)
    sources=[warm.PLAN,warm.OUT,warm.stream.ROOT/"teacher.json.gz",*[snapshot(x) for x in (0,12,24,36,48)]]
    sources.extend(factor.weights(snapshot(x)) for x in (0,12,24,36,48))
    strata=[]
    for name,sub in (("weeks_1_12",life[:12]),("weeks_13_24",life[12:24]),
                     ("eviction_games", [v for v in life if v["lesson_before"]>v["lesson_after"]]),
                     ("games_after_full_eviction",[v for v in life if not v["lesson_before"]])):
        strata.append(dict(label=name,games=len(sub),own=sum(x["own"] for x in sub),far=sum(x["opponent"] for x in sub),
            ordinary_own=sum(x["ordinary_own"] for x in sub), ordinary_far=sum(x["ordinary_opponent"] for x in sub)))
    _write(AUDIT,dict(source_sha256={str(x):_hash(x) for x in sources}, first_absent_point_boundary=dead,
            rows=life,blocks=blocks,displacement_pulses=events, strata=strata,
            caveat="Archived paid pulses and exact chronology identify the sensorimotor entries lost. Adjacent recorded commands are not a causal effect of forgetting. No reset or off-trajectory data entered the live player."))
    print("lesson debut and disappearance",dead,"eviction pulses",[(e["index"],e["own_reward"],e["tick"],e["lesson_after"]) for e in events],flush=True)


def archive_control(old):
    # Most recent complete older game with closest paid stroke-group count and row count.
    # Never ranks by its performance on an evaluation release or by novelty.
    groups={}
    for row in old:
        if row[2][0]=="live":
            groups.setdefault(row[2][1],[]).append(row)
    valid={k:g for k,g in groups.items() if len(g)>=WIDTH and g[0][2][2]==1}
    if not valid:
        raise ValueError("No older complete equal-size archive")
    key=min(valid,key=lambda k:(abs(len({r[2] for r in valid[k]})-7),abs(len(valid[k])-WIDTH),-k))
    return valid[key][-WIDTH:]


def fresh_cards(feeds):
    from . import tt168_sustained_adaptation as other

    # Use the already documented training exclusions, then leave the full
    # TT168 future roster and this lesson's live/fixed assessments untouched.
    prior=_read(other.PLAN)
    excludes=set(prior["exclusions"])
    for fp,keys in ((other.PLAN,("practice","assessment")),(warm.PLAN,("practice",)),
                   (warm.stream.PLAN,("practice","assessment")),(warm.lesson.PLAN,("fresh","known")),
                   (warm.lesson.POST,("cards",)),(factor.ROOT/"fresh-protocol.json",("practice",))):
        data=_read(fp)
        for k in keys:
            excludes.update(c["id"] for c in data[k])
    launches=mpc.measured_launches(feeds)
    candidate=warm.stream.learner.trial.opening_candidates(launches)
    def fp(s):
        return tuple(v for k,v in sorted(s.items()) if k!="id")
    prior_fingerprints={fp(launches[x]) for x in excludes if x in launches}
    pool={fp(s):s["id"] for s in sorted(candidate,key=lambda s:s["id"]) if s["id"] not in excludes and fp(s) not in prior_fingerprints}
    if len(pool)<N:
        raise ValueError("Too few physically distinct new starts")
    rng=np.random.default_rng(170340817)
    return [dict(warm.stream.learner.trial.card(int(x),"full",i,int(rng.integers(2**30))),
                 profile="reach",opening="random",reply_seed=int(rng.integers(2**30)))
            for i,x in enumerate(rng.choice(sorted(pool.values()),N,replace=False))],excludes,len(pool)


def seal(feeds):
    audit()
    life,events,blocks,dead,common,lesson,old=lineage()
    if dead is None:
        raise ValueError("No actual forgetting, so no new play")
    cards,excluded,available=fresh_cards(feeds)
    groups={"ordinary":common,"practice":lesson+common[WIDTH:],"older":archive_control(old)+common[WIDTH:]}
    point_serial=serial(snapshot(0))+dead
    variants={}
    for name,rows in groups.items():
        if len(rows)!=CAPACITY:
            raise ValueError("All actual arms must retain exactly 768 active slots")
        if not all(factor.identical(x,y) for x,y in zip(rows[WIDTH:],common[WIDTH:],strict=True)):
            raise ValueError("Recent causal experience differs")
        bank=factor.bank_state(rows,point_serial)
        path=ROOT/f"{name}-initial.json"
        weights=course.save(bank,factor.weights(path))
        data=dict(cards=_read(warm.PLAN)["practice"][:dead],rows=[dict(memory=dict(after=bank.priors.digest()))],
                  checkpoint_sha256=weights,serial=point_serial,
                  recall_slots=0 if name=="ordinary" else WIDTH)
        _write(path,data)
        variants[name]=dict(manifest=_hash(path),weights=weights,tags=[] if name=="ordinary" else [repr(r[2]) for r in rows[:WIDTH]])
    spec=dict(schema="tt170-bounded-conditional-episodic-recall-1", practice=cards,audit=_hash(AUDIT),
              feeds=_hash(feeds), exclusions=sorted(excluded),eligible=available,boundary=dead,serial=point_serial,
              arms=variants, rule="All learning is ordinary on a shared archived physical warm prefix; tagged practice is initially active immediately, not installed later. After a designated practice session acquires its first nonempty genuinely rewarded short episode, remember up to 29 of its observed motor rows without issuing anything separately. At the first completed normal point when these rows have all naturally left the FIFO, allow recall by replacing the oldest 29 active slots (3.78%) with the tagged experience in the practice arm or an equal older salience-blind cohort in the older arm. Keep 739 newest slots for continued paid learning, and preserve all 768 recent slots in the ordinary arm. Retrieval, budgets, command saturation and camera-only public inputs are unchanged. Compare all eight disjoint releases against continuous native reactive TT37, no per-release admission, fixed launch/goal law, no resets inside points. This named lesson motivated the trial; this tests conditional recall rather than a universal salience rule.")
    if PLAN.exists() and _read(PLAN)!=spec:
        raise ValueError("Changed sealed protocol")
    _write(PLAN,spec)
    print("sealed", [c["id"] for c in cards], "first absence",dead,flush=True)


class Durable(deque):
    """The oldest WIDTH entries never evict. Every new real reward still appends."""
    def append(self,row):
        if len(self)==self.maxlen:
            self.rotate(-WIDTH); self.popleft(); self.rotate(WIDTH)
        super().append(row)

    def extend(self,rows):
        for row in rows:
            self.append(row)


def run(a):
    d=_read(PLAN)
    if d["feeds"]!=_hash(a.feeds) or d["audit"]!=_hash(AUDIT):
        raise ValueError("Changed sealed experiment")
    name=a.stage
    source=ROOT/f"{name}-initial.json"
    expected=d["arms"][name]
    if _hash(source)!=expected["manifest"] or _hash(factor.weights(source))!=expected["weights"]:
        raise ValueError("Changed exact initial bank")
    target=ROOT/f"{name}.json.gz"
    a.resume=target.exists()
    if a.resume and len(_read(target)["rows"])==N:
        return
    restore=course.resume
    played=mpc.play
    labels=expected["tags"]
    def load(model,path,doc):
        if name!="ordinary" and path in (factor.weights(source),factor.weights(target)):
            model.priors.online=Durable(maxlen=CAPACITY)
        return restore(model,path,doc)
    def play(*v,**kw):
        bank=v[10].priors.online
        before=[repr(t) for _,_,t in list(bank)[:WIDTH]]
        row=played(*v,**kw)
        after=[repr(t) for _,_,t in list(bank)[:WIDTH]]
        if name!="ordinary" and (before!=labels or after!=labels):
            raise ValueError("Durable memory was evicted during ordinary reward updates")
        row["episode_recall"]=dict(active_slots=len(bank), protected_rows=WIDTH if name!="ordinary" else 0,
            learned=row["planner"].get("credited_fragments",0))
        return row
    a.deck,a.n,a.mode="practice",N,"live"
    with patch.object(course,"resume",load), patch.object(mpc,"play",play):
        warm.stream.learner.evaluate(a,source,PLAN,target)


def report():
    d=_read(PLAN)
    cards=d["practice"]
    raw={name:_read(ROOT/f"{name}.json.gz") for name in ARMS}
    rows={}
    for n,r in raw.items():
        if r["cards"]!=cards or len(r["rows"])!=N or r["ready"]!=raw["ordinary"]["ready"]:
            raise ValueError("Incomplete paired physical comparison")
        before=_read(ROOT/f"{n}-initial.json")["rows"][-1]["memory"]["after"]
        for c,g in zip(cards,r["rows"],strict=True):
            validate(c,g)
            if before!=g["memory"]["before"] or g["episode_recall"]["active_slots"]!=CAPACITY:
                raise ValueError("Ordinary point-boundary carry was reset")
            before=g["memory"]["after"]
        rows[n]=r["rows"]
    comparisons={}
    for a,b in (("ordinary","practice"),("older","practice"),("ordinary","older")):
        cases=[]
        for c,x,y in zip(cards,rows[a],rows[b],strict=True):
            if x["shot"]!=y["shot"]:
                raise ValueError("Different physical release")
            t=factor.first_change(x,y)
            event_prefix=lambda z:[e for e in z["events"] if t is None or e["step"]<=t]
            if event_prefix(x)!=event_prefix(y):
                raise ValueError("Differing physical outcomes before first differing command")
            cases.append(dict(id=c["id"], first_changed=t,
                scores=[x["score"]["learner"],y["score"]["learner"]],
                opponent=[x["score"]["opponent"],y["score"]["opponent"]],
                before_change_paid=mpc.audit(event_prefix(x),opening_side=1)["learner"],
                signed_before=[] if t is None else x["actions"][max(0,t-2):t+4],
                signed_after=[] if t is None else y["actions"][max(0,t-2):t+4],
                public_before=None if t is None else factor.decision_at(x,t),
                public_after=None if t is None else factor.decision_at(y,t)))
        comparisons[f"{a}->{b}"]=dict(delta=paired_delta([y["score"]["learner"]-x["score"]["learner"]
             for x,y in zip(rows[a],rows[b],strict=True)]), matched=factor.matched_subset(rows[a],rows[b]),games=cases)
    _write(ROOT/"results.json",dict(protocol=_hash(PLAN),groups={n:summarize(cards,r) for n,r in rows.items()},
                  native_sha256={n:_hash(ROOT/f"{n}.json.gz") for n in ARMS}, comparisons=comparisons))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("audit","seal","report",*ARMS))
    p.add_argument("--feeds",type=Path,default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(cap=240)
    a=p.parse_args()
    if a.stage=="audit": audit()
    elif a.stage=="seal": seal(a.feeds)
    elif a.stage=="report": report()
    else: run(a)
