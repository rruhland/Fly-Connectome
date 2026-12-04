"""Learn prior competence and causal motor improvement separately from reached receipts."""
from argparse import ArgumentParser
from collections import deque
from contextlib import contextmanager
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import tt460_opening_repertoire as old
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes
from .tt462_streak_match import PointCounter

ROOT=Path("artifacts/tt465_temporal_benefit")
PLAN=ROOT/"protocol.json"
DATA=ROOT/"physical.json.gz"
MODEL=ROOT/"model.json"
SEED=4651204
OPTIONS=(3,6,8,9,11,15,17)
CAP=2


def holdout():
    pool=old.M.C.mixed.h.old.base.low.pool; raw=pool.measured_launches(old.M.G.FEEDS)
    _,_,seeds,deny,limits,_=pool.reference.candidate_pool()
    paths=set(old.M.G.manifests(before=465))
    for folder in ROOT.parent.glob("tt4[3456][0-9]_*"):
        if folder==ROOT:continue
        for pat in ("*plan.json","**/protocol.json","*starts.json"):
            paths.update(folder.glob(pat))
    for p in paths:
        for v in old.M.G.fresh.records(_read(p)):
            i=v.get("id",v.get("release"))
            if isinstance(i,int):deny.add(i)
            seeds.update(v[k] for k in ("seed","reply_seed") if isinstance(v.get(k),int))
    def fp(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    seen={fp(i) for i in deny if i in raw};ids=[]
    for i in sorted(pool.eligible(raw,deny,limits)):
        if i%16==13 and fp(i) not in seen:ids.append(i);seen.add(fp(i))
    rng=np.random.default_rng(SEED);rng.shuffle(ids)
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(s);return s
    roster=[]
    for band in old.BANDS:
        scores=[dict(pool.card(i,"full",j,seed()),opening="random",profile="reach",width_band=band,reply_seed=seed())
                for j,i in enumerate(ids[:72])]
        del ids[:72];scores.sort(key=lambda c:old.graded.draw(c,0)[0])
        for v in np.array_split(np.arange(len(scores)),4):roster.append(scores[int(rng.choice(v))])
    rng.shuffle(roster);roster=[dict(c,index=j) for j,c in enumerate(roster)]
    return dict(assessment=roster,shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in roster})


def spaced(group,n):
    group=sorted(group,key=lambda k:k["x"])
    return [group[int(i)] for i in np.linspace(0,len(group)-1,min(len(group),n)).round()]


def seal():
    if PLAN.is_file():
        p=_read(PLAN)
        if any(_hash(Path(q))!=h for q,h in p["sources"].items()):raise ValueError("Changed TT465 source archive")
        return p
    ROOT.mkdir(parents=True,exist_ok=True)
    p=old.seal();entries=p["known_paid"]+p["chronological"];library=p["library"]
    studies={str(e["id"]):{} for e in entries};rng=np.random.default_rng(SEED+55)
    def enroll(group,index):
        for e in group:
            ids=list(rng.choice(OPTIONS,3,replace=False))
            studies[str(e["id"])][str(index)]=list(map(int,ids))
    enroll(spaced(p["known_paid"],17),1)
    enroll(spaced(p["chronological"],6),1)
    later={0:[],1:[]}
    for e in entries:
        z=old.archive(e["file"])[e["id"]]; s=rally_outcomes(z["events"])
        if len(s)>1:
            later[int(s[1]["reward"])].append(dict(e,x=z["placements"]["delivered"][1]["near_bounce"]["ball"][0]))
    for subset in later.values():enroll(spaced(subset,8),2)
    registered=dict(schema="TT465-temporal-incumbent-and-experimental-marginal-utility-v1",
                    sources={str(z):_hash(z) for z in (old.PLAN,old.PRACTICE,old.MODEL)},library=library,
                    sources_of_points=entries,probes=studies,held=holdout(),
                    reason="Separate the risk of displacing an actual incumbent success from a chosen pulse's "
                           "causal effect. All enrolled first receipts and ordinary second receipts come from "
                           "fully archived physical games. Selected matched trials in both classes measure signs "
                           "and actual encoder response. No candidate motion or physics consulted in a live choice.",
                    fixed="At most one correction per completed point, in either of its first two physically reached "
                          "approaches. No authored target. First decision uses the preceding observed optics, "
                          "actuator reference and issued commands/achieved encoder change. At most 10 direct clocks.",
                    assessment="12 graded new complete physical points; maintained streams carry reward across wins per TT462.")
    _write(PLAN,registered);return registered


class View(old.Run):
    """The old one-step actor gains a short causal camera/encoder memory."""
    def __init__(self,c,shot):
        super().__init__(c,shot)
        self.trail=deque(maxlen=7)
        self.offer=0;self.active_pulse=False;self.used=False;self.decision=[]
        self.executed=[];self.early_q=[]

    def sense(self):
        x,q,k=super().sense()
        n=self.credit.next_index()
        if k is None and n<=CAP and x is not None and old.M.RANGE[0]<x[1]<old.M.RANGE[1] and x[4]<-1.1 and self.arm.prev_q is not None:
            k=old.M.key(x,q[:5],self.ref[:5],q[:5]-self.arm.prev_q[:5],old.HOME)
        latest=np.asarray(self.actions[-1][:5]) if self.actions else np.zeros(5)
        self.trail.append((self.t,None if x is None else np.asarray(x).copy(),q[:5].copy(),
                           self.ref[:5].copy(),latest.copy()))
        return x,q,k

    def cue(self,k):
        if k is None or len(self.trail)<5:return None
        a=list(self.trail); now=a[-1]
        recent=[z[1] for z in a[:-1] if z[1] is not None and z[1][4]<-.9]
        if len(recent)<3:return None
        x=np.stack(recent+[now[1]])
        # Only deltas actually observed before the current command, including the selected stock rates.
        q=np.stack([z[2] for z in a]);ref=np.stack([z[3] for z in a]);u=np.stack([z[4] for z in a[1:]])
        stride=np.asarray(self.res[2][:5]); slope=(q[-1]-q[0])/(stride*(len(q)-1))
        qfast=(q[-1]-q[-3])/(stride*2.)
        drift=(ref[-1]-q[-1]-(ref[0]-q[0]))/(stride*(len(q)-1))
        motion=np.r_[slope,qfast-slope,drift,u.mean(axis=0)]
        optical=np.r_[(x[-1,3:]-x[0,3:])/[.7,1.2,1.55],np.std(x[:,3:],axis=0)/[.5,.8,1.2]]
        return np.r_[k,motion,optical,float(self.credit.next_index()>1)].tolist()

    def capture(self,p):
        s=super().capture(p)
        s.packet["trail"]=list(self.trail)
        return s

    def restore(self,s):
        obs=super().restore(s)
        self.trail=deque(s.packet["trail"],maxlen=7)
        self.offer=0;self.active_pulse=False;self.used=False;self.decision=[];self.executed=[];self.early_q=[]
        return obs

    def move(self,sensed,policy,library):
        f=self.credit.next_index()
        if f!=self.offer:
            self.first=None;self.option=None;self.count=0;self.offer=f;self.active_pulse=False
        x,q,k=sensed
        if f>CAP:k=None
        data=self.cue(k) if self.first is None else None
        before=len(self.changed)
        # Wait for usable previous observations only when no previous cue has been scored.
        if k is not None and (self.first is not None or data is not None):
            def choose(_):
                j,trace=(None,{}) if self.used else policy(f,data,k)
                self.used=j is not None or self.used;self.active_pulse=j is not None
                self.decision.append(dict(slot=f,tick=self.t,option=j,features=data,**trace))
                return j
            super().move((x,q,k),choose,library)
        else:super().move((x,q,None),lambda _:None,library)
        if len(self.changed)>before:
            self.executed.extend(dict(z,slot=f) for z in self.changed[before:])
            if len(self.executed) in (1,3,6,10):
                self.early_q.append(dict(tick=self.t,changed_clock=len(self.executed),encoder=self.a.joints[:5].tolist()))


@contextmanager
def court(e):
    with patch.object(old.M.C.core,"draw",partial(old.law,e["law"])):
        yield View(e["card"],e["shot"])


def target(events,placements,i):
    scores=rally_outcomes(events)
    if len(scores)<i:return None
    native=placements["delivered"][i-1]
    return dict(**scores[i-1],touch=bool(native["near_contact"]),arrival=old.P.arrival(events,native))


def matched(a,b,i):
    def at(z):return dict(placements={"delivered":z["delivered"][i-1:i]})
    return len(a["delivered"])>=i and len(b["delivered"])>=i and old.same_feed(at(a),at(b))


def no_choice(*_):return None,{}


def retrieve(run,e,lib,options):
    ref=old.archive(e["file"])[e["id"]]
    if digest_json(ref["actions"])!=e["tape"] or digest_json(ref["events"])!=e["referee"]:
        raise ValueError("Sealed full point archive changed")
    truth=rally_outcomes(ref["events"]);N=min(len(truth),CAP)
    slots={};cuts={}
    while not run.terminal and len(slots)<N and run.t<run.a.max_steps:
        p=run.sense();n=run.credit.next_index();f=run.cue(p[2])
        if f is not None and n<=N and n not in slots:
            slots[n]=dict(slot=n,features=f,key=p[2].tolist(),tick=run.t,
                          base=target(ref["events"],ref["placements"],n),probes=[])
            if str(n) in options:cuts[n]=run.capture(p)
        run.move(p,no_choice,lib)
        t=run.t-1
        if t>=len(ref["actions"]) or run.actions[-1]!=ref["actions"][t]:
            raise ValueError(f"Counterfactual enrollment changed origin {e['id']}:{t}")
    if digest_json(run.a.events)!=digest_json(ref["events"][:len(run.a.events)]):
        raise ValueError("Baseline public events diverged before the acquired control cue")
    return ref,slots,cuts


def trial(run,snap,j,index,lib,ref):
    state=run.restore(snap)
    while not run.terminal and run.credit.far<=index and run.t<run.a.max_steps:
        run.move(state,lambda *_:(j,{}),lib)
        if not run.terminal and run.credit.far<=index:state=run.sense()
    actual=run.a.point_placements()
    r=target(run.a.events,actual,index)
    if r is None or r["reward"] is None or not matched(ref["placements"],actual,index):
        raise ValueError(f"Signed attempt did not share a real settled feed or resolve a reward: {run.card['id']}:{index}")
    assert run.executed
    q0=snap.packet["q"][:5]
    q_runs=[dict(x,delta=(np.asarray(x["encoder"])-q0).tolist()) for x in run.early_q]
    return dict(option=int(j),result=r,issued=run.executed.copy(),
                achieved_encoder_response=q_runs,arrival_matched=True,
                actions_sha=digest_json(run.actions),events_sha=digest_json(run.a.events))


def physical(e):
    plan=seal();lib=np.asarray(plan["library"]); options=plan["probes"][str(e["id"])]
    with court(e) as run:
        ref,slots,cuts=retrieve(run,e,lib,options)
        for n,snap in cuts.items():
            slots[n]["probes"]=[trial(run,snap,j,n,lib,ref) for j in options[str(n)]]
    return dict(id=e["id"],source=e["file"],slots=list(slots.values()))


def acquire(cores):
    plan=seal()
    out=_read(DATA) if DATA.exists() else dict(protocol=_hash(PLAN),rows=[])
    if out["protocol"]!=_hash(PLAN):raise ValueError("Changed data enrollment")
    done={r["id"]:r for r in out["rows"]};entries=plan["sources_of_points"]
    not_seen=[r for r in entries if r["id"] not in done]
    if not not_seen:return
    groups=[[r for r in not_seen if r["grade"]["opening"]==i] for i in (0,1)]
    todo=[z[i] for i in range(max(map(len,groups))) for z in groups if i<len(z)]
    with get_context("spawn").Pool(len(cores),initializer=old.worker,initargs=(cores,)) as pool:
        for r in pool.imap_unordered(physical,todo,chunksize=1):
            done[r["id"]]=r;out["rows"]=[done[e["id"]] for e in entries if e["id"] in done];_write(DATA,out)
            print("physical",len(done),r["id"],[(z["slot"],z["base"]["reward"],[t["result"]["reward"]
                   for t in z["probes"]]) for z in r["slots"]],flush=True)


def logistic(s):
    return 1/(1+np.exp(-np.clip(s,-25,25)))


def irls(X,y,g,penalty=12.):
    """Small regularized binomial readout; no differentiated sensory or motor model."""
    X=np.asarray(X,float); y=np.asarray(y,float)
    _,i,n=np.unique(g,return_inverse=True,return_counts=True);w=1/np.sqrt(n[i])
    avg=np.average(X,axis=0,weights=w)
    scale=np.maximum(np.sqrt(np.average((X-avg)**2,axis=0,weights=w)),.11)
    a=np.c_[np.ones(len(X)),np.clip((X-avg)/scale,-4.,4.)]
    c=np.zeros(a.shape[1]);reg=penalty*np.eye(a.shape[1]);reg[0,0]=1.
    for _ in range(10):
        p=logistic(a@c);v=np.maximum(.002,p*(1-p))*w
        h=(a.T*v)@a+reg
        c-=np.linalg.solve(h,a.T@(w*(p-y))+reg@c)
    return dict(mean=avg.tolist(),scale=scale.tolist(),coefs=c.tolist())


def p_of(model,X):
    X=np.atleast_2d(X)
    a=np.c_[np.ones(len(X)),np.clip((X-model["mean"])/model["scale"],-4.,4.)]
    return logistic(a@model["coefs"])


def treatment(f,pulse):
    f=np.asarray(f);pulse=np.asarray(pulse)
    # Compact shared rate/response basis. No per-action one-hot outcome table.
    ss,acc,lag,u=f[21:26],f[26:31],f[31:36],f[36:41]
    return np.r_[f[[0,2,3,4,5,6,8,10,14,17,41,43,47]],pulse,
                 pulse@ss,pulse@acc,pulse@lag,pulse@u,
                 np.abs(pulse)@np.abs(lag),pulse[0]*f[0],pulse[2]*f[2],pulse[3]*f[3],pulse[4]*f[2]]


def pack_model(rows,probes,library):
    ids=[r["id"] for r in rows]
    keys=[r["features"] for r in rows]
    y=[r["base"]["reward"] for r in rows]
    model=dict(base=irls(keys,y,ids,14.),instant=irls(np.asarray(keys)[:,:21],y,ids,14.),effect={})
    for paid in (0,1):
        ss=[s for s in probes if int(s["base"]["reward"])==paid]
        X=[treatment(r["features"],library[t["option"]]) for r in ss for t in r["probes"]]
        result=[int(t["result"]["reward"])!=paid for r in ss for t in r["probes"]]
        ids=[r["id"] for r in ss for t in r["probes"]]
        model["effect"][str(paid)]=irls(X,result,ids,13.)
    return model


def dataset(doc):
    prior={r["id"]:r for r in _read(old.PRACTICE)["misses"]}
    protected={r["id"]:r for r in _read(old.PRACTICE)["paid"]}
    out=[]; joined=[]
    for x in doc["rows"]:
        for slot in x["slots"]:
            r=dict(slot,id=x["id"],source=x["source"])
            out.append(r)
            probes={p["option"]:p for p in r["probes"]}
            if slot["slot"]==1:
                older=prior.get(r["id"],{})
                for role in old.ROLES:
                    for t in older.get(role,{}).get("trials",[]):
                        if t["option"] in OPTIONS:
                            probes.setdefault(t["option"],dict(option=t["option"],result=t["first"],
                                                               issued=t["changes"],source="TT460"))
                t=protected.get(r["id"],{}).get("forced")
                if t is not None and t["option"] in OPTIONS:
                    probes.setdefault(t["option"],dict(option=t["option"],result=t["first"],issued=t["changes"],source="TT460"))
            if probes:joined.append(dict(r,probes=list(probes.values())))
    return out,joined


def retrospective(rows,probes,library):
    # Score untreated competence and signed effects separately on whole source rosters.
    pred=[];effects=[]
    for fold in sorted({r["source"] for r in rows}):
        train=[r for r in rows if r["source"]!=fold]
        test=[r for r in rows if r["source"]==fold]
        p=[r for r in probes if r["source"]!=fold]
        m=pack_model(train,p,library)
        for r in test:
            f=np.asarray(r["features"]);p0=float(p_of(m["base"],f)[0]);short=float(p_of(m["instant"],f[:21])[0])
            pred.append((r["base"]["reward"],p0,short,r["slot"]))
        for r in probes:
            if r["source"]!=fold:continue
            q=r["base"]["reward"];s=m["effect"][str(int(q))]
            for t in r["probes"]:
                fx=treatment(r["features"],library[t["option"]])
                effects.append((int(q),int(t["result"]["reward"]!=q),float(p_of(s,fx)[0]),r["slot"]))
    a=np.asarray(pred);b=np.asarray(effects)
    score=lambda z,y:float(np.mean((z-y)**2))
    return dict(untreated=dict(total=len(a),base_rate=float(a[:,0].mean()),
                               temporal_brier=score(a[:,1],a[:,0]),instant_brier=score(a[:,2],a[:,0])),
                alternative={str(i):dict(total=int(sum(b[:,0]==i)),brier=score(b[b[:,0]==i,2],b[b[:,0]==i,1]),
                                          rate=float(b[b[:,0]==i,1].mean())) for i in (0,1)})


def fit():
    data=_read(DATA);plan=seal()
    if len(data["rows"])!=len(plan["sources_of_points"]) or data["protocol"]!=_hash(PLAN):
        raise ValueError("Physical course did not finish")
    library=np.asarray(plan["library"])
    rows,probe=dataset(data)
    model=pack_model(rows,probe,library)
    model.update(protocol=_hash(PLAN),physical=_hash(DATA),library=plan["library"],
                 seen_paid=[r["key"] for r in rows if r["base"]["reward"]==1],
                 validation=retrospective(rows,probe,library))
    supported={}
    for j in OPTIONS:
        good=[r for r in probe if r["base"]["reward"]==0
              and any(z["result"]["reward"]==1 and z["option"]==j for z in r["probes"])]
        challenged=[r for r in probe if r["base"]["reward"]==1 and any(z["option"]==j for z in r["probes"])]
        supported[j]=dict(rescue={str(n):len({r["id"] for r in good if r["slot"]==n}) for n in (1,2)},
                          challenged={str(n):len({r["id"] for r in challenged if r["slot"]==n}) for n in (1,2)})
    model["support"]=supported
    _write(MODEL,model)
    print("Model",model["validation"],supported,flush=True)


class Selector:
    def __init__(self,m,role):
        self.m=m;self.role=role;self.lib=np.asarray(m["library"])
        self.paid=np.asarray(m["seen_paid"])
    def __call__(self,slot,f,k):
        if self.role=="base":return None,{}
        pre=float(p_of(self.m["base"],f)[0])
        exact=bool(np.any(np.max(np.abs(self.paid-k),axis=1)<1.e-9))
        candidates=[]
        for j in OPTIONS:
            g=self.m["support"][str(j)]
            # No stage extrapolation from unsupported causal observations.
            if not g["rescue"][str(slot)] or not g["challenged"][str(slot)]:continue
            x=treatment(f,self.lib[j])
            gain=float(p_of(self.m["effect"]["0"],x)[0]);harm=float(p_of(self.m["effect"]["1"],x)[0])
            benefit=(1-pre)*gain-pre*harm
            candidates.append(dict(j=j,rescue=gain,harm=harm,benefit=benefit))
        ranked=sorted(candidates,key=lambda s:s["benefit"],reverse=True)
        accepted=None
        if ranked and not exact:
            top=ranked[0]
            if top["benefit"]>.12 and top["rescue"]>.27:accepted=top["j"]
        return accepted,dict(p_incumbent=pre,exact_prior_paid=exact,candidates=ranked)


def whole(job):
    e,role,m=job;lib=np.asarray(m["library"])
    with court(e) as run:
        v=run.finish(Selector(m,role),lib)
        v["issued"]=run.executed;v["decisions"]=run.decision
    return dict(id=e["id"],band=e["card"]["width_band"],**v)


def held(cores,role):
    plan=seal()
    m=_read(MODEL) if role!="base" else dict(library=plan["library"],seen_paid=[])
    pin=_hash(MODEL) if role!="base" else _hash(PLAN)
    path=ROOT/f"held-{role}.json.gz"
    cards=plan["held"]["assessment"]
    out=_read(path) if path.exists() else dict(model=pin,rows=[])
    if out["model"]!=pin:raise ValueError("Changed held controller")
    done={z["id"]:z for z in out["rows"]}
    jobs=[(dict(id=c["id"],card=c,shot=plan["held"]["shots"][str(c["id"])],law="graded"),role,m)
          for c in cards if c["id"] not in done]
    if not jobs:return
    with get_context("spawn").Pool(len(cores),initializer=old.worker,initargs=(cores,)) as pool:
        for r in pool.imap_unordered(whole,jobs,chunksize=1):
            done[r["id"]]=r;out["rows"]=[done[c["id"]] for c in cards if c["id"] in done];_write(path,out)
            print("held",role,len(done),r["id"],r["grade"],[e["option"] for e in r["decisions"]],flush=True)


def sample_audit():
    doc=_read(DATA);neutral,paired=dataset(doc)
    results={}
    for i in (1,2):
        r=[s for entry in doc["rows"] for s in entry["slots"] if s["slot"]==i]
        trials=[(s,t) for s in r for t in s["probes"]]
        results[str(i)]=dict(ordinary=len(r),ordinary_paid=sum(s["base"]["reward"]==1 for s in r),
                             randomized_native_trials=len(trials),
                             new_rescues=sum(s["base"]["reward"]==0 and t["result"]["reward"]==1 for s,t in trials),
                             new_losses=sum(s["base"]["reward"]==1 and t["result"]["reward"]==0 for s,t in trials),
                             early_achieved_traces=sum(bool(t["achieved_encoder_response"]) for s,t in trials))
    baselines={"all":[],"phase":[],"rescue":[],"harm":[]}
    for group in sorted({r["source"] for r in neutral}):
        train=[r for r in neutral if r["source"]!=group]
        all_rate=np.mean([r["base"]["reward"] for r in train])
        for r in neutral:
            if r["source"]!=group:continue
            y=r["base"]["reward"]
            phase_rate=np.mean([u["base"]["reward"] for u in train if u["slot"]==r["slot"]])
            baselines["all"].append((y-all_rate)**2);baselines["phase"].append((y-phase_rate)**2)
        for v,label in ((0,"rescue"),(1,"harm")):
            contrasts=lambda rr:[p["result"]["reward"]!=v for r in rr if r["base"]["reward"]==v for p in r["probes"]]
            p=np.mean(contrasts(r for r in paired if r["source"]!=group))
            baselines[label].extend((y-p)**2 for y in contrasts(r for r in paired if r["source"]==group))
    return dict(per_receive=results,combined_treatment_trials=sum(len(r["probes"]) for r in paired),
                neutral_trial_count=len(neutral),
                frequency_reference_brier={k:float(np.mean(v)) for k,v in baselines.items()})


def report():
    from statistics import median
    m=_read(MODEL)
    plan=seal()
    rows={a:_read(ROOT/f"held-{a}.json.gz")["rows"] for a in ("base","learned")}
    counts={};audit={}
    for a,rr in rows.items():
        assert [r["id"] for r in rr]==[c["id"] for c in plan["held"]["assessment"]]
        out=[];streak=0
        for r in rr:
            counter=PointCounter(streak);counter.observe(r["events"]);s=counter.finish()
            streak=0 if s["reason"]=="arm_fault" else s["closing_count"]
            out.append(dict(id=r["id"],open=s["opening_count"],close=s["closing_count"],reason=s["reason"]))
        g=[r["grade"] for r in rr]
        counts[a]=dict(legal=sum(z["own"] for z in g),median=median(z["own"] for z in g),
                       no_feed=sum(z["opening"] is None for z in g),opening_faults=sum(z["opening"]==0 for z in g),
                       zero=sum(z["own"]==0 for z in g),powered=sum(z["powered"] for z in g),
                       movement=sum(bool(r["issued"]) for r in rr))
        audit[a]=dict(prospective_stream_witness=False,scope="TT462 counter applied offline to independent points in sealed panel order",
                      point_totals=out)
    changes=[]
    for a,b in zip(rows["base"],rows["learned"],strict=True):
        ea,eb=(r["placements"] for r in (a,b))
        if a["actions"]!=b["actions"]:
            chosen=[x for x in b["decisions"] if x["option"] is not None]
            t=b["issued"][0]["t"]
            slot=chosen[0]["slot"]
            record=dict(id=a["id"],band=a["band"],old=a["grade"],new=b["grade"],
                        chosen=chosen,same_playable_opening=matched(ea,eb,1),same_challenged_feed=matched(ea,eb,slot),
                        identical_commands_before_override=a["actions"][:t]==b["actions"][:t],
                        exact_earned=[],exact_lost=[])
            for i,(y,z) in enumerate(zip(rally_outcomes(a["events"]),rally_outcomes(b["events"])),1):
                if y["legal"]!=z["legal"] and matched(ea,eb,i):
                    record["exact_earned" if z["legal"] else "exact_lost"].append(i)
            changes.append(record)
    if any(not z["same_playable_opening"] for z in changes):
        raise ValueError("A held intervention failed matched physical opening review")
    result=dict(held=counts,changes=changes,counter_audit=audit,factual_cross_source_validation=m["validation"],
                physical_training=sample_audit(),supported_motor_directions=m["support"])
    _write(ROOT/"results.json",result);print(result)


if __name__=="__main__":
    p=ArgumentParser();p.add_argument("stage",choices=("seal","acquire","fit","held","report"))
    p.add_argument("--cores",nargs="+",type=int,default=[3]);p.add_argument("--role",choices=("base","learned"),default="learned")
    a=p.parse_args()
    if a.stage=="seal":
        z=seal();print("Sealed",len(z["sources_of_points"]),len(z["held"]["assessment"]),flush=True)
    if a.stage=="acquire":acquire(a.cores)
    if a.stage=="fit":fit()
    if a.stage=="held":held(a.cores,a.role)
    if a.stage=="report":report()
