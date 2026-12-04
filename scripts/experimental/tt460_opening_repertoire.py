"""Practice genuinely failed openings, retaining an incumbent's earned motor skills."""
from argparse import ArgumentParser
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os

import numpy as np

from . import tt455_memory_integration as graded
from . import tt458_opening_practice as lesson
from .tt405_physical_batch import Snapshot
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes, return_reward

P=lesson.prior
M=lesson.motor
T=M.T
MP=M.MP
ROOT=Path("artifacts/tt460_opening_repertoire")
PLAN=ROOT/"protocol.json"
PRACTICE=ROOT/"practice.json.gz"
MODEL=ROOT/"repertoire.json"
SEED=4601203
BUDGET=6
ROLES=("warm","cold")
BANDS=("compact","bridge","outer")
ORIGINS=(
    ("tt450_live_control","held","previous","standard"),
    ("tt451_motor_retention","practice","incumbent","standard"),
    ("tt451_motor_retention","held","incumbent","standard"),
    ("tt455_memory_integration","practice","incumbent","graded"),
    ("tt455_memory_integration","held","incumbent","graded"),
)
WORLD=None
BOOK=None
WEIGHTS=None
HOME=None


def law(style,c,leg):
    return graded.draw(c,leg) if style=="graded" else M.TIGHT(c,leg)


def roster():
    pool=M.C.mixed.h.old.base.low.pool;raw=pool.measured_launches(M.G.FEEDS)
    _,_,seeds,deny,limits,_=pool.reference.candidate_pool()
    paths=set(M.G.manifests(before=460))
    for folder in ROOT.parent.glob("tt4[3-6][0-9]_*"):
        if folder==ROOT:continue
        paths.update(folder.glob("*plan.json"));paths.update(folder.glob("**/protocol.json"))
        paths.update(folder.glob("*starts.json"))
    for path in paths:
        for v in M.G.fresh.records(_read(path)):
            i=v.get("id",v.get("release"))
            if isinstance(i,int):deny.add(i)
            seeds.update(v[k] for k in ("seed","reply_seed") if isinstance(v.get(k),int))
    def fp(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    used={fp(i) for i in deny if i in raw}; ids=[]
    for i in sorted(pool.eligible(raw,deny,limits)):
        if i%16==7 and fp(i) not in used:
            ids.append(i);used.add(fp(i))
    rng=np.random.default_rng(SEED);rng.shuffle(ids)
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(s);return s
    cards=[]
    for band in BANDS:
        part=ids[:72];del ids[:72]
        options=[dict(pool.card(i,"full",j,seed()),opening="random",profile="reach",width_band=band,
                      reply_seed=seed()) for j,i in enumerate(part)]
        options.sort(key=lambda c:graded.draw(c,0)[0])
        for block in np.array_split(np.arange(len(options)),4):
            cards.extend(options[int(k)] for k in rng.choice(block,2,replace=False))
    rng.shuffle(cards);cards=[dict(c,index=j) for j,c in enumerate(cards)]
    return dict(assessment=cards,shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in cards})


def catalog():
    sources=[]
    for origin,phase,role,style in ORIGINS:
        root=ROOT.parent/origin
        path=root/f"{phase}-{role}.json.gz"
        board=root/"protocol.json" if origin.startswith("tt450") else root/f"{phase}-plan.json"
        p=_read(board)
        if origin.startswith("tt450"):p=p["decks"][phase]
        rows={r["id"]:r for r in _read(path)["rows"]}
        for c in p["assessment"]:
            r=rows[c["id"]];g=P.grade(r)
            if g["opening"] is None:continue
            native=r["placements"]["delivered"][0]; key=P.arrival(r["events"],native)
            sources.append(dict(id=c["id"],card=c,shot=p["shots"][str(c["id"])],file=str(path),file_sha=_hash(path),
                                law=style,referee=digest_json(r["events"]),tape=digest_json(r["actions"]),grade=g,
                                x=native["near_bounce"]["ball"][0],touch=bool(native["near_contact"]),arrival=key))
    if len({s["id"] for s in sources})!=len(sources) or len({s["arrival"] for s in sources})!=len(sources):
        raise ValueError("Archive practice cases must be distinct physical arrivals")
    rng=np.random.default_rng(SEED+19)
    # Blocks preserve variety over chronological experience. Pay protection is unselected.
    missed=[s for s in sources if s["grade"]["opening"]==0]
    cold=[s for s in missed if not s["touch"]]; touched=[s for s in missed if s["touch"]]
    rng.shuffle(cold);rng.shuffle(touched);course=[]
    for x,y in zip(np.array_split(np.arange(len(cold)),3),np.array_split(np.arange(len(touched)),3),strict=True):
        group=[cold[j] for j in x]+[touched[j] for j in y];rng.shuffle(group);course.extend(group)
    protected=[s for s in sources if s["grade"]["opening"]==1]
    return protected,course


def seal():
    if PLAN.exists():return _read(PLAN)
    ROOT.mkdir(parents=True,exist_ok=True)
    stock=_read(lesson.MODEL); lib=np.asarray(stock["directions"])
    # The new library also contains coupled signs not present in TT458's single-axis variants.
    extra=np.array([[.24,.31,-.32,0,0],[-.24,-.31,.32,0,0],[.28,0,0,.32,-.23],[-.28,0,0,-.32,.23]])
    library=np.r_[lib,extra]
    prior=[dict(id=r["id"],key=r["key"],option=r["option"]-3) for r in stock["rows"] if r["option"]>2]
    paid,course=catalog()
    plan=dict(schema="tt460-experience-ordered-first-receive-repertoire",seed=SEED,budget=BUDGET,
              library=library.tolist(),prior=prior,seed_positive_sha=_hash(lesson.MODEL),
              known_paid=paid,chronological=course,held=roster(),
              revision="Identical early direct rates, trials per context and local updater. Warm ranks with actually "
                       "earned earlier motor corrections at similar public states; cold starts without them. Each arm "
                       "sees only outcomes of directions it chose, including negatives. Foreign learning and test IDs are "
                       "excluded; the actual closed-loop launch is forked once in acquisition only.",
              scored="Each scored legal near landing pays one. A winning opponent failure is legal and remembered; "
                     "a distinct native powered return is audited. A missing feed is never a near fault.")
    _write(PLAN,plan);return plan


def worker(cores):
    global WORLD, BOOK, WEIGHTS, HOME
    import multiprocessing as mp
    n=mp.current_process()._identity[-1]-1 if mp.current_process()._identity else 0
    os.sched_setaffinity(0,{cores[n%len(cores)]})
    BOOK=M.continued.incumbent()
    WEIGHTS=np.asarray(_read(T.b.BASE)["weights"]).reshape(T.b.old.course.SHAPE)
    HOME=M.Field().home
    w=T.b.world();WORLD=w.__enter__(),w


class Run:
    """Original incumbent latch and feedback plus a bounded opening-only rate correction."""
    def __init__(self,card,shot):
        self.card=card
        (self.a,self.res),_=WORLD
        _,rig,_,_,_=self.res
        self.a.launch(shot,card=card);self.a.partner.reset(seed=card["seed"])
        self.eye=MP.Vision(rig,self.a.control_dt,raw=True)
        self.eye.eye=MP.LearnedOptics(self.eye.eye,M.G.COURSE.OPTIC)
        self.arm=T.b.old.course.old.Feedback(WEIGHTS.copy())
        self.credit=T.Credit(BOOK,False,card["id"])
        self.ref=self.arm.home.copy()
        self.active=None;self.t=0;self.actions=[]
        self.changed=[];self.first=None;self.terminal=False
        self.option=None;self.count=0

    def sense(self):
        a=self.a;cam,_,_,_,_=self.res
        q=a.joints.copy();x=MP.observed(self.eye,self.t,cam.capture() if self.t%2==0 else None,q)
        key=None
        if (x is not None and M.RANGE[0]<x[1]<M.RANGE[1] and x[4]<-1.1 and self.arm.prev_q is not None
                and self.credit.next_index()==1):
            key=M.key(x,q[:5],self.ref[:5],q[:5]-self.arm.prev_q[:5],HOME)
        return x,q,key

    def capture(self,p):
        x,q,k=p
        packet=dict(x=x,q=q,key=k,t=self.t,ref=self.ref.copy(),arm=deepcopy(self.arm),
                    credit=deepcopy(self.credit,{id(BOOK):BOOK}),active=self.active,actions=self.actions.copy())
        return Snapshot(self.a,self.eye,self.res[1],packet)

    def restore(self,s):
        self.eye,z=s.restore(self.a,self.res[1]);self.t=z["t"]
        self.ref=z["ref"].copy();self.arm=deepcopy(z["arm"])
        self.credit=deepcopy(z["credit"],{id(BOOK):BOOK});self.active=z["active"]
        self.actions=z["actions"].copy();self.terminal=False;self.first=None;self.option=None;self.count=0
        self.changed=[]
        return z["x"],z["q"],z["key"]

    def move(self,sensed,policy,library):
        x,q,key=sensed;t=self.t;a=self.a;_,_,stride,lo,hi=self.res
        ctl=self.arm;b=T.b;old=b.old.course.old;f=self.credit.next_index()
        if not ctl.latched and old.can_latch(x):
            ctl.w=WEIGHTS.copy();self.active=None
            if f in self.credit.pending:
                ctl.w[:3]+=b.MENU[self.credit.pending[f]["option"]];self.active=f
            elif f>self.credit.last_attempt and old.family(x)>.40:
                k=b.local.key(x,q,self.ref,ctl.prev_q)
                ok=np.all(np.where(b.MENU>0,(hi-self.ref)[:5],np.where(b.MENU<0,(self.ref-lo)[:5],.1))>.012,axis=1)
                j,meta=BOOK.choose(k,ok,None,False)
                if self.credit.open(t,k,j,meta):ctl.w[:3]+=b.MENU[j];self.active=f
        u,_,_=ctl.command(x,q,self.ref,stride,lo,hi)
        if key is not None:
            if self.first is None:
                self.first=key.copy();self.option=policy(key)
            if self.option is not None and self.count<10:
                raw=library[self.option]*float(M.gate(x[1]))
                v=np.clip(u[:5]+raw,np.maximum(-.8,(lo[:5]-self.ref[:5])/stride[:5]),
                          np.minimum(.8,(hi[:5]-self.ref[:5])/stride[:5]))
                if np.max(np.abs(v-u[:5]))>.018:
                    self.changed.append(dict(t=t,issued=(v-u[:5]).tolist()))
                    u=u.copy();u[:5]=v
                self.count+=1
        self.credit.observe(t,x,None,self.active)
        self.actions.append(u.tolist())
        event=a.exchange(u,MP.FAR_COMMAND);self.ref=np.clip(self.ref+u*stride,lo,hi)
        for e in event[-1]["events"]:
            if e["kind"]=="legal_return":self.credit.event(t,int(e["side"]))
        self.terminal=event[2] or event[3]
        self.t+=1

    def opening(self):
        results=rally_outcomes(self.a.events)
        if not results:return dict(reward=None,powered=False,won_on_return=False,arrival=None,touch=False)
        native=self.a.point_placements()["delivered"][0]
        first=results[0];r=return_reward(first["legal"]) if first["reward"] is not None else None
        if (r==1)!=bool(native["near_landed"]):raise ValueError("Public credit detached from actual bounce")
        return dict(reward=r,powered=first["powered"],won_on_return=first["won_on_return"],
                    arrival=P.arrival(self.a.events,native),touch=bool(native["near_contact"]))

    def finish(self,policy,library,sensed=None,short=False):
        while self.t<self.a.max_steps and not self.terminal:
            self.move(self.sense() if sensed is None else sensed,policy,library);sensed=None
            if short and self.credit.far>=2:break
        first=self.opening()
        if not short and not self.terminal:raise ValueError("A full point did not finish")
        if short and not self.terminal and not first["powered"]:
            raise ValueError("An acquisition outcome was censored")
        return dict(first=first,grade=None if not self.terminal else P.grade(dict(events=self.a.events,
                    placements=self.a.point_placements())),key=None if self.first is None else self.first.tolist(),
                    choice=self.option,changes=self.changed,actions=self.actions.copy(),
                    events=deepcopy(self.a.events),placements=deepcopy(self.a.point_placements()))


@contextmanager
def physics(c,shot,style):
    # Only the arena owns the independently requested powered replies.
    with patch.object(M.C.core,"draw",partial(law,style)):
        yield Run(c,shot)


@lru_cache(maxsize=8)
def archive(path):
    return {r["id"]:r for r in _read(Path(path))["rows"]}


def training_prefix(run,entry,library):
    """Bind to the exact real archived action/score prefix before forking."""
    ref=archive(entry["file"])[entry["id"]]
    if digest_json(ref["actions"])!=entry["tape"] or digest_json(ref["events"])!=entry["referee"]:
        raise ValueError("Archive no longer matches sealed origin")
    while run.t<run.a.max_steps and not run.terminal:
        p=run.sense()
        if p[2] is not None:
            snap=run.capture(p);break
        run.move(p,lambda _:None,library)
    else:snap=None;p=None
    old=run.finish(lambda _:None,library,p,short=True)
    if (digest_json(old["actions"])!=digest_json(ref["actions"][:len(old["actions"])])
            or digest_json(old["events"])!=digest_json(ref["events"][:len(old["events"])])
            or old["first"]["arrival"]!=entry["arrival"] or old["first"]["reward"]!=entry["grade"]["opening"]):
        first_action = next(((i,np.max(np.abs(np.array(a)-b))) for i,(a,b) in enumerate(
            zip(old["actions"],ref["actions"])) if a!=b), None)
        first_event = next(((i,a["kind"],b["kind"],a["time"],b["time"]) for i,(a,b) in enumerate(
            zip(old["events"],ref["events"])) if digest_json(a)!=digest_json(b)), None)
        raise ValueError(f"Incumbent physical prefix parity failed on {entry['id']} at {entry['file']}: "
                         f"{first_action=}, {first_event=}, {old['first']=}, {entry['arrival']=}")
    return snap,old


def distance(X,key):
    z=np.asarray(X)-key
    return np.sqrt(np.mean(z[..., :6]**2,axis=-1)+.55*np.mean(z[..., 6:]**2,axis=-1))


def ranked(key, prior, live, library, role, idx):
    rng=np.random.default_rng([SEED,idx]); tie=rng.random(len(library))*.075
    merit=tie.copy()
    for j in range(len(library)):
        earlier=[r for r in prior if r["option"]==j]
        if role=="warm" and earlier:
            d=distance([r["key"] for r in earlier],key)
            merit[j]+=.48*float(np.exp(-2.6*min(d)**2))
        local=[r for r in live if r["option"]==j]
        if local:
            d=distance([r["key"] for r in local],key)
            w=np.exp(-4.*d*d)
            # A single true current-course outcome outweighs the archived ranking.
            merit[j]+=float(w@np.array([1.0 if r["first"]["reward"] else -.75 for r in local])/(.36+w.sum()))
    return np.argsort(-merit,kind="stable")


def thin(r):
    return dict(first=r["first"],changes=r["changes"],actions_sha=digest_json(r["actions"]),
                events_sha=digest_json(r["events"]),ticks=len(r["actions"]))


def same_feed(old,new):
    left,right=(r["placements"]["delivered"] for r in (old,new))
    if not left or not right:return not left and not right
    for field in ("far_contact","near_bounce"):
        a,b=left[0][field],right[0][field]
        if abs(a["time"]-b["time"])>1.e-8:return False
        for k,tol in (("ball",1.e-8),("velocity",1.e-7),("spin",1.e-6)):
            if k in a and (k not in b or not np.allclose(a[k],b[k],rtol=0.,atol=tol)):return False
    return True


def try_move(run,snap,j,library,reference):
    r=run.finish(lambda _:j,library,run.restore(snap),short=True)
    zz=r["first"]
    if zz["reward"] is None or not same_feed(reference,r):
        a,b=(z["placements"]["delivered"] for z in (reference,r))
        raise ValueError(f"Motor discovery replaced the opening or lacked a real return/fault: {run.card['id']} {j} "
                         f"{zz} old={a[:1]} new={b[:1]}")
    if not np.array_equal(reference["key"],r["key"]):raise ValueError("Changed pre-action public cue")
    if not r["changes"]:raise ValueError("No motor command was changed in nonzero branch")
    return dict(option=int(j),**thin(r))


def learn(core):
    worker([core]);plan=seal();lib=np.asarray(plan["library"])
    # One chronological course per arm. Shared repeat of the exact same physical branch is cached,
    # but neither learner gets reward or a ranking update on any action it didn't select.
    out=_read(PRACTICE) if PRACTICE.exists() else dict(protocol=_hash(PLAN),paid=[],misses=[])
    if out["protocol"]!=_hash(PLAN):raise ValueError("Changed protocol on resume")
    done={r["id"] for r in out["misses"]}
    live={a:[dict(trial,key=r["key"],id=r["id"]) for r in out["misses"] if r["key"] is not None
             for trial in r[a]["trials"]] for a in ROLES}
    for i,entry in enumerate(plan["chronological"]):
        if entry["id"] in done:continue
        with physics(entry["card"],entry["shot"],entry["law"]) as run:
            t=process_time(); snap,old=training_prefix(run,entry,lib)
            record=dict(id=entry["id"],key=old["key"],base=thin(old),physical_branches=0)
            already={}
            for role in ROLES:
                acquired=None;trials=[]
                if snap is not None:
                    key=np.array(old["key"])
                    rank=ranked(key,plan["prior"],live[role],lib,role,i)
                    for j in rank[:BUDGET]:
                        if j not in already:already[j]=try_move(run,snap,j,lib,old)
                        tr=already[j];trials.append(tr);live[role].append(dict(tr,key=old["key"],id=entry["id"]))
                        if tr["first"]["reward"]==1:
                            acquired=int(j);break
                record[role]=dict(acquired=acquired,trials=trials)
            record["physical_branches"]=len(already);record["cpu_s"]=process_time()-t
        out["misses"].append(record);_write(PRACTICE,out)
        print("practice",len(out["misses"]),record["id"],
              [(a,record[a]["acquired"],len(record[a]["trials"])) for a in ROLES],len(already),flush=True)
    done={r["id"] for r in out["paid"]}
    for entry in plan["known_paid"]:
        if entry["id"] in done:continue
        with physics(entry["card"],entry["shot"],entry["law"]) as run:
            snap,old=training_prefix(run,entry,lib);r=dict(id=entry["id"],key=old["key"],base=thin(old))
            # Factual positive controls retain the chosen incumbent; sample a genuinely
            # forced correction where one is most plausible, without training on a test start.
            if snap is not None and (i:=len(out["paid"]))%3==0:
                rank=ranked(np.asarray(old["key"]),plan["prior"],live["warm"],lib,"warm",100+i)
                r["forced"]=try_move(run,snap,rank[0],lib,old)
        out["paid"].append(r);_write(PRACTICE,out)
        print("paid",len(out["paid"]),r["id"],r.get("forced",{}).get("first",{}).get("reward"),flush=True)
    pack=dict(protocol=_hash(PLAN),practice=_hash(PRACTICE),library=plan["library"],
              paid=[dict(id=r["id"],key=r["key"]) for r in out["paid"] if r["key"] is not None],
              roles={})
    for a in ROLES:
        rows=[dict(id=r["id"],key=r["key"],chosen=r[a]["acquired"],trials=r[a]["trials"])
              for r in out["misses"] if r["key"] is not None]
        for r in out["paid"]:
            if r.get("forced") is not None:
                rows.append(dict(id=r["id"],key=r["key"],chosen=None,trials=[r["forced"]],protected=True))
        head=Player(pack["paid"],rows)
        if any(head.pick(np.asarray(r["key"]))!=r["chosen"] for r in rows if r["chosen"] is not None):
            raise ValueError("A new update erased a verified motor correction")
        if any(head.pick(np.asarray(r["key"])) is not None for r in pack["paid"]):
            raise ValueError("A previously known paid opening was displaced")
        pack["roles"][a]=rows
    _write(MODEL,pack)


class Player:
    def __init__(self,paid,rows):
        self.paid=np.asarray([r["key"] for r in paid])
        self.rows={tuple(r["key"]):r["chosen"] for r in rows if r["chosen"] is not None}
        self.bank={}
        for r in rows:
            for tr in r["trials"]:
                s=self.bank.setdefault(tr["option"],([],[]))
                # A corrective pay on a neutral-paid case is not an improvement.
                s[0].append(r["key"])
                s[1].append((1 if tr["first"]["reward"]==1 else -1) if not r.get("protected")
                            else (-1 if tr["first"]["reward"]==0 else 0))
        self.bank={j:(np.asarray(X),np.asarray(Y)) for j,(X,Y) in self.bank.items()}
        self.anywins=np.asarray([r["key"] for r in rows if r["chosen"] is not None])
        neutral_fails=[r["key"] for r in rows if not r.get("protected")]
        self.neutral_fails=np.asarray(neutral_fails)

    def pick(self,key):
        d0=float(np.min(distance(self.paid,key))) if len(self.paid) else np.inf
        if d0<1.e-9:return None
        if tuple(key) in self.rows:return self.rows[tuple(key)]
        if not len(self.anywins):return None
        # Use risk relative to actual neutral paid/missed neighbors. Require local
        # confirmation for the chosen direction and do not treat other live actions as labels.
        df=float(np.min(distance(self.neutral_fails,key)))
        if d0<.88*df:return None
        top=0.;chosen=None
        for j,(X,Y) in self.bank.items():
            if not np.any(Y==1):continue
            d=distance(X,key);dp=float(np.min(d[Y==1]));dn=float(np.min(d[Y<0])) if np.any(Y<0) else np.inf
            if dp>.58 or dp>1.05*d0 or dp>.87*dn:continue
            w=np.exp(-5*d*d);gain=float(w@Y/(.45+w.sum()))
            strength=gain-.16*dp
            if strength>max(top,.12):chosen=j;top=strength
        return chosen


def full(job):
    stage,entry,role,package,expect=job
    lib=np.asarray(package["library"])
    with physics(entry["card"],entry["shot"],entry["law"]) as run:
        p=Player(package["paid"],package["roles"][role]) if role in ROLES else None
        visit=run.finish(p.pick if p is not None else lambda _:None,lib,short=(stage=="lifetime"))
    retention=None
    if expect is not None:
        z=thin(visit)
        retention=dict(exact_actions=z["actions_sha"]==expect["actions_sha"],
                       exact_events=z["events_sha"]==expect["events_sha"],
                       expected_opening=expect["first"])
    return dict(id=entry["id"],band=entry["card"].get("width_band","standard"),role=role,
                retention=retention,**visit)


def run(stage,cores,roles):
    plan=seal();baseline_only=(stage=="held" and roles==["base"])
    if baseline_only:
        package=dict(library=plan["library"]); pin=_hash(PLAN)
    else:
        package=_read(MODEL);pin=_hash(MODEL)
        if package["practice"]!=_hash(PRACTICE):raise ValueError("Acquired data has changed")
    if stage=="held":
        rows=[(dict(id=c["id"],card=c,shot=plan["held"]["shots"][str(c["id"])],law="graded"),a,None)
              for c in plan["held"]["assessment"] for a in roles]
    else:
        phys=_read(PRACTICE);entry={z["id"]:z for z in plan["chronological"]+plan["known_paid"]}
        rows=[(entry[r["id"]],a,next(t for t in r[a]["trials"] if t["option"]==r[a]["acquired"])) for a in roles if a in ROLES
              for r in phys["misses"] if r[a]["acquired"] is not None]
        # Advance more than one paid receipt if old opponents continued. Strictly
        # verify the learned field did not change its known paid first-receipt prefix.
        rows.extend((entry[r["id"]],a,r["base"]) for r in phys["paid"] if r["key"] is not None
                    for a in roles if a in ROLES)
    # Separate role job files permit interruption, independent sharding, and no concurrent writes.
    path=ROOT/(stage+"-"+"-".join(roles)+".json.gz")
    out=_read(path) if path.exists() else dict(model=pin,rows=[])
    if out["model"]!=pin:raise ValueError("Changed frozen player")
    done={(r["id"],r["role"]):r for r in out["rows"]}
    jobs=[(stage,ent,a,package,witness) for ent,a,witness in rows if (ent["id"],a) not in done]
    if not jobs:return
    with get_context("spawn").Pool(len(cores),initializer=worker,initargs=(cores,)) as pool:
        for r in pool.imap_unordered(full,jobs,chunksize=1):
            done[r["id"],r["role"]]=r
            out["rows"]=[done[ent["id"],a] for ent,a,_ in rows if (ent["id"],a) in done]
            _write(path,out)
            print(stage,len(done),r["id"],r["role"],r["choice"],r["first"]["reward"],
                  None if r["grade"] is None else r["grade"]["own"],flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("stage",choices=("seal","learn","held","lifetime"))
    p.add_argument("--cores",nargs="+",type=int,default=[3])
    p.add_argument("--roles",nargs="+",choices=("base",*ROLES),default=["base",*ROLES])
    q=p.parse_args()
    if q.stage=="seal":
        a=seal(); print("Sealed",len(a["chronological"]),len(a["known_paid"]),len(a["held"]["assessment"]))
    elif q.stage=="learn":learn(q.cores[0])
    else:run(q.stage,q.cores,q.roles)
