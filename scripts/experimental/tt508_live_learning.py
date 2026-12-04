"""Optional branchless practice and frozen whole-stream tests of TT508's learned choice."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import tt508_received_choice as s, tt508_choice_fit as fit
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

base=s.base
phase=s.phase
old=phase.incumbent
match=old.match
ROOT=s.ROOT
LIVE=ROOT/"live-protocol.json"
COURSE=ROOT/"online-course.json.gz"
END=ROOT/"online-end.json"
ROLES=("residual","phased","independent","before","after")
SEED=5089051
KEEP=(1,3,4,7,9,13,19)


def seal():
    if LIVE.exists():
        p=_read(LIVE)
        if any(_hash(Path(f))!=h for f,h in p["pins"].items()):
            raise ValueError("Changed sealed live allocation or selector")
        return p
    f=_read(fit.MODEL)
    if not f["advance"]:
        raise ValueError("The frozen release-excluded policy did not qualify to play")
    pool,raw=match.measured()
    _,_,seeds,deny,bounds,_=pool.reference.candidate_pool()
    g=base.source.G
    paths=set(g.manifests(before=1000))
    for d in ROOT.parent.glob("tt[45][0-9][0-9]_*"):
        for k in ("*plan.json","**/protocol.json","*allocation.json","*starts.json",
                  "**/streak-*.json.gz","**/stream-*.json.gz"):
            paths.update(d.glob(k))
    for p in paths:
        for r in g.fresh.records(_read(p)):
            i=r.get("id",r.get("release"))
            if isinstance(i,int):
                deny.add(i)
            seeds.update(r[k] for k in ("seed","reply_seed") if isinstance(r.get(k),int))
    def key(i):
        return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    seen={key(i) for i in deny if i in raw}
    rng=np.random.default_rng(SEED)
    ids=[]
    for i in rng.permutation(sorted(i for i in pool.eligible(raw,deny,bounds) if i%16==1)):
        i=int(i);p=key(i)
        if p in seen:continue
        ids.append(i);seen.add(p)
        if len(ids)==72:break
    if len(ids)<40:raise ValueError("Insufficient disjoint real measured releases")
    def seed():
        while (i:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(i);return i
    def make(i,j):
        return dict(pool.card(i,"full",j,seed()),index=j,opening="random",profile="reach",
                    exposure=("compact","lateral")[j%2],reply_seed=seed())
    a=[make(i,j) for j,i in enumerate(ids[:12])]
    b=[make(i,j) for j,i in enumerate(ids[12:24])]
    files=[Path(__file__),fit.MODEL,Path(fit.__file__),s.PLAN,phase.PLAN,phase.WEIGHTS,old.PLAN,
           base.ROOT/"held-10151-residual.json.gz",phase.ROOT/"retention"/"protocol.json"]
    p=dict(pins={str(f):_hash(f) for f in files},seed=SEED,assessment=b,practice=a,retention=KEEP,
           continuation_ids=ids[24:],shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in a+b},
           method="Twelve new chronological physically played training points, with an eighteen percent "
             "complementary probe probability per eligible actual receive, then freeze. Log the factual "
             "chosen action, public reward and exact propensity; unreturned available balls are faults "
             "and no feed yields no update. No state restore or other action evaluation in training or play. "
             "Compare pure TT487, pure TT503, same-information independent payoff, contrast before and "
             "after learning on twelve unopened complete TT478 streaks, with standard win-carry. "
             "Run before/after on three historical long regressions and four historically repaired openings "
             "not used in fit. Pure archived physical results on those starts are the matched controls.")
    _write(LIVE,p)
    return p


class Router:
    """Two public observers, one real action. Official reward only on an actual offer."""
    def __init__(self,rule,train,rng):
        self.pupils=s.new_actors()
        self.gate=s.Gate()
        self.rule,self.train,self.rng=rule,train,rng
        self.seen,self.final=0,0
        self.selected=0
        self.pending={}
        self.observed_rows=[]

    def command(self,x,q,ref,stride,lo,hi):
        options=tuple(a.command(x,q,ref,stride,lo,hi) for a in self.pupils)
        if self.gate.open(x):
            expected=self.seen if self.seen>self.final else self.seen+1
            if expected not in self.pending:
                feature=s.conditions(ref,q,x,options)
                use,v,Q=self.rule.choice(feature)
                pB=.18+.64*use if self.train else float(use)
                chosen=int(self.rng.random()<pB) if self.train else use
                self.pending[expected]=dict(index=expected,feature=feature.tolist(),predicted=v,
                      propensity=pB if chosen else 1.-pB,action=chosen,selected_without_probe=use,Q=Q)
                self.selected=chosen
        return options[self.selected]

    def close(self,reward):
        if self.seen<=self.final:
            return
        self.final=self.seen
        z=self.pending.get(self.seen)
        if z is not None:
            z.update(received=True,reward=reward)
            self.observed_rows.append(z)
            if self.train:
                self.rule.observe(z["feature"],z["action"],z["propensity"],reward,z["Q"])
        self.selected=0

    def score(self,events):
        for e in events:
            if e["kind"]=="legal_return":
                if e["side"]==-1:
                    self.seen+=1
                else:
                    self.close(1.)
            elif e["kind"]=="point" and e["winner"]==-1:
                self.close(0.)


def native(c,shot,role,rule=None,train=False,rng=None):
    world=base.source.motor.WORLD[0][0]
    exchange=world.exchange
    state=[]
    def factory(name):
        a=(base.Player("residual") if role=="residual" else phase.Player("phased") if role=="phased"
           else Router(rule,train,rng))
        state.append(a)
        return a
    def scored(*args,**kwargs):
        r=exchange(*args,**kwargs)
        if isinstance(state[0],Router):
            state[0].score(r[-1]["events"])
        return r
    with (patch.object(world,"exchange",scored),patch.object(base.source,"far",base.local.partner),
          patch.object(base.local.court.actor,"Player",factory)):
        record=base.local.court.native(c,shot,role)["record"]
    if not np.array_equal(record["public_demonstration"][0]["q"],_read(base.source.PLAN)["ready"]):
        raise ValueError("Wrong encoder posture at physical reset")
    a=state[0]
    obs=a.observed_rows if isinstance(a,Router) else []
    if isinstance(a,Router):
        p=rally_outcomes(record["events"])
        if any(z["reward"]!=p[z["index"]-1]["reward"] for z in obs):
            raise ValueError("Observed reward did not correspond to this actual receive")
    return dict(actions=record["actions"],events=record["events"],
                placements=record["placements"],credits=obs)


def sentinel(stage):
    c=next(x for x in base.seal()["held"] if x["id"]==10151)
    r=native(c,base.seal()["shots"]["10151"],"residual")
    known=_read(base.ROOT/"held-10151-residual.json.gz")
    hashes={k:digest_json(r[k])==digest_json(known["commands" if k=="actions" else k])
            for k in ("actions","events","placements")}
    if not all(hashes.values()):
        raise ValueError("Reference native player or setup changed")
    _write(ROOT/f"live-sentinel-{stage}.json",hashes)


def practice(core):
    plan=seal()
    base.source.motor.worker([core])
    learned=_read(fit.MODEL)["parameters"]
    bank=_read(COURSE) if COURSE.exists() else dict(plan=_hash(LIVE),points=[],delta=None,n=0)
    if bank["plan"]!=_hash(LIVE):
        raise ValueError("Mismatched live course")
    rule=fit.Learner(learned,"contrast",bank["delta"])
    rule.n=bank["n"]
    sentinel("practice-before")
    for i,c in enumerate(plan["practice"]):
        if i<len(bank["points"]):continue
        shot=plan["shots"][str(c["id"])]
        game=native(c,shot,"contrast",rule,True,np.random.default_rng([SEED,i]))
        if not any(e["kind"] in ("point","let") for e in game["events"]):
            raise ValueError("Incomplete chronological point")
        bank["points"].append(dict(card=c,shot=shot,**game))
        bank.update(delta=rule.delta.tolist(),n=rule.n)
        _write(COURSE,bank)
        print("online",i,c["id"],sum(r["legal"] for r in rally_outcomes(game["events"])),rule.n,flush=True)
    sentinel("practice-after")
    _write(END,dict(plan=_hash(LIVE),delta=rule.delta.tolist(),n=rule.n,source=_hash(COURSE)))


def path(i,role,old=False):
    return ROOT/("retained" if old else "held")/f"streak-{i:02d}-{role}.json.gz"


def stream(i,role,plan,learned,end,older=False):
    file=path(i,role,older)
    pin=_hash(LIVE)
    d=_read(file) if file.exists() else dict(plan=pin,role=role,complete=False,returns=0,points=[])
    if d["plan"]!=pin or d["role"]!=role:raise ValueError("Changed frozen native stream")
    count=match.verify_stream(d,plan,i)
    rule=fit.Learner(learned,"independent" if role=="independent" else "contrast",
                     end["delta"] if role=="after" else None)
    while not d["complete"]:
        j=len(d["points"])
        c,shot=match.serve(plan,i,j)
        actual=native(c,shot,role,rule,False,np.random.default_rng(0))
        live=match.PointCounter(count)
        live.observe(actual["events"])
        pay=live.finish()
        count=pay["closing_count"]
        d["points"].append(dict(point_index=j,card=c,shot=shot,**actual,**pay))
        d.update(complete=pay["reason"]=="arm_fault",returns=count)
        match.verify_stream(d,plan,i)
        _write(file,d)
        print("retained" if older else "held",i,c["id"],role,count,pay["reason"],flush=True)


def report():
    p=seal()
    result={}
    for old_panel,ids in ((False,range(len(p["assessment"]))),(True,KEEP)):
        rows=[]
        for i in ids:
            roles=(("residual","phased","before","after") if old_panel else ROLES)
            got={}
            for name in roles:
                if name=="residual" and old_panel:
                    f=old.ROOT/f"streak-{i:02d}-residual.json.gz"
                elif name=="phased" and old_panel:
                    f=phase.ROOT/"retention"/f"streak-{i:02d}-phased.json.gz"
                else:
                    f=path(i,name,old_panel)
                d=_read(f)
                p0=d["points"][0]
                served=p0["placements"]["delivered"]
                credits=[z for a in d["points"] for z in rally_outcomes(a["events"])]
                got[name]=dict(points=len(d["points"]),returns=d["returns"],offered=bool(served),
                    opening=bool(served and served[0]["near_landed"]),
                    powered=sum(z["powered"] for z in credits),winners=sum(z["won_on_return"] for z in credits),
                    switched=sum(z["action"] for a in d["points"] for z in a.get("credits",[])))
            rows.append(dict(index=i,id=p0["card"]["id"],roles=got))
        by_role={}
        for name in roles:
            v=[r["roles"][name]["returns"] for r in rows]
            by_role[name]=dict(scores=v,median=median(v),total=sum(v),zero=v.count(0),
                opens=sum(r["roles"][name]["opening"] for r in rows),
                offered=sum(r["roles"][name]["offered"] for r in rows))
        result["old" if old_panel else "held"]=dict(rows=rows,by_role=by_role)
    _write(ROOT/"live-results.json",result)


def play(core):
    p=seal()
    end=_read(END)
    if end["source"]!=_hash(COURSE):
        raise ValueError("Chronological learning record changed")
    bank=_read(fit.MODEL)["parameters"]
    (ROOT/"retained").mkdir(exist_ok=True);(ROOT/"held").mkdir(exist_ok=True)
    base.source.motor.worker([core])
    sentinel("held-before")
    for i in range(len(p["assessment"])):
        for role in ROLES:
            stream(i,role,p,bank,end)
    for i in KEEP:
        for role in ("before","after"):
            stream(i,role,old.seal(),bank,end,older=True)
    sentinel("held-after")
    report()


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("seal","practice","play","report"))
    a.add_argument("--core",type=int,default=3)
    d=a.parse_args()
    globals()[d.mode](d.core) if d.mode in ("practice","play") else globals()[d.mode]()
