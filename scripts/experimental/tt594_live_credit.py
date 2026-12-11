"""Run real closed-loop hit-only and miss-only credit against identical direct motor choices."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import process_time

from . import tt593_shared_points as reuse
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt594_live_credit")
PLAN = ROOT/"protocol.json"
S = reuse.study


def seal():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        return _read(PLAN)
    cfg=S.check()
    plan=dict(source=_hash(Path(__file__)),cache=_hash(Path(reuse.__file__)),actor=_hash(S.PLAN),bank=_hash(S.BANK),
              roles=["miss","paid"],roster_len=S.N,closing=S.LAST,deck=digest_json(cfg["deck"]),tickets=digest_json(cfg["tickets"]),
              design="Keep all prospectively assigned 72 chronological TT592 starts and the same last 24, ticket draws, initial "
                     "memory, six coupled direct motor fields and post-award control. Only the chosen actor's real paid or missed "
                     "settled visits respectively enter its live memory; no counterfactual candidates are awarded. Compare exact "
                     "no-exploration signed-prefix/actual-incoming repairs and losses with reset and one another; report denominators, "
                     "positive and negative cases, all games, closing games and old12. The independent source panel is unchanged; "
                     "these arms were added before inspecting closing-course outcomes. Equal physical response is eligible for "
                     "verified TT593 reuse if and only if the law and sealed starting state match, else run native.")
    _write(PLAN,plan)
    return plan


def path(role,stage,i):
    return ROOT/f"{stage}-{i:02d}-{role}.json.gz"


def simulate(role,stage,i,cfg,bank,memory,donor_role="reset"):
    if stage=="live":
        deck,k=cfg["deck"],i
        tickets=cfg["tickets"][i]
    else:
        deck,k=S.E.context(_read(S.E.PLAN),"retention",cfg["old"][i])
        tickets=[[False,0.]]*18
    f=path(role,stage,i)
    start=digest_json(memory)
    if f.exists():
        z=_read(f)
        if z["protocol"]!=_hash(PLAN) or z["starts"]!=start or not z["complete"]:
            raise ValueError("Incompatible saved learner lineage")
        return z
    dpath=S.output(stage,i,donor_role)
    source=_read(dpath) if dpath.exists() else None
    cache=reuse.PointCache(source,_hash(S.PLAN)) if source is not None and source["complete"] else None
    book=S.B.Memory(bank,memory)
    count=visits=0
    points=[]
    updates=[]
    accounting=[]
    elapsed=process_time()
    while True:
        j=len(points)
        card,shot=S.B.S.match.serve(deck,k,j)
        q=cache.try_point(card,shot,j,count,book,tickets,visits) if cache else None
        shared=q is not None
        if not shared:
            q=S.B.point(card,shot,j,count,book,tickets,visits)
        if q["reason"]=="timeout":
            raise ValueError("Native point censored")
        points.append(q)
        accounting.append(shared)
        a=q["settled"]
        if stage=="live" and a is not None and bool(a["legal"])==(role=="paid"):
            row=dict(a,stream=i)
            updates.append(row)
            book.live.append(row)
        visits+=int(q["visit"] is not None)
        count=q["closing_count"]
        if q["reason"]=="arm_fault":
            break
    z=dict(stage=stage,index=i,role=role,protocol=_hash(PLAN),starts=start,end=digest_json(book.live),
           points=points,returns=count,complete=True,updates=updates,reuse=accounting,
           donor=None if cache is None else dict(path=str(dpath),sha256=_hash(dpath)),
           run_cpu_s=process_time()-elapsed)
    S.E.verify(z,deck,k)
    _write(f,z)
    return z


def play(core,role):
    p=seal()
    if p["source"]!=_hash(Path(__file__)) or p["cache"]!=_hash(Path(reuse.__file__)) or p["actor"]!=_hash(S.PLAN):
        raise ValueError("Sealed learning protocol changed")
    S.B.S.C.worker([core])
    cfg=S.check()
    bank=_read(S.BANK)
    memory=[]
    for i in range(S.N):
        z=simulate(role,"live",i,cfg,bank,memory)
        memory.extend(z["updates"])
        if digest_json(memory)!=z["end"]:
            raise ValueError("Chronological memory failed to reproduce")
        print(role,i,z["returns"],len(memory),flush=True)
    _write(ROOT/f"final-{role}.json",dict(protocol=_hash(PLAN),memory=memory))
    for i in range(12):
        simulate(role,"old",i,cfg,bank,memory,donor_role="frozen")


def measure(games):
    scores=[z["returns"] for z in games]
    return dict(n=len(scores),legal=sum(scores),median=median(scores),zeros=scores.count(0),best=max(scores),
                reaches={k:sum(v>=k for v in scores) for k in (5,10,30,100)})


def report():
    result={}
    cfg=S.check()
    for stage,indices in (("live",range(S.N)),("closing",range(S.N-S.LAST,S.N)),("old",range(12))):
        key="old" if stage=="old" else "live"
        roles=["miss","paid","carry","frozen"]+([] if stage=="old" else ["reset"])
        summary={}
        for role in roles:
            files=[path(role,key,i) if role in ("miss","paid") else S.output(key,i,role) for i in indices]
            if all(x.exists() for x in files):
                summary[role]=measure([_read(f) for f in files])
        result[stage]=summary
    _write(ROOT/"whole-results.json",result)
    print(result)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("seal","play","report"));cli.add_argument("--core",type=int,default=1)
    cli.add_argument("--role",choices=("miss","paid"),default="miss")
    a=cli.parse_args()
    play(a.core,a.role) if a.stage=="play" else globals()[a.stage]()
