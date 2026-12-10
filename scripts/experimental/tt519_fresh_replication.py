"""Prospective full-streak replication of TT518 on previously unused measured starts."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import numpy as np

from . import tt518_decision_state as candidate
from . import tt514_flight_margin as court
from . import tt503_factored_servo as stock
from . import tt510_court_runtime as speed
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write, _hash

ROOT=Path("artifacts/tt519_fresh_replication")
PLAN=ROOT/"protocol.json"
SEED=5191210


def seal():
    ROOT.mkdir(exist_ok=True)
    pins={str(path):_hash(path) for path in
          (Path(__file__),Path(candidate.__file__),Path(court.__file__),candidate.PLAN,stock.PLAN,stock.WEIGHTS)}
    if PLAN.exists():
        out=_read(PLAN)
        if out["pins"]!=pins:raise ValueError("Frozen evaluation changed")
        return out
    pool,raw=court.match.measured()
    _,_,seeds,deny,bounds,_=pool.reference.candidate_pool()
    history=stock.base.source.G
    manifests=set(history.manifests(before=1000))
    for d in ROOT.parent.glob("tt[45][0-9][0-9]_*"):
        if d==ROOT: continue
        for pat in ("**/protocol.json","*starts.json","*plan.json","*allocation*.json",
                    "**/streak-*.json.gz","**/stream-*.json.gz","fresh-??-initial.json.gz"):
            manifests.update(d.glob(pat))
    for f in manifests:
        info=_read(f)
        if isinstance(info,dict):
            for field in ("continuation_ids",):
                reserved=info.get(field)
                if isinstance(reserved,list) and len(reserved)<=256:
                    deny.update(v for v in reserved if isinstance(v,int))
        for r in history.fresh.records(info):
            i=r.get("id",r.get("release"))
            if isinstance(i,int): deny.add(i)
            seeds.update(r[k] for k in ("seed","reply_seed") if isinstance(r.get(k),int))
    def fingerprint(i):
        return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    seen={fingerprint(i) for i in deny if i in raw}
    rng=np.random.default_rng(SEED)
    eligible=sorted(i for i in pool.eligible(raw,deny,bounds) if i%16==6)
    selected=[]
    for value in rng.permutation(eligible):
        i=int(value); sig=fingerprint(i)
        if sig not in seen:
            selected.append(i);seen.add(sig)
        if len(selected)==56:break
    if len(selected)<40:raise ValueError("Insufficient unplayed distinct measured shots")
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(s);return s
    cards=[dict(pool.card(i,"full",j,seed()),index=j,opening="random",profile="reach",
                exposure=("compact","lateral")[j%2],reply_seed=seed()) for j,i in enumerate(selected[:24])]
    out=dict(assessment=cards,shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in cards},
             seed=SEED,continuation_ids=selected[24:],pins=pins,
             decision="Two fixed policies. Open iff TT518 raises the median over TT503 on all 12 TT506 fresh "
                      "development streams without additional immediate faults, and retains all six original "
                      "paid openings from the reused retention set. Record every complete preassigned fresh "
                      "stream, compact/lateral split, faults, replies and native longest witness if promising. "
                      "No selection or refitting on the 24. No score from reused trajectories counts here.")
    _write(PLAN,out);return out


def run(core,role):
    plan=seal()
    dev=_read(candidate.ROOT/"results.json")
    a=np.asarray(dev["fresh"]); b=np.asarray(dev["retention"])
    if len(a)!=12 or len(b)!=6:raise ValueError("Incomplete development check")
    if not (median(a[:,3])>median(a[:,1]) and sum(a[:,3]==0)<=sum(a[:,1]==0) and np.all(b[:,3]>0)):
        print("Closed by original development rule");return
    with speed.fast_court():
        stock.base.source.motor.worker([core])
        ref=court.play(0,stock.Player,candidate.prior.seal())
        old=_read(candidate.prior.ROOT/"fresh"/"streak-00-phased.json.gz")
        if (ref["returns"]!=old["returns"] or len(ref["points"])!=len(old["points"])
            or any(digest_json(p[k])!=digest_json(q[k]) for p,q in zip(ref["points"],old["points"])
                   for k in ("events","actions","placements"))): raise ValueError("Sentinel failed")
        for i in range(len(plan["assessment"])):
            f=ROOT/f"streak-{i:02d}-{role}.json.gz"
            if f.exists():
                r=_read(f)
                if r["protocol"]!=_hash(PLAN):raise ValueError("Stale policy")
                court.match.verify_stream(r,plan,i)
                continue
            r=court.play(i,stock.Player if role=="incumbent" else candidate.Player,plan)
            r.update(protocol=_hash(PLAN),role=role);_write(f,r)
            print(i,role,r["returns"],flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["seal","incumbent","decision"]);p.add_argument("--core",default=0,type=int)
    args=p.parse_args()
    if args.action=="seal":seal()
    else:run(args.core,args.action)
