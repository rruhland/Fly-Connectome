"""Independent win-carry comparison of three direct actors under qualified TT478."""
from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import tt487_teacher_residual as student, tt462_streak_match as match
from . import tt462_streak_witness as native, tt478_short_qualification as qualification
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path("artifacts/tt489_direct_streaks")
PLAN=ROOT/"protocol.json"
ROLES=("direct","raw","residual")


def seal():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        plan=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in plan["pins"].items()):
            raise ValueError("Different registered direct policy or opponent")
        return plan
    stats=_read(qualification.ROOT/"qualification-results.json")
    if not(stats["enough_and_observed_rate"] and stats["variation_retained"]):
        raise ValueError("Unqualified opponent")
    pool,raw=match.measured()
    _,_,seeds,used,limits,_=pool.reference.candidate_pool()
    g=student.source.G
    manifests=set(g.manifests(before=489))
    for folder in ROOT.parent.glob("tt4[345678][0-9]_*"):
        if folder==ROOT:continue
        for glob in ("*plan.json","*starts.json","**/protocol.json","*allocation.json","native.protocol.json"):
            manifests.update(folder.glob(glob))
    for path in sorted(manifests):
        for r in g.fresh.records(_read(path)):
            idx=r.get("id",r.get("release"))
            if isinstance(idx,int):used.add(idx)
            seeds.update(r[k] for k in ("seed","reply_seed") if isinstance(r.get(k),int))
    def fingerprint(idx):return digest_json({k:v for k,v in pool.rotate(raw[idx]).items() if k!="id"})
    seen={fingerprint(idx) for idx in used if idx in raw}
    rng=np.random.default_rng(4891204)
    candidates=sorted(pool.eligible(raw,used,limits))
    rng.shuffle(candidates)
    ids=[]
    for i in candidates:
        f=fingerprint(i)
        if f not in seen:
            ids.append(i);seen.add(f)
        if len(ids)>=184:break
    if len(ids)<64:raise ValueError("Insufficient unseen measured releases")
    def draw_seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(s)
        return s
    cards=[dict(pool.card(idx,"full",j,draw_seed()),index=j,opening="random",profile="reach",
                exposure=("compact","lateral")[j%2],reply_seed=draw_seed()) for j,idx in enumerate(ids[:24])]
    pins=[Path(__file__),student.PLAN,student.ROOT/"residual.npz",student.source.MP.BANK,
          match.checkpoint("carried"),Path(student.local.partner.__file__),
          qualification.ROOT/"qualification-results.json",qualification.ROOT/"qualification-native-audit.json"]
    plan=dict(seed=4891204,assessment=cards,continuation_ids=ids[24:],shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in cards},
              pins={str(f):_hash(f) for f in pins}, roles=ROLES,
              rules="With the same frozen acquired policy retain count across every won point; unplayed services/lets "
              "add zero, the first lost playable point ends the run. All starts played under all three roles. "
              "First point sampled independently from all known training and assessment manifests. Compare medians, "
              "zero streaks and actual continuation. These are transfer assessments of acquired checkpoints.")
    _write(PLAN,plan)
    return plan


def play(job):
    idx,role=job
    p=_read(PLAN)
    path=ROOT/f"streak-{idx:02d}-{role}.json.gz"
    data=_read(path) if path.exists() else dict(plan=_hash(PLAN),role=role,complete=False,points=[])
    if data["plan"]!=_hash(PLAN) or data["role"]!=role:raise ValueError("Changed stream on resume")
    count=match.verify_stream(data,p,idx)
    source=student.source
    court=source.motor.WORLD[0][0]
    exchange=court.exchange
    while not data["complete"]:
        leg=len(data["points"])
        c,s=match.serve(p,idx,leg)
        live=match.PointCounter(count)
        def observed(*args,**kwargs):
            z=exchange(*args,**kwargs)
            live.observe(z[-1]["events"])
            return z
        with patch.object(court,"exchange",observed),patch.object(source,"far",student.local.partner):
            if role=="direct":
                g=source.run_one((c,s,"direct"))["record"]
            else:
                with patch.object(student.local.court.actor,"Player",student.Player):
                    g=student.local.court.native(c,s,role)["record"]
        point=dict(point_index=leg,card=c,shot=s,actions=g["actions"],events=g["events"],placements=g["placements"],**live.finish())
        independent=native.update_count(count,native.native_stats(point["events"]))
        if independent["closing"]!=point["closing_count"] or independent["reason"]!=point["reason"]:
            raise ValueError("Independent referee disagreed with live counter")
        count=point["closing_count"]
        data["points"].append(point)
        data.update(complete=point["reason"]=="arm_fault",returns=count)
        match.verify_stream(data,p,idx)
        _write(path,data)
    return idx,role,count


def report():
    plan=seal()
    totals={}
    panel=[]
    for i,c in enumerate(plan["assessment"]):
        row=dict(id=c["id"],roles={},exposure=c["exposure"])
        for role in ROLES:
            d=_read(ROOT/f"streak-{i:02d}-{role}.json.gz")
            if not d["complete"] or d["plan"]!=_hash(PLAN):raise ValueError("Incomplete or stale comparison")
            count=match.verify_stream(d,plan,i)
            row["roles"][role]=dict(returns=count,point_scores=[len(r["counted_times"]) for r in d["points"]],
                                    endings=[r["reason"] for r in d["points"]])
        panel.append(row)
    for role in ROLES:
        values=[r["roles"][role]["returns"] for r in panel]
        totals[role]=dict(total=sum(values),median=median(values),zero=values.count(0),max=max(values),scores=values)
    _write(ROOT/"results.json",dict(roles=totals,rows=panel,plan=_hash(PLAN)))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("seal","run","report"))
    parser.add_argument("--cores",type=int,nargs="+",default=[2,4])
    args=parser.parse_args()
    plan=seal()
    if args.mode=="run":
        jobs=[(i,r) for i in range(24) for r in ROLES]
        with get_context("spawn").Pool(len(args.cores),initializer=match.motor.worker,initargs=(args.cores,)) as workers:
            for idx,r,value in workers.imap_unordered(play,jobs,chunksize=1):
                print(idx,r,value,flush=True)
        report()
    elif args.mode=="report":report()
