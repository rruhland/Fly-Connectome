"""Play one uninterrupted arm-return streak across the opponent's lost points."""
from argparse import ArgumentParser
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import tt458_earned_policy as carried
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

motor=carried.motor
ROOT=Path("artifacts/tt462_return_streaks")
PLAN=ROOT/"protocol.json"
SEED=4621203


class PointCounter:
    """Receive public score events in order, carrying the previous score at service."""
    def __init__(self,opening_count):
        if type(opening_count) is not int or opening_count < 0:
            raise ValueError("Invalid carried return count")
        self.opening_count=opening_count
        self.offers=0
        self.waiting=False
        self.times=[]
        self.terminal=None

    @property
    def count(self):
        return self.opening_count+len(self.times)

    def observe(self,events):
        for e in events:
            kind=e["kind"]
            if self.terminal is not None:
                if kind in ("legal_return","let","point","timeout"):
                    raise ValueError("Second point or score before a new serve")
                continue
            if kind=="legal_return":
                if e["side"]==-1:
                    if self.waiting:raise ValueError("Consecutive far deliveries without an intervening arm return")
                    self.offers+=1
                    self.waiting=True
                elif self.waiting and e["side"]==1:
                    self.times.append(float(e["time"]))
                    self.waiting=False
            elif kind in ("point","let","timeout"):
                self.terminal={k:e[k] for k in ("kind","winner","reason","time","step") if k in e}

    def finish(self):
        t=self.terminal
        if t is None or t["kind"]=="timeout":
            raise ValueError("Unresolved native point; streak is incomplete")
        if t["kind"]=="let":
            if self.offers or self.times:raise ValueError("Unexpected let after a playable delivery")
            reason="let"
        elif t.get("winner") not in (-1,1):
            raise ValueError("Native point has no recognized winner")
        elif not self.offers:
            reason="no_playable_feed"
        elif t["winner"]==1:
            reason="opponent_miss"
        elif t["winner"]==-1:
            reason="arm_fault"
        else:
            raise ValueError("Native point has no recognized winner")
        return dict(opening_count=self.opening_count,closing_count=self.count,
                    counted_times=self.times,offers=self.offers,reason=reason,terminal=t)


def checkpoint(role):
    return motor.T.b.BASE if role=="g5" else carried.lesson.MODEL


def seal():
    if PLAN.exists():return _read(PLAN)
    ROOT.mkdir(exist_ok=True)
    base=carried.prior.seal(ROOT/"first-starts.json",checkpoint("carried"),SEED,14,462)
    old=_read(motor.T.ROOT/"held-plan.json")
    example=next(c for c in old["assessment"] if c["id"]==14209)
    pool=motor.C.mixed.h.old.base.low.pool
    raw=pool.measured_launches(motor.G.FEEDS)
    _,_,_,deny,limits,_=pool.reference.candidate_pool()
    for folder in ROOT.parent.glob("tt4[3456][0-9]_*"):
        for f in set(folder.glob("*plan.json"))|set(folder.glob("*starts.json"))|set(folder.glob("**/protocol.json")):
            for z in motor.G.fresh.records(_read(f)):
                idx=z.get("id",z.get("release"))
                if isinstance(idx,int):deny.add(idx)
    deny.update(c["id"] for c in base["assessment"])
    ids=sorted(pool.eligible(raw,deny,limits))
    if len(ids)<24:raise ValueError("Insufficient distinct measured continuation serves")
    p=dict(assessment=base["assessment"],shots=base["shots"],seed=SEED,
           fixture=dict(card=dict(example,index=0,exposure="compact"),shot=old["shots"]["14209"]),
           continuation_ids=ids,feeds_sha256=_hash(motor.G.FEEDS),
           checkpoints={r:_hash(checkpoint(r)) for r in ("g5","carried")},
           first_plan_sha256=_hash(ROOT/"first-starts.json"),
           rule="Fresh launches start at zero. Count each legally landed arm return after an actual opponent delivery "
                "once. Carry the count across a won point; unplayed serves and lets earn zero and re-serve. "
                "End at the first lost playable point. Each next serve and its opponent seed come from the "
                "preassigned stream; all native points and counts are retained. Percentiles use complete streaks.")
    _write(PLAN,p)
    return p


@lru_cache(maxsize=1)
def measured():
    pool=motor.C.mixed.h.old.base.low.pool
    return pool,pool.measured_launches(motor.G.FEEDS)


def serve(plan,stream,index):
    start=plan["fixture"]["card"] if stream=="witness" else plan["assessment"][int(stream)]
    if index==0:
        shot=plan["fixture"]["shot"] if stream=="witness" else plan["shots"][str(start["id"])]
        return start,shot
    rng=np.random.default_rng([plan["seed"],0 if stream=="witness" else int(stream)+1,index])
    i=int(rng.choice(plan["continuation_ids"]))
    pool,raw=measured()
    c=dict(pool.card(i,"full",index,int(rng.integers(1,2**30))),opening="random",profile="reach",
           exposure=start["exposure"],reply_seed=int(rng.integers(1,2**30)),index=index)
    return c,pool.rotate(raw[i])


def stream_path(stream):
    return ROOT/("witness.json.gz" if stream=="witness" else f"streak-{int(stream):02d}.json.gz")


def play_one(world,card,shot,role,opening_count):
    counter=PointCounter(opening_count)
    arena=world[0];exchange=arena.exchange
    def observe(*args,**kwargs):
        action=exchange(*args,**kwargs)
        counter.observe(action[-1]["events"])
        return action
    with patch.object(arena,"exchange",observe):
        if role=="g5":
            with patch.object(motor.T.b,"draw",motor.draw),patch.object(motor.C.core,"draw",motor.draw):
                game=motor.T.point(world,card,shot,motor.ENTRY,"frozen","held",card["index"])
        else:
            field=carried.Player(_read(checkpoint(role)))
            actors=[]
            def build_actor(weights):
                actor=motor.Actor(weights,field if not actors else None)
                actors.append(actor)
                return actor
            with (patch.object(motor.T.b,"draw",motor.draw),
                  patch.object(motor.C.core,"draw",motor.draw),
                  patch.object(motor.T.b.old.course.old,"Feedback",build_actor)):
                game=motor.T.point(world,card,shot,motor.ENTRY,"cold","held",card["index"])
            if len(actors)!=2:
                raise ValueError("Direct controller and reference did not both initialize")
    score=counter.finish()
    public=rally_outcomes(game["events"])
    if len(public)!=counter.offers or game["score"]["learner"]!=len(counter.times):
        raise ValueError("Live counter disagrees with the public landing audit")
    if len(game["placements"]["delivered"])!=counter.offers:
        raise ValueError("Counted a missing delivery")
    return dict(card=card,shot=shot,actions=game["actions"],events=game["events"],
                placements=game["placements"],**score)


def verify_stream(data,plan,stream):
    count=0
    points=data["points"]
    for index,point in enumerate(points):
        card,shot=serve(plan,stream,index)
        replay=PointCounter(count)
        replay.observe(point["events"])
        score=replay.finish()
        if (point["card"]!=card or point["shot"]!=shot or point["point_index"]!=index or
                any(point[key]!=value for key,value in score.items())):
            raise ValueError("Stored point differs from its assigned serve or referee record")
        if score["reason"]=="arm_fault" and index!=len(points)-1:
            raise ValueError("Streak continued after an arm fault")
        count=score["closing_count"]
    complete=bool(points and points[-1]["reason"]=="arm_fault")
    if data["complete"]!=complete or data.get("returns",0)!=count:
        raise ValueError("Stored streak status disagrees with the referee record")
    return count


def run_stream(stream):
    plan=_read(PLAN)
    role="g5" if stream=="witness" else "carried"
    pins=dict(schema="TT462-consecutive-arm-returns-v1",role=role,stream=stream,plan_sha256=_hash(PLAN),
              checkpoint_sha256=plan["checkpoints"][role])
    if pins["checkpoint_sha256"]!=_hash(checkpoint(role)) or plan["feeds_sha256"]!=_hash(motor.G.FEEDS):
        raise ValueError("Checkpoint or measured serves changed")
    path=stream_path(stream)
    d=_read(path) if path.exists() else dict(**pins,points=[],complete=False)
    if any(d[k]!=v for k,v in pins.items()):raise ValueError("Changed stream on resume")
    count=verify_stream(d,plan,stream)
    if d["complete"]:
        return
    while True:
        n=len(d["points"])
        c,s=serve(plan,stream,n)
        p=play_one(motor.WORLD[0],c,s,role,count)
        count=p["closing_count"]
        d["points"].append(dict(point_index=n,**p));d["complete"]=p["reason"]=="arm_fault";d["returns"]=count
        _write(path,d)
        print(stream,n,c["id"],p["opening_count"],count,p["reason"],flush=True)
        if d["complete"]:return


def report():
    plan=_read(PLAN);rows=[]
    for i,card in enumerate(plan["assessment"]):
        d=_read(stream_path(i))
        if not d["complete"] or d["points"][0]["card"]!=card or d["plan_sha256"]!=_hash(PLAN):
            raise ValueError("Unfinished or stale panel")
        verify_stream(d,plan,i)
        points=d["points"]
        rows.append(dict(start=card["id"],exposure=card["exposure"],returns=d["returns"],
             per_point=[len(p["counted_times"]) for p in points],wins=sum(p["reason"]=="opponent_miss" for p in points),
             no_feeds=sum(p["reason"]=="no_playable_feed" for p in points),lets=sum(p["reason"]=="let" for p in points)))
    values=[r["returns"] for r in rows]
    _write(ROOT/"results.json",dict(rows=rows,median=median(values),maximum=max(values),zero=values.count(0),
           total=sum(values),points=sum(len(r["per_point"]) for r in rows),wins=sum(r["wins"] for r in rows),
           no_feeds=sum(r["no_feeds"] for r in rows),lets=sum(r["lets"] for r in rows)))


if __name__=="__main__":
    cli=ArgumentParser();cli.add_argument("mode",choices=("seal","witness","panel","grade"))
    cli.add_argument("--cores",type=int,nargs="+",default=[1]);args=cli.parse_args()
    p=seal()
    if args.mode=="witness":
        motor.worker(args.cores);run_stream("witness")
    elif args.mode=="panel":
        with get_context("spawn").Pool(len(args.cores),initializer=motor.worker,initargs=(args.cores,)) as workers:
            list(workers.imap_unordered(run_stream,range(len(p["assessment"])),chunksize=1))
        report()
    elif args.mode=="grade":report()
