"""Sensor-only integration on independent, complete ordinary native points."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt126_reversal_capture as capture
from . import tt126_far_reversal as detector
from . import tt107_resume_interception as inherited
from .tt31_curriculum import opening_candidates,card
from .tt29_vision import Flight
from .tt37_opponent import draw
from .tt4_transfer_trial import _hash,_read,_write

ROOT=capture.ROOT
PLAN=ROOT/"games.protocol.json"
OUT=ROOT/"games.json.gz"
RAW=capture.base
COURSE=inherited.course
SEASON=inherited.season
FEEDS=Path("/tmp/tt25-rallies.json")
STOCK_OPTICS=RAW.LearnedOptics


class PublicReadout:
    def __init__(self,tracker,checkpoint,conf):
        self.base=STOCK_OPTICS(tracker,checkpoint)
        self.tracker=self.base.tracker;self.filter=self.base.filter; self.rig=self.tracker.rig
        self.latest=None;self.evidence=detector.Detector(conf);self.last=None;self.stable=False
        self.intervals=[];self.edits=0

    def observe(self,now,frames,q):
        self.latest=normal=self.base.observe(now,frames,q)
        x=None if normal is None or now-normal.time>=.105 or normal.rms>=2.4 or normal.depth_sigma>=.16 else np.r_[*normal.advance(now)]
        if x is not None and x[4]>.9:self.last=None;self.stable=False
        if x is not None and x[4]<-1.3 and (self.last is None or normal.time>self.last[0]+1e-8):
            if (self.last is not None and normal.time-self.last[0]<=.089
                and np.linalg.norm(x[3:]-self.last[1][3:])<1.45):
                self.stable=True
            self.last=(normal.time,x)
        z,begin=self.evidence.update(now,capture.centers(frames,self.rig))
        if z is None or self.stable:return self.latest
        if begin:self.intervals.append(dict(time=now,p=z[:3].tolist(),v=z[3:].tolist(),standard=None if x is None else x.tolist()))
        self.edits+=1; self.latest=Flight(z[:3],z[3:],now,.13*float(np.linalg.norm(z[3:])),1.4,.024,4,False)
        return self.latest


def freeze(feeds):
    p=_read(capture.PLAN); prior=_read(inherited.CARRY)
    banned=set(p["source_ids"])|{c["id"] for c in prior["cards"][:len(prior["rows"])]}
    for f in (RAW.BANK,COURSE.PRACTICE):
        banned.update(r["card"]["id"] for r in _read(f.with_suffix(".json"))["practice"])
    rng=np.random.default_rng(12652991); q=[s["id"] for s in opening_candidates(RAW.measured_launches(feeds)) if s["id"] not in banned]
    cards=[dict(card(int(k),"full",i,int(rng.integers(1,2**30))),profile="reach",opening="random",
                reply_seed=int(rng.integers(1,2**30))) for i,k in enumerate(rng.permutation(q)[:6])]
    d=dict(clock_roster=_hash(capture.PLAN),prior=_hash(inherited.CARRY),seed=12652991,cards=cards,feed=_hash(feeds),
           cap=240,rule="Independent normal six measured launches, only exact early RGB-estimate substitution differs. One physical point per card. Same frozen inherited bank, no changes to motor policy, camera cadence, opponent profile, any judge, or robot plant. All zero matches count.")
    if PLAN.exists():
        if _read(PLAN)!=d:raise ValueError("Changed newly frozen native course")
    else:_write(PLAN,d)
    print("separate real game cards",[c["id"] for c in cards],flush=True)


def permit():
    d=_read(detector.REPORT)
    support=_read(ROOT/"motor-support.json")["counts"]
    a=d["summary"]["standard"];b=d["summary"]["augmented"];q=d["summary"]["segmented"]
    return (a["censored_mean_ms"]-b["censored_mean_ms"]>=16.6 and q["false_starts"]<=a["false_starts"]
            and q["duplicate_starts"]==0 and support.get("new_reliable_with_motor_support",0)>=4)


def run(feeds):
    plan=_read(PLAN); p=_read(detector.MODEL); prior=_read(inherited.CARRY)
    if (plan["clock_roster"]!=_hash(capture.PLAN) or plan["prior"]!=_hash(inherited.CARRY) or plan["feed"]!=_hash(feeds)):
        raise ValueError("Changed untouched TT126 course")
    if not permit():
        print("Held timing/false-start/motor support gate did not license real games",flush=True);return
    cfg=p["win"]["config"];ready=np.array(_read(capture.PLAN)["ready"])
    shots=RAW.measured_launches(feeds); draft=dict(protocol=_hash(PLAN),optical=_hash(detector.MODEL),rows=[])
    if OUT.exists():
        old=_read(OUT)
        if any(old[k]!=v for k,v in draft.items() if k!="rows"):raise ValueError("Changed sole tested optic")
        draft=old
    with np.load(RAW.BANK) as z:raw=RAW.DeepField(z,"local")
    ids={c["id"] for c in plan["cards"]};rank=SEASON.fresh.shot.Coverage(_read(SEASON.fresh.RISK))
    with capture.enabled(),RAW.centered(ready):
        a=RAW.arena();cam,rig,stride,lo,hi=RAW.resources(a)
        with patch.object(RAW,"Fragments",lambda b,e:COURSE.Carried(b,e,practice=[COURSE.PRACTICE],held=ids)):
            control=SEASON.Player(RAW.BANK,raw,variant="elastic",budget=28,coverage=rank)
        try:
            COURSE.resume(control,inherited.CARRY.with_suffix("").with_suffix(".npz"),
                          dict(prior,rows=[None]*prior["parent_serial"]+prior["rows"]))
            for c in plan["cards"][len(draft["rows"]):]:
                arms={}
                for k in ("standard","early"):
                    made=[]
                    def f(tracker,checkpoint):
                        obs=PublicReadout(tracker,checkpoint,cfg);made.append(obs);return obs
                    n=a.launches
                    with patch.object(RAW,"LearnedOptics",f if k=="early" else STOCK_OPTICS):
                        r=RAW.play(a,cam,rig,stride,lo,hi,ready,c,shots[c["id"]],raw,control,COURSE.OPTIC,"frozen",240,0)
                    if (a.launches!=n+1 or r["memory"]["before"]!=r["memory"]["after"] or
                       any(v["draw"]!="random" or v["target"]!=list(draw(c,j,"random",None)[0])
                           for j,v in enumerate(r["placements"]["requested"]))):
                        raise ValueError("Native opponent, uninterrupted launch or frozen bank changed")
                    if made:r.update(early_intervals=made[0].intervals,early_exposures=made[0].edits)
                    arms[k]=r
                draft["rows"].append(dict(card=c,arms=arms));draft["complete"]=len(draft["rows"])==len(plan["cards"])
                _write(OUT,draft)
                print("normal",c["id"],[(k,v["score"]["learner"],v.get("early_exposures",0)) for k,v in arms.items()],flush=True)
        finally:control.close();cam.close();a.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("plan","run"));p.add_argument("--feeds",type=Path,default=FEEDS)
    a=p.parse_args();freeze(a.feeds) if a.mode=="plan" else run(a.feeds)
