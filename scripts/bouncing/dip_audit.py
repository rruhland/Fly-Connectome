"""Replay camera marks on independent clocks, without opening a device."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_dip import Dip
from .arrival_replay import durations,prepare
from .arrival_score import delay
from .departure_audit import case
from .desk import DeskFrames


def detect(rows,ref,reads,seed,begin,end,modes=("prior","both","gap")):
    rng = np.random.default_rng(seed)
    rows = prepare(rows,rng)
    start = begin+rng.uniform(0.,1/30)
    block = np.roll(reads,rng.integers(len(reads)))
    frames = DeskFrames(ref,start-.2)
    frames.use_pause()
    states = {m:frames.track if m=="prior" else Dip(ref,frames.wrist_times,m) for m in modes}
    out = {}
    lock = None
    for i in range(128):
        now = start+block[i%len(block)]
        if now>end:
            break
        snapshot = {k:[r for r in v if r["processed"]<=now] for k,v in rows.items()}
        for stamp,_,blade,_,pair in frames.take(snapshot,now):
            for k,v in states.items():
                if not v.released:
                    v.observe(stamp,*pair,blade)
                    if v.released:
                        out[k] = (round(1000*(now-1)),v.cue)
        if lock is None and frames.locked(now):
            lock = round(1000*(now-1))
        if len(out)==len(states):
            break
        start += delay("regular",now,frames.processing)
    return lock,out


def clips(folder):
    clips = dict(observed=[737,1136],fall=[807,868,988,1006,1067],litmarks=[3078,3134])
    for name,indices in clips.items():
        rows = [json.loads(line) for line in (folder/f"{name}.jsonl").read_text().splitlines()]
        table = [r[1:] for r in rows if r[0]=="table"]
        for i in indices:
            ref = np.r_[np.median([r[1] for r in table[i-5:i] if r[1] is not None],axis=0),90.]
            data = dict(table=[],arm=[])
            for key,t,blade,ball,*_ in rows:
                dt = t-table[i][0]
                if -.5<=dt<=.175:
                    data[key].append(dict(stamp=1.+dt,blade=blade,ball=ball,mode="auto",fast=name=="litmarks"))
            yield name,i,ref,data


def archive(folder,reads):
    for name,i,ref,data in clips(folder):
        trials = [detect(data,ref,reads,100*i+j,.55,1.18) for j in range(32)]
        yield name,i,trials


def waiting(path):
    """Use exactly the pairs received during an untriggered Ready window."""
    data = json.loads(path.read_bytes())
    if data["profile"]!="wait1":
        raise ValueError("Unknown idle window")
    frames = DeskFrames(data["blade"],0.)
    frames.use_pause()
    states = dict(prior=frames.track,gap=Dip(data["blade"],frames.wrist_times,"gap"))
    if "context" in data:
        if not isinstance(data["context"],list):
            raise ValueError("Invalid context history")
        frames.use_carry(replay=data["context"])
        states["ready"] = frames.carry
    result = dict.fromkeys(states)
    for row in data["rows"]:
        frames.wrist_times.append(row["wrist"])
        blade,table,wrist = row["marks"]
        for name,track in states.items():
            if not track.released:
                track.observe(row["stamp"],table,wrist,blade)
                if track.released:
                    result[name] = dict(sampled=row["sampled"],cue=track.cue)
    if frames.carry is not None:
        frames.carry.verify()
    return dict(reason=data["reason"],locks=data["locks"],triggers=result)


def screen(i,name):
    data = case(i,name)
    if name in ("blank","carry","nudge","shift","lower_fast","turn_down","dropout","lurch"):
        rng = np.random.default_rng(i+200)
        speed = {"carry":.13,"nudge":.09,"lower_fast":.20,"turn_down":.16}.get(name,0.)
        blank = rng.uniform(.018,.11)
        for key,stream in data.items():
            for r in stream:
                dt = r["stamp"]-1.028
                if dt<0 or r["ball"] is None:
                    continue
                if key=="table" and blank<dt<blank+.11:
                    r["ball"] = None
                    continue
                meters = 4.905*dt**2 if name=="blank" else speed*min(.44,dt)
                if name=="lurch":
                    meters = .055*min(1.,dt/.16)**2
                if name=="turn_down":
                    r["ball"][2] *= 1.+min(.18,1.3*dt)
                delta = meters*(1000. if key=="arm" else r["ball"][2]/.02)
                if name=="shift":
                    delta = min(1.,dt/.07)*19.
                    if key=="table":
                        r["blade"][1] += delta
                r["ball"][1] += delta
    return data


def summarize(trials):
    result = {"held":sum(t is not None and t<0 for t,_ in trials)}
    for k in ("prior","both","gap"):
        times = [d[k][0] for _,d in trials if k in d]
        result[k] = dict(cues=dict(Counter(d[k][1] for _,d in trials if k in d)),
                         triggers=len(times),early=sum(t<0 for t in times),
                         mean_ms=round(float(np.mean(times)),1) if times else None)
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases",nargs="+")
    cli.add_argument("--folder",type=Path,default=Path("runs/ready"))
    cli.add_argument("--first",type=int,default=148000)
    cli.add_argument("--count",type=int,default=100)
    cli.add_argument("--synthetic",action="store_true",help="Use 6 ms idle reads instead of local logs")
    args = cli.parse_args()
    reads = None
    for name in args.cases:
        if name=="waiting":
            print(json.dumps(waiting(args.folder/"waiting"/"latest.json")))
            continue
        if reads is None:
            reads = np.array([.006]) if args.synthetic else durations(args.folder)
        if name=="archive":
            for source,i,trials in archive(args.folder,reads):
                print(source,i,json.dumps(summarize(trials)),flush=True)
        else:
            trials = [detect(screen(i,name),[405,375,82],reads,i+600000,.5,1.45)
                      for i in range(args.first,args.first+args.count)]
            print(name,json.dumps(summarize(trials)),flush=True)
