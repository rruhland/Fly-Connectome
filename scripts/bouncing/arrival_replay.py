"""Replay camera observations with real idle read durations on a virtual clock."""
import argparse
import json
from pathlib import Path

import numpy as np

from .arrival_score import delay
from .desk import DeskFrames
from .onset_controls import CASES, controls


def durations(folder):
    reads = []
    for path in sorted((folder/"drops").glob("*.json")):
        rows = json.loads(path.read_text())["exchanges"]
        reads.extend(r["sampled"]-r["start"] for r in rows if not r["wrote"])
    if not reads:
        raise ValueError("Need saved idle exchange durations")
    return np.asarray(reads)


def prepare(data,rng):
    rows = {}
    for key,frames in data.items():
        mean,std = (.005,.0025) if key=="table" else (.001,.0003)
        rows[key] = [dict(r,processed=r["stamp"]+max(.0005,rng.normal(mean,std)),native=True)
                     for r in frames]
    return rows


def run(mode,rows,ref,reads,begin,end):
    # One read at a time. Use only the last measured duration to schedule
    # the next start. Future read durations affect availability only.
    view = DeskFrames(ref,begin-.2)
    view.use_pause()
    start = begin
    gaps = []
    previous = None
    for i in range(128):
        now = start+reads[i%len(reads)]
        if now>end:
            break
        if previous is not None:
            gaps.append(now-previous)
        previous = now
        snapshot = {k:[r for r in v if r["processed"]<=now] for k,v in rows.items()}
        for stamp,_,blade,_,pair in view.take(snapshot,now):
            view.track.observe(stamp,*pair,blade)
            if view.track.released:
                return now,gaps
        start += delay(mode,now,view.processing)
    return None,gaps


def compare(data,ref,reads,seed,begin,end,modes):
    rng = np.random.default_rng(seed)
    rows = prepare(data,rng)
    start = begin+rng.uniform(0.,1/30)
    block = np.roll(reads,rng.integers(len(reads)))
    return {k:run(k,rows,ref,block,start,end) for k in modes}


def stress(reads,first,count,modes):
    for case in CASES:
        records = [compare(controls(i,case),[405,375,82],reads,i+700000,0.,1.95,modes)
                   for i in range(first,first+count)]
        for k in modes:
            times = [r[k][0] for r in records if r[k][0] is not None]
            gaps = [gap for r in records for gap in r[k][1]]
            print(case,k,len(times),sum(t<1. for t in times),
                  round(1000*(np.mean(times)-1.),1) if times else None,
                  np.round(1000*np.percentile(gaps,[0,50,100]),2),flush=True)


def archive(folder,reads,modes):
    for name,indices in {"observed":[737,1136],"fall":[807,868,988,1006,1067],"litmarks":[3078,3134]}.items():
        rows = [json.loads(line) for line in (folder/f"{name}.jsonl").read_text().splitlines()]
        table = [r[1:] for r in rows if r[0]=="table"]
        for i in indices:
            ref = np.r_[np.median([r[1] for r in table[i-5:i] if r[1] is not None],axis=0),90.]
            data = dict(table=[],arm=[])
            for key,t,blade,ball,*_ in rows:
                dt = t-table[i][0]
                if -.5<=dt<=.175:
                    data[key].append(dict(stamp=1.+dt,blade=blade,ball=ball,mode="auto",fast=name=="litmarks"))
            records = [compare(data,ref,reads,i*100+j,.55,1.18,modes) for j in range(32)]
            for k in modes:
                times = [1000*(r[k][0]-1.) for r in records if r[k][0] is not None]
                print(name,i,k,len(times),round(np.mean(times),1) if times else None)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder",type=Path,default=Path("runs/ready"))
    cli.add_argument("--first",type=int,default=118500)
    cli.add_argument("--count",type=int,default=200)
    cli.add_argument("--modes",nargs="+",default=["prior","regular","relative"])
    args = cli.parse_args()
    reads = durations(args.folder)
    print("idle",len(reads),1000*np.percentile(reads,[0,50,100]))
    archive(args.folder,reads,args.modes)
    stress(reads,args.first,args.count,args.modes)
