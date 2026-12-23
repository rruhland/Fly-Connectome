"""Replay asynchronous public sightings, including simulated hands. Offline only."""
import argparse
import csv
from pathlib import Path

import numpy as np

from scripts.continual.bounce_edge import Edge
from scripts.continual.bounce_rejoin import Rejoin
from .arrival_replay import durations,prepare
from .arrival_score import delay
from .desk import DeskFrames
from .dip_audit import clips,screen
from .front_audit import scene


CASES = ("fall","blank","recover","hold","jump","tremor","shake","shift","wrist",
         "nudge","carry","lower_fast","turn_down","lurch","adjust","swipe","tilt","drift")


def challenge(seed,name):
    if name in ("jump","recover"):
        return scene(seed,name)
    if name not in ("swipe","tilt","drift"):
        return screen(seed,name)
    # A carried ball, or a wrist-camera displacement during a table dropout.
    data = screen(seed,"hold")
    rng = np.random.default_rng(seed+301000)
    start = rng.uniform(.02,.09)
    duration = rng.uniform(.12,.22)
    travel = rng.uniform(.065,.115)
    for key,rows in data.items():
        for row in rows:
            dt = row["stamp"]-1.028
            if dt<0 or row["ball"] is None:
                continue
            if key=="table" and start<dt<start+.085:
                row["ball"] = None
                continue
            f = min(dt/duration,1.)
            z = travel*f*f*(3.-2.*f)
            if key=="arm":
                row["ball"][1] += 1000*z
            elif name!="tilt":
                row["ball"][1] += row["ball"][2]*z/.020
                if name=="drift":
                    row["blade"][1] += row["ball"][2]*z/.020
    return data


def detect(data,ref,reads,seed,begin=.5,end=1.45):
    rng = np.random.default_rng(seed)
    rows = prepare(data,rng)
    start = begin+rng.uniform(0.,1/30)
    block = np.roll(reads,rng.integers(len(reads)))
    frames = DeskFrames(ref,start-.2)
    frames.use_pause()
    clocks = frames.wrist_times
    states = dict(prior=Edge(ref,timing=clocks),relative=Rejoin(ref,clocks))
    fired = {}
    for i in range(128):
        now = start+block[i%len(block)]
        if now>end or len(fired)==len(states):
            break
        snapshot = {k:[r for r in v if r["processed"]<=now] for k,v in rows.items()}
        for t,_,blade,_,pair in frames.take(snapshot,now):
            for key,tracker in states.items():
                if key in fired:
                    continue
                tracker.observe(t,*pair,blade)
                if tracker.released:
                    fired[key] = (round(1000*(now-1.)),tracker.cue)
        start += delay("regular",now,frames.processing)
    return fired


def summary(name,trials):
    d = dict(case=name,n=len(trials))
    for key in ("prior","relative"):
        rows = [trial[key] for trial in trials if key in trial]
        times = [t for t,_ in rows]
        d[key] = len(times)
        d[key+"_early"] = sum(t<0 for t in times)
        d[key+"_median_ms"] = float(np.median(times)) if times else None
        if key=="relative":
            for cue in ("rejoin","wrist_gap"):
                d[cue] = sum(c==cue for _,c in rows)
    for key,other in (("relative","prior"),("prior","relative")):
        d[key+"_only"] = sum(key in r and other not in r for r in trials)
    return d


def stress(folder,first,count,names):
    reads = durations(folder) if folder else np.array([.0107])
    for name in names:
        if name=="archive":
            for source,i,ref,data in clips(folder):
                yield summary(f"{source}_{i}",[detect(data,ref,reads,100*i+j,.55,1.18)
                                                for j in range(32)])
            continue
        yield summary(name,[detect(challenge(i,name),[405,375,82],reads,i+600000)
                            for i in range(first,first+count)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first",type=int,default=212000)
    parser.add_argument("--count",type=int,default=200)
    parser.add_argument("--cases",nargs="+",default=[*CASES,"archive"])
    parser.add_argument("--folder",type=Path,default=Path("runs/ready"))
    parser.add_argument("--out",type=Path)
    a = parser.parse_args()
    rows = []
    for r in stress(a.folder,a.first,a.count,a.cases):
        rows.append(r)
        print(*r.values(),flush=True)
    if a.out:
        with a.out.open("w",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    main()
