"""Replay paired marks and isolated distractors on the idle camera schedule."""
import argparse
import json
from pathlib import Path

import numpy as np

from .arrival_replay import durations, prepare
from .arrival_score import delay
from .desk import DeskFrames
from .dip_audit import clips
from .onset_controls import controls


def scene(seed,case):
    """Replace a single held table sighting with a lower orange object."""
    data = controls(seed,"fall" if case in ("fall","recover") else "hold")
    if case in ("recover","jump"):
        rng = np.random.default_rng(seed+900000)
        row = next(r for r in data["table"] if r["stamp"]>=.84 and r["ball"] is not None)
        x,y,r = row["ball"]
        row["ball"] = [x+r*rng.uniform(-.42,.42),y+r*rng.uniform(2.8,7.2),
                       r*rng.uniform(.66,1.1)]
    return data


def replay(data,reference,reads,seed,begin,end):
    """Read both detectors on the same frames. The player never sees labels."""
    rng = np.random.default_rng(seed)
    rows = prepare(data,rng)
    start = begin+rng.uniform(0.,1/30)
    durations = np.roll(reads,rng.integers(len(reads)))
    old,new = (DeskFrames(reference,start-.2) for _ in range(2))
    old.use_pause()
    old.use_detach()
    new.use_pause()
    new.use_edge()
    fired = [None,None]
    for i in range(128):
        now = start+durations[i%len(durations)]
        if now>end or all(t is not None for t in fired):
            break
        snapshot = {k:[r for r in v if r["processed"]<=now] for k,v in rows.items()}
        for j,frames in enumerate((old,new)):
            for t,_,blade,_,pair in frames.take(snapshot,now):
                if fired[j] is not None:
                    continue
                frames.track.observe(t,*pair,blade)
                if frames.track.released:
                    fired[j] = round(1000*(now-1))
        start += delay("regular",now,old.processing)
    return fired,bool(new.track.skipped)


def summarize(results):
    old,new = np.array([[t if t is not None else np.nan for t in times]
                        for times,_ in results]).T
    def counts(t):
        return dict(triggered=int(np.isfinite(t).sum()),early=int((t<0).sum()),
                    after=int((t>=0).sum()))
    return dict(n=len(results),prior=counts(old),filtered=counts(new),
                skipped=sum(flag for _,flag in results),
                changed=int((~np.isclose(old,new,equal_nan=True)).sum()))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first",type=int,default=192000)
    parser.add_argument("--count",type=int,default=240)
    parser.add_argument("--folder",type=Path,help="Include local idle read timings and numeric windows")
    a = parser.parse_args()
    reads = durations(a.folder) if a.folder else np.array([.0107])
    for name in ("hold","jump","recover","fall"):
        rows = [replay(scene(i,name),[405,375,82],reads,i+600000,.5,1.4)
                for i in range(a.first,a.first+a.count)]
        print(name,json.dumps(summarize(rows)),flush=True)
    if a.folder:
        for name,i,ref,data in clips(a.folder):
            rows = [replay(data,ref,reads,100*i+j,.55,1.18) for j in range(32)]
            print(name,i,json.dumps(summarize(rows)),flush=True)
