"""Mask one real table observation at a time and predict it from paired wrist marks."""
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.continual.bounce_relay import Relay


def pairs(folder,name):
    if name=="eye":
        streams = [[json.loads(s)[:3] for s in (folder/f"eye{i}.jsonl").read_text().splitlines()]
                   for i in range(2)]
    else:
        raw = [json.loads(s) for s in (folder/f"{name}.jsonl").read_text().splitlines()]
        streams = [[r[1:] for r in raw if r[0]==key] for key in ("table","arm")]
    table,wrist = streams
    index = 0
    for t,blade,ball in table:
        while index+1<len(wrist) and wrist[index+1][0]<=t+.005:
            index += 1
        when,_,mark = wrist[index]
        if not -.055<=when-t<=.005:
            when,mark = None,None
        yield t,blade,ball,when,mark


def masked(rows):
    """Evaluate against table height proxies. No release or motor decisions."""
    center = np.zeros(3)
    relay = None
    errors = []
    trials = 0
    for t,blade,ball,when,wrist in rows:
        if relay is not None and (t-start>1. or t-relay.last>.125):
            relay = None
        if blade is None or ball is None or not 15<=ball[2]<=33 or abs(ball[0]-blade[0])>85:
            continue
        if relay is None:
            if (wrist is None or not 18<=wrist[2]<=42 or
                    abs(when-t)>.02 or blade[1]-ball[1]<5.5*ball[2]):
                continue
            track = SimpleNamespace(rest=(t,*ball,blade[1],wrist),radius=ball[2],
                                    released=True,blade=np.r_[blade,90.])
            relay = Relay()
            start = t
        point = np.array([0.,0.,(track.blade[1]-ball[1])*.020/track.radius-.026])
        if relay.samples and t-relay.last>=.015:
            trials += 1
            # The masked estimate only sees older table marks. Put the
            # actual pair into the continuing fit after measuring this error.
            test = copy.copy(relay)
            test.observe(track,center,t,None,blade,wrist,when)
            if test.pending is not None:
                errors.append([1000*abs(z-point[2]) for z in test.pending[-1]])
        relay.observe(track,center,t,point,blade,wrist,when)
        relay.capture(t,point)
    return trials,errors


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder",type=Path,default=Path("runs/ready"))
    args = cli.parse_args()
    for name in ("eye","observed","fall","litmarks"):
        count,errors = masked(pairs(args.folder,name))
        print(name,count,len(errors),"mean absolute mm (fit, radius, last)",
              np.mean(errors,axis=0).round(2) if errors else None)
