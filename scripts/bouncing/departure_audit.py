"""Offline paired release checks on archived camera marks and moving-hand controls."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_departure import Departure
from .desk import DeskFrames
from .onset_controls import controls


def detect(data,ref,begin=.60,end=1.55,*,modes=("skew","both","clean","distinct","guard")):
    frames = DeskFrames(ref,begin-.2)
    frames.use_pause()
    states = dict(prior=frames.track)
    for k in modes:
        states[k] = Departure(ref,frames.wrist_times,mode=k)
    found = {}
    for t in np.arange(begin,end,1/30):
        rows = {k:[r for r in data[k] if r["stamp"]+cost<=t]
                for k,cost in (("table",.005),("arm",.001))}
        for stamp,_,blade,_,pair in frames.take(rows,t):
            for name,track in states.items():
                if not track.released:
                    track.observe(stamp,*pair,blade)
                    if track.released:
                        found[name] = round((t-1.)*1000)
        if len(found)==len(states):
            break
    return {k:found.get(k) for k in states}


def archive(folder):
    for name,indices in {"observed":[737,1136],"fall":[807,868,988,1006,1067],
                         "litmarks":[3078,3134]}.items():
        rows = [json.loads(line) for line in (folder/f"{name}.jsonl").read_text().splitlines()]
        table = [r[1:] for r in rows if r[0]=="table"]
        for i in indices:
            ref = np.r_[np.median([r[1] for r in table[i-5:i] if r[1] is not None],axis=0),90.]
            data = dict(table=[],arm=[])
            for key,t,blade,ball,*_ in rows:
                dt = t-table[i][0]
                if -.55<=dt<=.19:
                    data[key].append(dict(stamp=1.+dt,blade=blade,ball=ball,mode="auto",fast=name=="litmarks"))
            trials = [detect(data,ref,.55+phase,1.18) for phase in np.arange(8)/240]
            yield name,i,trials


def case(seed,name):
    data = controls(seed,name)
    if name=="adjust":
        rng = np.random.default_rng(710000+seed)
        duration = rng.uniform(.12,.41)
        edge = rng.uniform(.001,.05)
        for key,rows in data.items():
            for row in rows:
                fraction = np.clip((row["stamp"]-1.028)/duration,0.,1.)
                down = .055*fraction**2*(3.-2.*fraction)
                mark = row["ball"]
                if mark is None:
                    continue
                if key=="arm" and down<edge:
                    row["ball"] = None
                else:
                    mark[1] += down*(1000. if key=="arm" else mark[2]/.02)
        return data
    if name in ("lower","cover","pan","wrist","both_move"):
        for key,rows in data.items():
            for row in rows:
                dt = row["stamp"]-1.028
                mark = row["ball"]
                if dt<0:
                    continue
                if key=="table" and name in ("cover","both_move") and dt<.10:
                    row["blade"] = None
                if mark is None:
                    continue
                if name in ("lower","cover"):
                    mark[1] += min(dt,.5)*.13*(1000. if key=="arm" else mark[2]/.02)
                elif name=="both_move" or key==("arm" if name=="wrist" else "table"):
                    mark[1] += 17.
                    if key=="table" and row["blade"] is not None:
                        row["blade"][1] += 17.
    return data


def summarize(rows):
    result = {}
    for k in rows[0]:
        times = [r[k] for r in rows if r[k] is not None]
        result[k] = dict(triggers=len(times),mean_ms=round(float(np.mean(times)),1) if times else None,
                         early=sum(t<0 for t in times),
                         gained=sum(r[k] is not None and r["prior"] is None for r in rows),
                         advanced=sum(r[k] is not None and r["prior"] is not None and
                                      r[k]<r["prior"] for r in rows))
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases",nargs="+")
    cli.add_argument("--first",type=int,default=129000)
    cli.add_argument("--count",type=int,default=100)
    cli.add_argument("--end",type=float,default=1.55)
    cli.add_argument("--folder",type=Path,default=Path("runs/ready"))
    a = cli.parse_args()
    if a.count<1 or not 1.<a.end<=2.:
        cli.error("Expected positive count and end between one and two seconds")
    for name in a.cases:
        if name=="archive":
            for source,i,rows in archive(a.folder):
                print(source,i,{k:sum(r[k] is not None for r in rows) for k in rows[0]})
        else:
            rows = [detect(case(i,name),[405,375,82],end=a.end) for i in range(a.first,a.first+a.count)]
            print(name,json.dumps(summarize(rows)),flush=True)
