"""Measure the size and timing of sensed reversals on matched arm histories."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shared_reach138_score as stats
from .shared_reach138_cases import ROOT,read,write,prior

TRANSFER = stats.transfer
LEVELS = np.array([.001,.02,.1,.25,.5,1.,2.])


def runs(records,names):
    for r in records:
        length = min(r["n"],46,*(len(stats.channel(r,k)["q"]) for k in names))
        for k in names:
            g = stats.channel(r,k)["grades"][0]
            if g["hit"]:
                length = min(length,(round(g["approach"][0]*480.)+7)//8)
        curves = {}
        for k in names:
            v = stats.channel(r,k)
            old = k=="old" or not r.get("covered",True)
            pre = r["oldq" if old else "newq"]
            start = r["oldu" if old else "newu"]
            path = np.vstack((r["prev"],pre,v["q"][:length]))
            rate = np.vstack((r["last"],start,v["tape"][:length-1]))
            velocity = np.diff(path,axis=0)*60.
            assert velocity.shape==rate.shape
            curves[k] = (len(pre)+1,velocity,rate)
        yield curves


def motion(rows,names):
    pools = list(runs(rows,names))
    result = {}
    for k in names:
        counts = {s:np.zeros((len(LEVELS),5),dtype=int) for s in ("all","prepare","strike","quiet")}
        size = 0
        base_velocity = np.zeros(5)
        for series in pools:
            onset,v,rate = series[k]
            size += len(v)
            base_velocity += np.sum(v*v,axis=0)
            reversal = v[:-1]*v[1:]<0.
            magnitude = np.minimum(abs(v[1:]),abs(v[:-1]))
            for level,cut in enumerate(LEVELS):
                flips = reversal & (magnitude>cut)
                for axis in range(5):
                    times = np.flatnonzero(flips[:,axis])+1
                    nearby = times[1:][np.diff(times)<=3]
                    counts["all"][level,axis] += len(nearby)
                    counts["prepare"][level,axis] += int(np.sum(nearby<onset))
                    counts["strike"][level,axis] += int(np.sum(nearby>=onset))
                    counts["quiet"][level,axis] += int(np.sum(abs(rate[nearby,axis])<.001))
        result[k] = dict(steps=size,rms=np.sqrt(base_velocity/size),counts=counts,
                         frequencies={s:v.sum(1)*60./size for s,v in counts.items()})
    return result


def examples(files):
    data = read(TRANSFER.audit.OUT,files)["rows"]
    old = {r["key"]:r for r in read(prior.ROOT/"pilot-pilot.json.gz",files)["rows"]}
    repeated = {r["key"]:r for r in read(TRANSFER.observations.PRACTICE,files)["rows"]
                if r["index"][0]=="2095"}
    rows = []
    for s in data:
        x = repeated[s["key"]]
        rows.append(dict(oldq=x["q"][:x["pre"]],oldu=x["earlier"],prev=x["public"]["prev"],
                         last=x["public"]["last"],newq=s["pre"]["q"],newu=s["pre"]["u"],n=x["n"],
                         options=dict(old=old[s["key"]]["options"]["old"],point=s["new"])))
    return rows+read(TRANSFER.precuts.field.OUT,files)["rows"]


def run(stage):
    files = {Path(__file__),Path(stats.__file__),Path(TRANSFER.__file__)}
    if stage=="develop":
        rows = examples(files)
        names = ("old","point")
    elif stage=="test":
        rows = []
        for _,_,source in TRANSFER.panels():
            rows.extend(r for r in read(source,files)["rows"] if r["unique"])
        names = stats.PANEL
    else:
        raise ValueError(stage)
    out = motion(rows,names)
    for name,v in out.items():
        print(name,v["steps"],v["frequencies"]["all"].round(2),v["frequencies"]["quiet"].round(2))
    write(ROOT/f"reversal-{stage}.json",files,n=len(rows),levels=LEVELS,stats=out,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run(sys.argv[1])
