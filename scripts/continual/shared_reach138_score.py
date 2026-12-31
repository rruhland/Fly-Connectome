"""Matched channel, geometry, movement and contribution summaries for CL2138."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import process_time
import sys
import json
import gzip
import numpy as np

from . import shared_reach138_transfer as transfer
from .shared_reach138_cases import ROOT,read,write,prior

OUT = ROOT/"results.json"
DEVELOP = ROOT/"development-summary.json"
PANEL = ("old","frozen","carry")


def channel(row,name):
    return row["options"][name if name=="old" or row.get("covered",True) else "old"]


def mark(row,name):
    grades = channel(row,name)["grades"]
    assert len(grades)==3
    return np.array([grades[0]["win"],all(g["win"] for g in grades),grades[0]["hit"]],dtype=int)


def pair(rows,control,candidate):
    delta = Counter()
    wins = Counter()
    flips = np.zeros((2,3),int)
    for r in rows:
        x,y = mark(r,control),mark(r,candidate)
        i = "/".join(map(str,r["index"][:3]))
        delta[i] += int(y[0]-x[0])
        wins[i] += int(y[1]-x[1])
        flips[0] += y>x
        flips[1] += y<x
    return dict(gained=flips[0],lost=flips[1],net=flips[0]-flips[1],
                minus_best=[sum(d.values())-max(d.values(),default=0) for d in (delta,wins)],
                game_delta=dict(delta),stable_delta=dict(wins))


def numbers(rows,names):
    return dict(n=len(rows),**{k:np.sum([mark(r,k) for r in rows],axis=0) for k in names})


def grouped(rows,names):
    byclass = {}
    for name,test in (("first",lambda r:r["index"][-1]==1),
                      ("second",lambda r:r["index"][-1]==2),
                      ("later",lambda r:r["index"][-1]>=3),
                      ("first_five_games",lambda r:r["index"][2]<5),
                      ("front",lambda r:r.get("front",False)),
                      ("rear",lambda r:r.get("front") is False)):
        byclass[name] = numbers([r for r in rows if test(r)],names)
    for b in sorted({r["branch"] for r in rows}):
        byclass["prior_"+b] = numbers([r for r in rows if r["branch"]==b],names)
    return byclass


def signals(segments):
    levels = np.vstack(segments)
    a = np.vstack([np.diff(x,axis=0) for x in segments])*60.
    jerk = np.vstack([np.diff(x,n=2,axis=0) for x in segments])*3600.
    turns = [(x[:-1]*x[1:]<0.) & (np.minimum(abs(x[1:]),abs(x[:-1]))>.001) for x in segments]
    all_turns = np.sum([np.sum(x,axis=0) for x in turns],axis=0)
    rapid = np.sum([[np.sum(np.diff(np.flatnonzero(y))<=3) for y in x.T] for x in turns],axis=0)
    def rms(x):
        return np.sqrt(np.mean(x*x))
    def axis(x):
        return np.sqrt(np.mean(x*x,axis=0))
    return dict(steps=len(levels),rms=rms(levels),acceleration=rms(a),jerk=rms(jerk),
                jerk_per_speed=rms(jerk)/rms(levels),axis_rms=axis(levels),axis_acceleration=axis(a),
                axis_jerk=axis(jerk),axis_jerk_per_speed=axis(jerk)/axis(levels),turns=all_turns,
                rapid=rapid,rapid_per_second=60.*rapid.sum()/len(levels))


def motion(rows,names):
    info = {}
    for name in names:
        speed,u,out,geometry = [],[],[],[]
        support = stopped = 0
        quiet_total = quiet_motion = 0
        for r in rows:
            v = channel(r,name)
            size = min(r["n"],46,*(len(channel(r,k)["q"]) for k in names))
            for k in names:
                first = channel(r,k)["grades"][0]
                if first["hit"]:
                    size = min(size,(round(first["approach"][0]*480.)+7)//8)
            prefix = "old" if name=="old" or not r.get("covered",True) else "new"
            q = np.vstack((r["prev"],r[prefix+"q"],v["q"][:size]))
            issued = np.vstack((r["last"],r[prefix+"u"],v["tape"][:size-1]))
            displacement = np.diff(q,axis=0)
            assert displacement.shape==issued.shape
            still = abs(issued)<.001
            quiet_motion += np.sum(abs(displacement[still]))
            quiet_total += int(still.sum())
            speed.append(displacement*60.)
            u.append(issued)
            g = v["grades"][0]
            if g["win"]:
                out.append([*g["exit"][2:5],g["exit"][8]*1000,*g["landing"][:2]])
            if prefix=="new":
                geometry.extend([r["clear"],v["clearance"]])
                support += int(v.get("support",False))
                stopped += int(v["clearance"].get("truncated",False))
        info[name] = dict(issued=signals(u),measured=signals(speed),support=support,quiet_steps=quiet_total,
                          quiet_mrad=1000.*quiet_motion/max(1,quiet_total),
                          geometry=None if not geometry else dict(
                              minimum=min(g["minimum"] for g in geometry),truncated=stopped,
                              samples=sum(g["samples"] for g in geometry),negative=sum(g["negative"] for g in geometry)),
                          departure=None if not out else dict(n=len(out),quantiles=np.quantile(out,[.1,.5,.9],axis=0),
                                                               spread=np.std(out,axis=0)))
    return info


def report(rows,names):
    return dict(counts=numbers(rows,names),groups=grouped(rows,names),
                pair={k:pair(rows,names[0],k) for k in names[1:]},motion=motion(rows,names))


def developments(files):
    evidence = read(transfer.audit.OUT,files)["rows"]
    first = {v["key"]:v for v in read(prior.ROOT/"pilot-pilot.json.gz",files)["rows"]}
    extra = {v["key"]:v for v in read(transfer.observations.PRACTICE,files)["rows"]
             if v["index"][0]=="2095"}
    rows = []
    for r in evidence:
        q = extra.pop(r["key"])
        baseline = first.pop(r["key"])["options"]["old"]
        assert r["old"]==baseline["grades"]
        a = r["pre"]
        rows.append(dict(key=r["key"],index=r["index"],branch=r["branch"],n=q["n"],
                         prev=q["public"]["prev"],last=q["public"]["last"],
                         oldq=q["q"][:q["pre"]],oldu=q["earlier"],newq=a["q"],newu=a["u"],
                         front=r["front"],clear=a["clear"],options=dict(old=baseline,point=r["new"])))
        r["new"]["support"] = r["support"]
    assert not first and not extra
    dev = read(transfer.precuts.field.OUT,files)["rows"]
    assert len({r["key"] for r in rows+dev})==len(rows)+len(dev)
    memory = read(transfer.memory.OUT,files)
    outcomes = {}
    for k in ("point","response"):
        dataset = memory["rows"]
        names = (k,k+"_carry")
        labels = [r["options"][names[1]]["change"] for r in dataset if r["options"][names[1]]["change"]]
        outcomes[k] = dict(counts=numbers(dataset,names),pair=pair(dataset,*names),n=len(labels),
                           censored=sum(v["discarded"] for v in labels))
    late = [t for t in dev if t["options"]["response"].get("late")]
    for t in late:
        np.testing.assert_array_equal(t["options"]["response"]["tape"],t["options"]["fixed"]["tape"])
    return dict(pilot=report(rows,("old","point")),development=report(dev,("old","point","fixed","response")),
                all=report(rows+dev,("old","point")),memory=outcomes,unused_late=len(late))


def verify(files):
    details = {}
    overall = []
    seen = set(read(transfer.LOCK,files)["excluded"])
    for name,role,path in transfer.panels():
        data = read(path,files)
        stream = name[2:6]+"-"+role
        panel = data["rows"]
        age = data["initial"]["n"]
        assert age==183
        blocked = 0
        for r in panel:
            assert r["initial"]==age and r["unique"]==(r["key"] not in seen)
            seen.add(r["key"])
            change = r.get("change")
            if change is not None:
                age += int(not change["discarded"])
                blocked += int(change["discarded"])
            if r["covered"]:
                for arm in ("frozen","carry"):
                    v = channel(r,arm)
                    assert np.max(np.abs(v["tape"]))<=.8
                    assert v["clearance"]["negative"]>=0
        assert age==data["final"]["n"]
        used = [t for t in panel if t["unique"]]
        details[stream] = dict(all=numbers(panel,PANEL),unique=numbers(used,PANEL),
                               uncovered=sum(not t["covered"] for t in panel),censored=blocked,
                               updates=age-183,memory=pair(used,"frozen","carry"))
        overall.extend(used)
    summary = report(overall,PANEL)
    summary["memory"] = pair(overall,"frozen","carry")
    summary["streams"] = details
    summary["panels"] = {}
    for level in ("2100","2109"):
        panel = [r for r in overall if r["index"][0]==level]
        summary["panels"][level] = dict(counts=numbers(panel,PANEL),groups=grouped(panel,PANEL),
            pair=pair(panel,"old","carry"),frozen=pair(panel,"old","frozen"),carry=pair(panel,"frozen","carry"))
    return summary


def run(stage):
    files = {Path(__file__),Path(transfer.__file__)}
    if stage=="develop":
        data = developments(files)
        write(DEVELOP,files,**data,cpu=process_time())
        print(data["all"]["counts"],data["all"]["pair"]["point"]["minus_best"],process_time())
    elif stage=="score":
        summary = verify(files)
        dev = read(DEVELOP,files)
        print(summary["counts"],summary["pair"]["carry"]["minus_best"],process_time())
        write(OUT,files,**summary,development=dev["all"]["counts"],cpu=process_time())
    else:
        raise ValueError(stage)


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run(sys.argv[1])
