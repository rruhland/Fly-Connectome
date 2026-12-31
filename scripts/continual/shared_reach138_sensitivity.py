"""Offline diagnostics of the response to one measured rebound."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shared_reach138_bundle as teacher, shared_reach138_trial as test
from .shared_reach138_cases import ROOT,read,write,prior
from .shared_reach138_flights import practice,state

policy = teacher.policy
base = policy.base
OUT = ROOT/"response-pilot.json.gz"


def adapt(tape,proposal,f,x,heights,limits,lags=(2,4)):
    seen = policy.update.Evidence(f)
    result = {k:(tape,None) for k in lags}
    for k,v in enumerate(x):
        info = seen.read(k,v)
        if info is not None and info[0] in result:
            lag,a = info
            dz = heights[lag].evaluate(a)
            adjust = policy.correct(tape,proposal[11:],f,proposal,k-base.STEP,dz,limits)
            result[lag] = (adjust,dict(k=k,dz=dz,maximum=abs(adjust-tape).max()))
    return result


def score(court,files,r,source,heights,value,control=False):
    f = np.array(r["arrival"])
    proposal = policy.restore(value,r["side"])
    limits = court.limits
    tape = base.servo.rates(proposal,f,np.array(r["ref"]),np.array(r["prefix"][-1]),limits)
    measure = adapt(tape,proposal,f,source["public"]["post"][:source["n"]],heights,limits)
    rows = dict(fixed=(tape,None),second=measure[2],fourth=measure[4])
    if control:
        t0 = r["options"]["policy"]["code"]
        rows["original"] = (base.servo.rates(np.array(t0),f,np.array(r["ref"]),np.array(r["prefix"][-1]),limits),None)
    unique,order,idx = {},[],{}
    for k,(u,revision) in rows.items():
        key = u.tobytes()
        if key not in unique:
            unique[key] = len(order)
            order.append(np.vstack((r["prefix"],u)))
        idx[k] = unique[key]
    result = test.geometry.probe.batch(court,state(r,"cut"),np.array(order),files)
    scores = {}
    for k,i in idx.items():
        hit = bool(result["approach"][i,18]==1)
        scores[k] = dict(won=bool(result["legal"][i]),hit=hit,correction=rows[k][1])
        if hit:
            scores[k].update(when=result["approach"][i,0]*60.,radius=result["exit"][i,8],
                             landing=result["landing"][i,:2])
    return scores


def run():
    files = {Path(__file__),Path(test.__file__)}
    pilot = read(ROOT/"first-pilot.json.gz",files)["rows"]
    data = read(test.trainer.TRAIN,files)
    readings = {r["key"]:r for r in practice(files)}
    heights = policy.update.load(files)
    solve = teacher.practice(files,np.array(data["limits"]))
    labels = {}
    for front in (False,True):
        rows = [r for r in pilot if r["front"]==front]
        x = np.array([r["x"] for r in rows])
        start = np.array([base.restore(np.array(r["options"]["optical"]["code"]),r["side"]) for r in rows])
        result = np.vstack([solve(x[i:i+32],start[i:i+32],front) for i in range(0,len(x),32)])
        print(front,len(rows),np.quantile(result[:,-2:],[.5,.9,.99],axis=0),process_time(),flush=True)
        for j,r in enumerate(rows):
            labels[r["key"]] = result[j]
    output = []
    with prior.match.native(files) as court:
        for r in pilot:
            label = labels[r["key"]]
            variants = score(court,files,r,readings[r["key"]],heights,label[:22],True)
            assert variants["original"]["won"]==r["options"]["policy"]["won"]
            output.append(dict(index=r["index"],key=r["key"],proposal=label,options=variants))
            if len(output)%100==0 or len(output)==len(pilot):
                print(len(output),{k:sum(t["options"][k]["won"] for t in output) for k in variants},
                      process_time(),flush=True)
    write(OUT,files,rows=output,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
