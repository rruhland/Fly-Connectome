"""Privileged feasibility probe. Multiple postures and launch rates, never deployed."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import shared_reach138_cases as samples
from . import long_rally133_fit as pilot
from .shared_reach138_cases import ROOT,PILOT,read,write,prior
from . import rival_floor_shadow as shadow

OUT = ROOT/"probe.json.gz"


def fit_examples(rows,limits,files):
    model = read(pilot.ROOT/"pilot.json",files)
    arm = prior.live.load(files).body
    weights = np.array(read(pilot.response.FIT,files)["weights"])
    response = pilot.engine(weights,limits)
    params = {k:np.array(v) for k,v in model["calibration"].items()}
    step = limits[0]
    info = {}
    for j,front in enumerate((False,True)):
        for k in (0,4):
            centers,x,signs = [],[],[]
            low,high = (np.array(model["info"][str(j)][name]) for name in ("low","high"))
            for r in rows:
                f = np.array(r["truth"])
                q,ref = np.array(r["q"])[k],np.array(r["ref"])[k]
                prev = r["q"][k-1] if k else r["public"]["prev"]
                last = np.array(r["tape"][k-1] if k else r["public"]["last"])
                a,side,_ = pilot.motor.key(f,q,prev,ref,last,step)
                a[2] += (4-k)/60.
                signs.append(side)
                x.append(a)
                centers.append(low+(high-low)*np.clip((f[1]-1.028)/.21,0.,1.))
            x,centers = np.array(x),np.array(centers)
            offset = np.zeros((5,11))
            offset[1,[1,2,3,10]] = [.33,-.28,-.20,-3.]
            offset[2,[1,2,3,10]] = [-.27,.45,-.17,2.]
            offset[3,[1,2,3,10]] = [.25,-.2,.08,-6.]
            offset[4,[1,2,3,10]] = [.56,-.02,-.4,-2.]
            centers = (centers[:,None]+offset).reshape(-1,11)
            keys = np.repeat(x,len(offset),axis=0)
            z = pilot.solve(keys,arm,limits,response,params,centers,front,(22,18))
            z = z.reshape(len(x),len(offset),2,12)
            for idx,r in enumerate(rows):
                side = signs[idx]
                ref = np.array(r["ref"][k])
                prefix = np.asarray(r["tape"])[:k]
                last = prefix[-1] if k else np.array(r["public"]["last"])
                for m,proposal in enumerate(z[idx]):
                    for t,item in enumerate(proposal):
                        code = item[:11].copy()
                        code[:5] = pilot.motor.wide.reflect(code[:5],side)
                        code[5:10] *= [side,1.,1.,1.,side]
                        f = np.array(r["truth"])
                        f[2] += (4-k)/60.
                        tail = pilot.motor.rates(code,f,ref,last,limits)
                        tape = np.vstack((prefix,tail,np.zeros((4-k,5))))
                        info.setdefault(idx,[]).append(dict(k=k,front=front,offset=m,dynamic=bool(t),
                                                   cost=item[-1],code=code,tape=tape))
    return info


def batch(court,state,tapes,files):
    # Fixed-tape teacher checks, without Python callbacks between ticks.
    from scripts.experimental import tt2160_deep_contact as view
    engine = court.job.fork.engine.native.advance
    files.update([Path(engine.__file__),Path(engine.a.__file__),Path(view.__file__)])
    cut = court.body.restore(state,court.native,court.hand,court.long)
    with patch.object(engine,"LEAD",14):
        result,_ = engine.extended(court.native,court.env[1],cut,bool(state["latch"]),tapes)
    return result


def run():
    files = {Path(__file__),Path(shadow.__file__)}
    data = read(PILOT,files)
    rows = data["rows"]
    options = fit_examples(rows,np.array(data["limits"]),files)
    print("options",len(options),len(options[0]),process_time(),flush=True)
    out = []
    with prior.match.native(files) as court:
        for j,r in enumerate(rows):
            state = samples.restore(r)
            trials = options[j]
            d = np.array([r["tape"],*[v["tape"] for v in trials]])
            result = batch(court,state,d,files)
            assert not bool(result["legal"][0]) and bool(result["approach"][0,18])==r["hit"]
            choose = set()
            for i,v in enumerate(trials,1):
                eligible = bool(result["legal"][i])
                v.update(legal=eligible,hit=bool(result["approach"][i,18]==1))
                if eligible:
                    v["radius"] = result["exit"][i,8]
                    v["landing"] = result["landing"][i,:2]
            for k in (0,4):
                for t in (False,True):
                    group = [i for i,v in enumerate(trials) if v["k"]==k and v["dynamic"]==t]
                    choose.add(min(group,key=lambda i:trials[i]["cost"]))
                    choose.add(min(group,key=lambda i:(not trials[i]["legal"],trials[i].get("radius",2.))))
            check = court.run(state,{str(i):prior.match.env.fixed(trials[i]["tape"]) for i in sorted(choose)})
            shadow.measure(court,state,check,46)
            for m,item in check.items():
                v = trials[int(m)]
                assert item["grades"][0]["win"]==v["legal"]
                v.update(grades=item["grades"],clearance=item["clearance"])
            for v in trials:
                del v["tape"]
            print(j,r["branch"],[[sum(v["legal"] for v in trials if v["k"]==k and v["dynamic"]==m)
                                   for m in (False,True)] for k in (0,4)],round(process_time(),1),flush=True)
            out.append(dict(index=r["index"],branch=r["branch"],options=trials))
    write(OUT,files,rows=out,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
