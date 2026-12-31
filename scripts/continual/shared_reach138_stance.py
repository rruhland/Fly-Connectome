"""Compare hypothetical stances as offline teacher hypotheses on development faults."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shared_reach138_observe as observe,shared_reach138_probe as probe
from .shared_reach138_cases import ROOT,PLAN,PILOT,read,write,prior
from .long_rally133_fit import motor

OUT = ROOT/"stance.json.gz"
# Internal teacher seeds only, in mirrored arm coordinates.
SEEDS = np.array([[-.42,-1.65,-1.62,1.43,.36],[-.65,-1.03,-1.37,.46,.64],
                  [.93,-.95,-.29,1.52,.74],[1.24,-.67,-.29,1.49,.96],
                  [1.12,-.46,-1.20,.53,.85]])
SEEDS[:,4] -= .7367


def settle(q,goal,last,n,limits):
    step,lo,hi = limits
    speed = np.asarray(last)*step
    ref = np.array(q)
    u = []
    for _ in range(n):
        wanted = goal-ref
        cap = np.minimum(.045,np.sqrt(.018*abs(wanted)))
        target = np.clip(.45*wanted,-cap,cap)
        speed += np.clip(target-speed,-.011,.011)
        issued = np.clip((np.clip(ref+speed,lo,hi)-ref)/step,-.8,.8)
        ref += step*issued
        u.append(issued)
    return np.array(u)


def run():
    files = {Path(__file__)}
    previous = read(PILOT,files)
    examples = {s["key"]:s for s in previous["rows"]}
    limits = np.array(previous["limits"])
    prepared,errors = [],[]
    with prior.match.native(files) as court:
        for row,start,state in observe.exchange(prior.FIRST,files,set()):
            if row["key"] not in examples:
                continue
            r = examples.pop(row["key"])
            side = np.sign(r["truth"][0])
            for k,center in enumerate(SEEDS):
                goal = motor.wide.reflect(center,side)
                u = settle(row["ref"][0],goal,row["public"]["last"],row["pre"],limits)
                new,fault,q = court.advance(start,state,u)
                if fault:
                    errors.append([row["index"],k,fault])
                    continue
                r0 = dict(r,cut=new,stance=k,q=np.tile(q[-1],(5,1)),ref=np.tile(new["ref"][:5],(5,1)),
                          public=dict(r["public"],last=u[-1],prev=q[-2]))
                prepared.append(r0)
        assert not examples
        print("prepared",len(prepared),errors,process_time(),flush=True)
        options = probe.fit_examples(prepared,limits,files)
        output = []
        for j,r in enumerate(prepared):
            trials = [v for v in options[j] if v["k"]==0 and v["front"]==(r["stance"]>=2)]
            d = np.array([v["tape"] for v in trials])
            result = probe.batch(court,r["cut"],d,files)
            for i,v in enumerate(trials):
                v.update(legal=bool(result["legal"][i]),hit=bool(result["approach"][i,18]==1))
                if v["legal"]:
                    v.update(radius=result["exit"][i,8],landing=result["landing"][i,:2])
                del v["tape"]
            output.append(dict(index=r["index"],branch=r["branch"],stance=r["stance"],options=trials))
            if not (j+1)%15:
                print(j,len(output),sum(any(v["legal"] for v in r["options"]) for r in output),
                      process_time(),flush=True)
    write(OUT,files,rows=output,errors=errors,cpu=process_time())
    for r in previous["rows"]:
        pool = [v for v in output if v["index"]==r["index"]]
        print(r["index"],r["branch"],{p["stance"]:sum(o["legal"] for o in p["options"]) for p in pool})


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
