"""Historical adaptation with frozen partners and independent carry optical stores."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import shared_reach138_online as live,shared_reach138_development as field
from .shared_reach138_cases import ROOT,read,write,prior

OUT = ROOT/"memory-pilot.json.gz"


def advance(memory,episode,observed,native):
    # Historical packets end at the old contact. If an altered arm has already
    # contacted, never grant a later packet from the unaltered incoming flight.
    label = None
    for packet in observed:
        item = episode.read(packet)
        if item is not None:
            k,v = episode.label
            expired = native["hit"] and k>=native["approach"][0]*60.
            if not expired:
                memory.learn(*item)
            label = dict(k=k,reading=v,discarded=bool(expired))
            break
    return label


def run():
    files = {Path(__file__),Path(live.__file__)}
    (early,prep),point,response,skill,heights = field.setup(files)
    original = read(field.audit.OUT,files)
    rows = {t["key"]:t for t in read(ROOT/"first-pilot.json.gz",files)["rows"]}
    data = {t["key"]:t for t in field.audit.history.practice(files)}
    policies = dict(point=live.Skill(early,prep,point),response=live.Skill(early,prep,response,heights,2))
    memories = {k:deepcopy(skill.eye) for k in policies}
    results = []
    with prior.match.native(files) as court:
        for old in original["rows"]:
            row = rows[old["key"]]
            ex = data[row["key"]]
            p = ex["public"]
            inputs = p["post"][:ex["n"]]
            ready,_,_,_ = field.audit.test.approach((early,prep),ex,court.limits)
            requests,actors = {},{}
            for k,actor in policies.items():
                for learn in (False,True):
                    name = k+("_carry" if learn else "")
                    previous = replace(skill,eye=memories[k]) if learn else skill
                    h = actor.player(previous,deepcopy(ready),p["f"],old["pre"]["q"][-1])
                    requests[name] = field.audit.issue(h,inputs)
                    actors[name] = h
            grades = court.run(field.audit.history.state(row,"cut"),requests)
            assert grades["point"]["grades"]==old["new"]["grades"]
            variants = {}
            for name,q in grades.items():
                item = dict(grades=q["grades"],arrival=actors[name].arrival)
                if name.endswith("_carry"):
                    origin = name.split("_")[0]
                    memory = memories[origin]
                    item.update(prior=memory.n,change=advance(memory,live.Learning(p["f"]),inputs,q["grades"][0]))
                variants[name] = item
            results.append(dict(key=old["key"],index=old["index"],options=variants))
            if len(results)%60==0 or len(results)==len(rows):
                print(len(results),{k:(sum(t["options"][k]["grades"][0]["win"] for t in results),
                                    sum(all(x["win"] for x in t["options"][k]["grades"]) for t in results))
                                    for k in variants},[m.n for m in memories.values()],process_time(),flush=True)
    write(OUT,files,rows=results,initial=skill.eye.n,
          final={k:dict(w=m.w,cov=m.cov,n=m.n) for k,m in memories.items()},cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
