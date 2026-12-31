"""Check recorded dependencies once across the study and summarize the public flight strata."""
from pathlib import Path
import gzip
import json
from collections import defaultdict
from time import process_time
import sys
import numpy as np

from . import shared_reach138_score as stats
from .shared_reach138_cases import ROOT,prior,write

OUT = ROOT/"audit.json"


def records():
    paths = sorted(p for p in ROOT.glob("*.json*") if p!=OUT)
    pins,times = {},{}
    groups = defaultdict(list)
    for path in paths:
        with (gzip.open(path,"rb") if path.suffix==".gz" else path.open("rb")) as stream:
            item = json.load(stream)
        for k,v in item["pins"].items():
            if k in pins:
                assert pins[k]==v,k
            pins[k] = v
        times[path.name] = item.get("cpu",0.)
        if not path.name.startswith("transfer-"):
            continue
        for r in item["rows"]:
            if not r["unique"]:
                continue
            flight = r["options"].get("frozen",{}).get("arrival")
            if flight is None:
                groups["missing"].append(r)
                continue
            z = flight[1]
            group = "high" if z>=1.20 else "middle" if z>=.95 else "low"
            groups[group].append(r)
            if abs(flight[0])>=.30:
                groups["wide"].append(r)
    assert pins==prior.match.pins(pins)
    return paths,pins,times,groups


def learning(rows):
    reads,action,issued = [],[],[]
    for row in rows:
        if not row["covered"]:
            continue
        a,b = row["options"]["frozen"],row["options"]["carry"]
        change = row.get("change")
        if change and not change["discarded"]:
            y = np.array(change["reading"])
            reads.append(np.abs(np.array([a["arrival"],b["arrival"]])-y))
        u0 = np.asarray(row["oldu"])
        u1 = np.asarray(row["newu"])
        issued.append(np.max(abs(u0-u1)))
        count = min(row["n"],46,len(a["q"]),len(b["q"]))
        for item in (a,b):
            g = item["grades"][0]
            if g["hit"]:
                count = min(count,(round(g["approach"][0]*480.)+7)//8)
        action.append(np.max(abs(np.subtract(a["tape"][:count],b["tape"][:count]))))
    return dict(n=len(action),labels=len(reads),mae=np.mean(reads,axis=0),
                new_preparation=int(np.sum(np.array(issued)>1.e-7)),
                updated_movement=int(np.sum(np.array(action)>1.e-7)),
                update_size=np.quantile(action,[.1,.5,.9]))


def run():
    files = {Path(__file__),Path(stats.__file__)}
    paths,pins,times,groups = records()
    files.update(paths)
    files.update(map(Path,pins))
    files.update(Path("scripts/continual").glob("shared_reach138*"))
    tables = {name:stats.numbers(data,stats.PANEL) for name,data in groups.items()}
    unique = [r for name,rows in groups.items() if name!="wide" for r in rows]
    evidence = learning(unique)
    total = sum(times.values())
    print(len(pins),round(total,2),tables)
    write(OUT,files,entries=len(pins),process=times,seconds=total,strata=tables,learning=evidence,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
