"""CL1995. Check issued commands, public labels, nominal and paired perturbed play."""
from pathlib import Path
import json
import sys
from time import process_time

from . import rival_symmetry_guard as guard
from .rival_symmetry_match import pins,ROOT,FORECAST,archive,MODES

OUT=ROOT/"summary.json"


def win(t,all_heights=False):
    if t["fault"]:
        assert not t["grades"]
        return False
    assert len(t["grades"])==3
    return all(g["win"] for g in t["grades"][:3 if all_heights else 1])


def count(rows,name,all_heights=False):
    before={tuple(t["index"]) for t in rows if win(t["result"]["settle"],all_heights)}
    after={tuple(t["index"]) for t in rows if win(t["result"][name],all_heights)}
    return dict(scored=len(after),saved=sorted(after-before),lost=sorted(before-after))


def run():
    sys.setrecursionlimit(7500)
    start=process_time()
    total=0.
    files={Path(__file__)}

    def load(path):
        nonlocal total
        d=archive.read(path,files)
        assert pins(d["pins"])==d["pins"]
        files.update(map(Path,d["pins"]))
        total+=d["cpu"]
        return d

    stats=load(FORECAST)
    data={}
    for role,d in stats["data"].items():
        r=data[role]=dict(results=archive.stats(d["rows"]),fallback=sum(t["fallback"] for t in d["rows"]))
        assert r["results"]==d["results"]
        labels={tuple(t["index"]):t["legal"] for t in d["rows"]}
        assert len(labels)==len(d["rows"])
        if role=="frozen":
            continue
        direct=load(ROOT/f"motion-{role}.json.gz")
        rows=direct["rows"]
        blocked=direct.get("excluded",[])
        for edge in blocked:
            assert edge["index"]==guard.EDGE and edge["native_win"]==labels.pop(tuple(edge["index"]))
            assert not edge["local"][0]["hit"] and edge["errors"][0][-1]<-.003
        assert len(blocked)==int(role=="settle")
        max_differences={k:0. for k in ("approach","exit","landing")}
        for t in rows:
            assert win(t["result"]["actual"])==labels.pop(tuple(t["index"]))
            if role=="settle":
                a,b=[t["result"][k]["grades"] for k in ("actual",role)]
                for left,right in zip(a,b,strict=True):
                    assert left["win"]==right["win"] and left["hit"]==right["hit"]
                for k,current in max_differences.items():
                    err=max([current,*[abs(x-y) for x,y in zip(a[0][k],b[0][k],strict=True) if x!=y]])
                    max_differences[k]=err
                # Only commands through recorded impact are compared. The recorded
                # fork goes to zero there, the new fork continues its drive.
                assert max_differences["approach"]<1.e-8
        assert not labels
        if role=="settle":
            r["diagnostic_max_differences"]=max_differences
        r.update(checked=direct["checks"],n=len(rows),excluded=blocked)
        for label,condition in (("nominal",False),("all_heights",True)):
            r[label]={name:count(rows,name,condition) for name in ("actual",*MODES)}
        print(role,[v["scored"] for v in r["nominal"].values()])
    total+=process_time()-start
    print("CPU",total)
    with OUT.open("x") as f:
        json.dump(dict(practice=stats["counts"],data=data,pins=pins(files),cpu=total),
                  f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()
