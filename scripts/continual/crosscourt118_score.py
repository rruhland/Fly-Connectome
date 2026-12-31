"""Paired nominal, neighboring-height, spacing and motion evidence."""
from pathlib import Path
from time import process_time
import numpy as np
from . import crosscourt118_verify as verify
from .crosscourt118_verify import OUT,ROOT,TRAIN,read,player

SUMMARY=ROOT/"summary.json"


def metric(a):
    n,energy,diff,turns,travel=np.sum(a,axis=0)
    return dict(n=int(n),rms=float(np.sqrt(energy/(n*5))),jerk=float(3600*np.sqrt(diff/energy)),
                turns=float(60*turns/n),travel=float(travel/60.))


def conclusion(rows):
    x=[r for r in rows if r["use"]]
    def result(role):
        movement=[r[role]["motion"] for r in x]
        clear=[r[role]["clearance"] for r in x]
        return dict(win=sum(r[role]["grades"][0]["win"] for r in rows),
             hit=sum(r[role]["grades"][0]["hit"] for r in rows),
             stable=sum(all(v["win"] for v in r[role]["grades"]) for r in rows),
             samples=sum(c["samples"] for c in clear),overlaps=sum(c["negative"] for c in clear),
             minimum=min((c["minimum"] for c in clear),default=None),
             motion=[metric(a) for a in zip(*movement,strict=True)])
    def affected(h):
        events=[]
        for r in rows:
            a,b=[int(all(y["win"] for y in r[k]["grades"][:h])) for k in ("old","new")]
            if a!=b:
                events.append([r["index"],b-a])
        return dict(gained=sum(v>0 for i,v in events),lost=sum(v<0 for i,v in events),effects=events)
    early=[r for r in rows if not r["index"][3] and r["index"][4]<3]
    return dict(n=len(rows),used=len(x),writes=sum(r["writes"] for r in rows),
              old=result("old"),new=result("new"),nominal=affected(1),stable=affected(3),
              early=[len(early),*[sum(r[k]["grades"][0]["win"] for r in early) for k in ("old","new")]])


def score():
    start=process_time()
    files={Path(__file__),Path(verify.__file__)}
    verify_data=read(OUT,files)
    rows=verify_data["rows"]
    assert len(set(r["key"] for r in rows))==len(rows)
    base=read(TRAIN,files)
    fit=read(player.PATH,files)
    panels={}
    for name in ("prior","later","2100","2109"):
        pick=[r for r in rows if name in (r["group"],r["index"][0])]
        s=panels[name]=conclusion(pick)
        print(name,len(pick),s["used"],s["early"],
             [[s[k][key] for key in ("win","stable","overlaps")] for k in ("old","new")],flush=True)
    first=panels["prior"]
    for key in ("won","hit","stable"):
        assert fit["earlier"][key]["new"]==first["new"]["win" if key=="won" else key]
    cpu=base["cpu"]+fit["cpu"]+verify_data["cpu"]+process_time()-start
    verify.write(SUMMARY,files,panels=panels,cpu=cpu)


if __name__=="__main__":
    score()
