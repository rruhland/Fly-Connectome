"""Read CL2133 results and public forecasts. No native simulation or hooks."""
from collections import Counter
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import long_rally133_timing as timing, match_skill126_score as movement
from .long_rally133_cases import ROOT,TRAIN,read,write,cases,FIRST,DEV
from . import long_rally133_develop as development

OUT = ROOT/"summary.json"


def score(rows,role):
    def contrast(n):
        games = Counter()
        turns = []
        legal = 0
        for row in rows:
            def win(k):
                return int(all(g["win"] for g in row["options"][k]["grades"][:n]))
            change = win(role)-win("old")
            legal += win(role)
            if change:
                idx = row["index"]
                games[idx[0],idx[2]] += change
                turns.append([idx,change,row["branch"]])
        return dict(legal=legal,saves=sum(v>0 for _,v,_ in turns),lost=sum(v<0 for _,v,_ in turns),
                    changes=turns,trimmed=sum(games.values())-max([0,*games.values()]))
    results = [r["options"][role]["grades"][0] for r in rows]
    return dict(n=len(rows),hit=sum(bool(g["hit"] and g["approach"][0] is not None) for g in results),
                nominal=contrast(1),stable=contrast(3))


def panel(rows):
    roles = list(rows[0]["options"])
    def group(pool):
        return {name:score(pool,name) for name in roles}
    summary = {"all":group(rows),"early":group([s for s in rows if not s["index"][3] and s["index"][4]<=2])}
    labels = sorted(set((r["branch"] for r in rows)))
    summary.update({b:group([s for s in rows if s["branch"]==b]) for b in labels})
    for key in sorted(set(tuple(s["index"][:2]) for s in rows)):
        summary["-".join(key)] = group([s for s in rows if tuple(s["index"][:2])==key])
    return summary


def forecasts(files,seen,all_pilot,ascent,development):
    wanted = {r["key"]:r for r in ascent+development}
    previous = {r["key"]:r for r in all_pilot}
    errors = {"pilot":[],"development":[]}
    faults = []
    for row,_,_,obs in cases(FIRST+DEV,files,seen):
        record = previous.get(row["key"])
        observed = timing.feedback.camera.measurement([o[1] for o in obs])
        if record and row["branch"].startswith("high") and not row["won"]:
            early = record["options"]["delivered"]["info"]["f"]
            faults.append([row["index"],row["branch"],None if observed is None else early[1]-observed[1][1]])
        sample = wanted.pop(row["key"],None)
        if sample is None or observed is None or observed[0]<=sample["start"]:
            continue
        info = sample["options"]["fresh"]["info"]
        bucket = "pilot" if record else "development"
        errors[bucket].append(np.abs(np.array([info["first"],info["fresh"]])-observed[1]))
    assert not wanted
    out = {b:dict(n=len(x),mae=np.mean(x,axis=0),median=np.median(x,axis=0))
           for b,x in errors.items()}
    return dict(faults=faults,errors=out)


def run():
    files = {Path(__file__),Path(movement.__file__)}
    state = {name:read(ROOT/name,files) for name in ("practice.json.gz","response.json","pilot.json",
             "pilot-pilot.json.gz","ascent.json","ascent-pilot.json.gz","development.json.gz")}
    all_rows = state["pilot-pilot.json.gz"]["rows"]
    rising = state["ascent-pilot.json.gz"]["rows"]
    pilots = [r for r in rising if timing.support(r["options"]["fresh"]["info"])]
    dev = state["development.json.gz"]
    active = dev["rows"]
    trials = dict(early=all_rows,rising=rising,timing=pilots,development=active)
    panels = {k:panel(rows) for k,rows in trials.items()}
    for k,p in panels.items():
        print(k,{name:[s["n"],s["nominal"]["legal"],s["stable"]["legal"],
                      s["nominal"]["saves"],s["nominal"]["lost"]] for name,s in p["all"].items()})
    groups = [set(s["key"] for s in state[name]["rows"]+state[name].get("quiet",[]))
              for name in ("practice.json.gz","pilot-pilot.json.gz","development.json.gz")]
    assert sum(map(len,groups))==len(set().union(*groups))
    optics = forecasts(files,groups[0],all_rows,rising,active)
    print(optics)
    checks = [dict(r,mode="ascent",options=dict(r["options"],new=r["options"]["fresh"])) for r in active]
    motion = {role:movement.motion(checks,"new" if role=="fresh" else "old") for role in ("old","fresh")}
    changed = []
    for r in active:
        old,new = [r["options"][k]["grades"] for k in ("old","fresh")]
        def describe(g):
            y = g[0]
            return dict(legal=y["win"],stable=all(a["win"] for a in g),
                        exit=y["exit"][2:5] if y["hit"] else None,
                        radius=y["exit"][8] if y["hit"] else None)
        if old[0]["win"]!=new[0]["win"]:
            changed.append(dict(index=r["index"],branch=r["branch"],old=describe(old),new=describe(new)))
    print("movement",motion)
    print("changed",changed)
    cpu = {k:x["cpu"] for k,x in state.items()}
    cpu["score"] = process_time()
    print("cpu",cpu,sum(cpu.values()))
    write(OUT,files,panels=panels,forecast=optics,response=state["response.json"]["check"],
          unchanged=dict(n=len(dev["quiet"]),won=sum(r["won"] for r in dev["quiet"]),
                         reason=Counter(r["reason"] for r in dev["quiet"])),
          motion=motion,changed=changed,reissued=sum(r["reissued"] for r in active),
          runtime=cpu,cpu=sum(cpu.values()))


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
