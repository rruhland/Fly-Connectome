"""Additional matched local histories under the same optical and dynamics interface."""
from pathlib import Path
from time import process_time
from copy import deepcopy
import sys
import numpy as np
from . import shared_reach138_integrity as audit,shared_reach138_feedback as policy
from . import shared_reach138_observe as observations
from .shared_reach138_cases import ROOT,prior,read,write

OUT = ROOT/"development.json.gz"
base,verify = policy.base,audit.verify


def excluded(files):
    rows = read(observations.PRACTICE,files)["rows"]
    return {r["key"] for r in rows if r["index"][0]!="2077"}


def setup(files):
    files.update({Path(__file__),Path(audit.__file__),Path(policy.__file__),Path(audit.test.__file__),
                  Path(verify.__file__),Path(verify.shadow.__file__),Path(observations.__file__)})
    read(ROOT/"first.json",files)
    read(ROOT/"coupled.json",files)
    early,prep,first = base.load(files)
    _,_,second = base.load(files,"coupled")
    return (early,prep),first,second,prior.live.load(files),policy.update.load(files)


def outcome(court,models,row,start,cut):
    (early,prep),first,second,skill,heights = models
    limits = court.limits
    ready,pred,before,ref = audit.test.approach((early,prep),row,limits)
    changed,q,clear = verify.advance(court,start,cut,before)
    p = row["public"]
    packets = p["post"][:row["n"]]
    strokes = {"point":base.Stroke(first,skill,deepcopy(ready),p["f"],q[-2]),
               "fixed":policy.Stroke(second,skill,deepcopy(ready),p["f"],q[-2],heights=heights,lag=None),
               "response":policy.Stroke(second,skill,deepcopy(ready),p["f"],q[-2],heights=heights)}
    old = court.run(cut,{"old":prior.match.env.fixed(row["tape"])})["old"]
    grade = old["grades"][0]
    assert (grade["hit"],grade["win"])==(row["hit"],row["won"]),row["index"]
    trial = court.run(changed,{k:audit.issue(v,packets) for k,v in strokes.items()})
    verify.shadow.measure(court,changed,trial,46)
    for name,actor in strokes.items():
        r = trial[name]
        r["q"] = np.array(r["q"][:46])
        r["tape"] = np.array(r["tape"])
        r["support"] = np.max(abs(r["tape"][4:len(r["q"])]-actor.tape[:len(r["q"])-4]))>1.e-8
        if name=="response":
            r["revision"] = actor.revision
            grade = r["grades"][0]
            if grade["hit"] and actor.revision is not None:
                r["late"] = actor.revision[0]>=grade["approach"][0]*60.
    old["q"] = np.array(old["q"][:46])
    return dict(key=row["key"],index=row["index"],branch=row["branch"],n=row["n"],
                predicted=pred,front=ready.front,value=ready.value,arrival=strokes["point"].arrival,
                prev=p["prev"],last=p["last"],oldq=np.array(row["q"][:row["pre"]]),oldu=row["earlier"],
                newq=q[:-1],newu=before,clear=clear,options=dict(old=old,**trial))


def summarize(rows):
    print(len(rows),{k:(sum(t["options"][k]["grades"][0]["win"] for t in rows),
                        sum(all(g["win"] for g in t["options"][k]["grades"]) for t in rows))
                     for k in rows[0]["options"]},sum(t["clear"]["negative"] for t in rows),
          sum(t["options"]["response"].get("late",False) for t in rows),process_time(),flush=True)


def run():
    files = {Path(__file__)}
    seen = excluded(files)
    models = setup(files)
    output = []
    with prior.match.native(files) as court:
        for row,start,cut in observations.exchange(prior.DEV,files,seen):
            output.append(outcome(court,models,row,start,cut))
            if len(output)%40==0:
                summarize(output)
    summarize(output)
    write(OUT,files,rows=output,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
