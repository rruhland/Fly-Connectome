"""Existing public player unchanged, including automatic expiry and both cameras."""
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import grip_cycle115 as lab, reversal111_score as audit
from .grip_cycle115 import source,panel,delivery,ROOT
from .reversal111_panel import trial,fast,screen

ROLES=("carry","fixed")


def run(tool,w,params):
    groups={key:[] for key in ROLES}
    for i in range(8):
        p,k,view,model=source.source(i,160)
        agents={key:panel.Skill(w,key) for key in ROLES}
        with trial.exchange(model["delay"]):
            for j,x in enumerate(p):
                for key,a in agents.items():
                    before,trace=a.save()
                    actor=a.session(params)
                    row,signal=trial.play_one(x,k,view(j),np.zeros(3),dict(model,tool=tool),actor)
                    final=audit.images.finish(key,a,actor,signal)
                    row.update(i=i,j=j,before=before,trace=trace,**final)
                    if key=="fixed":
                        assert (before,trace)==a.save()
                    groups[key].append(row)
    return json.loads(json.dumps(groups,allow_nan=False))


def main():
    t=process_time()
    nominal=delivery.read(lab.HISTORY)
    groups={key:nominal["groups"][key] for key in ROLES}
    w=screen.load()[0]
    params=fast.base.app.weights()[1]
    files=panel.fileset()|{Path(__file__),Path(lab.__file__),lab.HISTORY,ROOT/"PUBLIC.md",
            Path(audit.__file__),Path(audit.images.__file__),Path(audit.base.__file__),
            Path(audit.base.audit.__file__),Path(audit.base.check.__file__)}
    results={}
    for tool in lab.TOOLS:
        g=groups if tool=="desk_pitch" else run(tool,w,params)
        assert all(r["start"]==b["start"] for key,rows in g.items()
                   for r,b in zip(rows,groups[key],strict=True))
        reads=audit.redo(g,w,None,params,range(8))
        results[tool]=audit.detail(g,dict(earlier=groups["carry"]),reads)
        if g is not groups:
            output=ROOT/("public-"+tool+".json.gz")
            delivery.store(output,dict(groups=g))
            files.add(output)
        print(tool,round(process_time()-t,3),flush=True)
    records=dict(tools=results,cpu=process_time()-t,pins=delivery.pins(files))
    with (ROOT/"public.json").open("x") as f:
        json.dump(records,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
