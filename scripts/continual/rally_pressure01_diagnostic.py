"""CL2101. After lock, distinguish lack of warning from unsupported movement."""
from pathlib import Path
import numpy as np
from . import rally_pressure01_player as player,rally_pressure01_transfer as job
from .rally_pressure01_player import live,support,early
from .rally_pressure01_transfer import ROOT,stage,checked,save


def record(skill,p,memory,limits):
    window=player.Window(memory,limits,p["f"])
    early_load=early.eligible(p["q"][0],p["ref"][0],p["f"])
    policy=support.Stroke(skill.body,memory.maps,skill.student,limits,skill.lag,p["f"],"pooled")
    proposals=[]
    for k in (8,12):
        s=live.read(skill.body,p,k)
        if s is None:
            continue
        signal=policy.signal(s)
        current,f=live.pulse(skill.body,memory.maps[k],s)
        fixed=support.read_prior(skill.body,memory.maps[k],s)
        event=dict(k=k,current=current,base=fixed,f=f,warning=signal is not None)
        if signal is not None:
            result=support.actor.Stroke.decision(policy,s,*signal)
            result["margin"]=support.margin(skill.body,result["goal"])
            result["accept"]=support.credible(result)
            event.update(result)
        proposals.append(event)
    return early_load,proposals


def run():
    files={Path(__file__)}
    checked(job.LOCK,files)
    limits=np.array(checked(ROOT/"acquisition.json",files)["limits"])
    skill=player.load(files)
    output={}
    for panel in (*stage.DEV,*stage.LATER):
        memory=player.Memory(skill)
        rows=[]
        for meta,p,*_ in stage.stream(panel,files):
            early_load,proposals=record(skill,p,memory,limits)
            rows.append(dict(**meta,f=p["f"],loaded=early_load,proposals=proposals))
            memory.observe(p)
        output[panel]=rows
        for name,selected in {"all":rows,"fault":[r for r in rows if not r["won"]],
                              "miss":[r for r in rows if not r["hit"]]}.items():
            print(panel,name,len(selected),sum(any(q["warning"] for q in r["proposals"]) for r in selected),
                sum(any(q.get("accept") for q in r["proposals"]) for r in selected),
                sum(r["loaded"] for r in selected))
    save(ROOT/"diagnostic.json.gz",files,panels=output)


if __name__=="__main__":
    run()
