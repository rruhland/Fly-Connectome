"""Only new information can reset the clock in this simulated desk player."""
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np
from . import keep_motion135_screen as field, soft_stop131_panel as current
from .keep_motion135_screen import ROOT,PROFILE,ROLES,delivery,app,fast
from .soft_stop131_panel import trial,images,prior
from . import reversal111_panel as bench


class Control(bench.earlier.parent.Controller):
    def infer(self,ref,rate,q,dq,cue):
        u=super().infer(ref,rate,q,dq,cue)
        if self.fresh_stamp!=cue.stamp:
            self.received=self.when
            self.fresh_stamp=cue.stamp
        age=self.when-self.received
        z=app.motor.raw(self.extra,u,rate,ref,q,dq,age)
        return fast.projection(z,ref,rate,PROFILE)


class Skill(bench.Skill):
    def __init__(self,key,models):
        if key not in ROLES:
            raise ValueError("unregistered role")
        new,old,transfer=models
        w={"old":old,"transfer":transfer}.get(key,new)
        if np.any(w[48:56]):
            raise ValueError("correction cannot vary on fresh packets")
        super().__init__(w[:48],"fixed")
        self.profile=PROFILE
        mode=key if key in ("frozen","reset") else "carry"
        self.filter=bench.earlier.parent.motor.Skill(w[:48],mode)
        self.extra=w[48:].tolist()

    def session(self,params):
        from unittest.mock import patch
        with patch.object(bench.earlier.parent,"Controller",Control):
            actor=super().session(params)
        actor.fresh_stamp=None
        actor.extra=self.extra
        return actor


def inputs(files):
    files.update({Path(field.__file__),Path(__file__),field.SCREEN,Path(current.__file__)})
    models,_=app.load(files)
    params=prior.materials(files)[-1]
    return models,params


def path(h):
    if h not in bench.H:
        raise ValueError("unregistered panel")
    return ROOT/f"height-{h}.json.gz"


def run(h):
    start=process_time()
    files={prior.output(h)}
    models,params=inputs(files)
    archive=delivery.read(prior.output(h))["groups"]["trained_middle"]
    groups={name:[] for name in ROLES}
    for i in range(8):
        p,k,view,model=bench.source.source(i,h)
        players={key:Skill(key,models) for key in groups}
        with trial.exchange(model["delay"]),prior.simulated(PROFILE):
            for j,x in enumerate(p):
                old=archive[8*i+j]
                for key,skill in players.items():
                    before,trace=skill.save()
                    obj=skill.session(params)
                    r,signal=trial.play_one(x,k,view(j),np.zeros(3),model,obj)
                    final=images.finish(key,skill,obj,signal)
                    r.update(i=i,j=j,before=before,trace=trace,**final)
                    assert r["start"]==old["start"]
                    if key=="old":
                        for field_name in ("command","hits","combined","coast","retained"):
                            assert r[field_name]==old[field_name]
                    if key in ("frozen","reset"):
                        assert skill.save()==(before,trace)
                    groups[key].append(r)
                if j==0:
                    assert groups["carry"][-1]["command"]==groups["reset"][-1]["command"]
        print(h,i,[[sum(r["combined"]>=n for r in rows) for n in (1,2,3,4)]
                    for rows in groups.values()],round(process_time()-start,2),flush=True)
    delivery.store(path(h),dict(groups=groups,cpu=process_time()-start,pins=delivery.pins(files)))


if __name__=="__main__":
    for h in (0,160):
        run(h)
