"""Issued feedback, unchanged cue. Includes surprise holds at several phases."""
from pathlib import Path
import sys
from time import process_time
import numpy as np

from . import power_practice130_panel as prior, soft_stop131_screen as study
from .power_practice130_panel import app, images, trial, fast
from .soft_stop131_screen import ROOT,delivery,ROLES,PROFILES
from .soft_stop131_train import motor


class Control(app.earlier.parent.Controller):
    def infer(self,ref,rate,q,dq,cue):
        request=super().infer(ref,rate,q,dq,cue)
        z=motor.raw(self.fitted,request,rate,ref,q,dq,self.when-cue.stamp)
        # The inherited receipt path rolls back any unfulfilled lateral shift.
        return fast.projection(z,ref,rate,self.profile)


class Skill(app.Skill):
    def __init__(self,name,models,profile):
        new,old,reduced=models
        if name not in ROLES or profile not in PROFILES.values():
            raise ValueError("not a registered movement")
        w={"old":old,"no_age":reduced}.get(name,new)
        super().__init__(w[:48],"fixed")
        self.filter=app.earlier.parent.motor.Skill(w[:48],
                          name if name in ("reset","frozen") else "carry")
        self.profile=profile
        self.extra=w[48:].tolist()

    def session(self,params):
        # The incoming parent constructs this particular class.
        from unittest.mock import patch
        with patch.object(app.earlier.parent,"Controller",Control):
            a=super().session(params)
        a.profile=self.profile
        a.fitted=self.extra
        return a


def inputs(name,files):
    _,_,params=prior.materials(files)
    models,_,_=study.read(name,files)
    files.update({Path(__file__),Path(study.__file__),ROOT/f"{name}-screen.json"})
    return models,PROFILES[name],params


def path(name,h):
    if h not in app.H or name not in PROFILES:
        raise ValueError("unregistered desk panel")
    return ROOT/f"{name}-{h}.json.gz"


def play(name,h):
    dst=path(name,h)
    if dst.exists():
        raise FileExistsError(dst)
    t=process_time()
    files=set()
    models,profile,params=inputs(name,files)
    control="carry" if profile==fast.HIGH else "trained_middle"
    teachers=delivery.read(prior.output(h))["groups"][control]
    files.add(prior.output(h))
    groups={key:[] for key in ROLES}
    for i in range(8):
        p,k,view,cfg=app.source.source(i,h)
        players={key:Skill(key,models,profile) for key in ROLES}
        with trial.exchange(cfg["delay"]),prior.simulated(profile):
            for j,x in enumerate(p):
                old=teachers[8*i+j]
                for key,a in players.items():
                    before,trace=a.save()
                    actor=a.session(params)
                    r,signal=trial.play_one(x,k,view(j),np.zeros(3),cfg,actor)
                    fields=images.finish(key,a,actor,signal)
                    r.update(i=i,j=j,before=before,trace=trace,**fields)
                    assert r["start"]==old["start"]
                    if key=="old":
                        for field in ("command","hits","combined","coast","retained"):
                            assert r[field]==old[field]
                    if key in ("frozen","reset"):
                        assert (before,trace)==a.save()
                    groups[key].append(r)
                if not j:
                    assert groups["carry"][-1]["command"]==groups["reset"][-1]["command"]
        print(name,h,i,[[sum(r["combined"]>=n for r in rows) for n in (1,2,3,4)]
              for rows in groups.values()],round(process_time()-t,2),flush=True)
    delivery.store(dst,dict(groups=groups,cpu=process_time()-t,pins=delivery.pins(files)))


if __name__=="__main__":
    for name in sys.argv[1:]:
        for h in (0,160):
            play(name,h)
