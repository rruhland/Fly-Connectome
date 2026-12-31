"""Use original registration and the last confirmed body response in every proposal."""
from pathlib import Path
from time import process_time
import json
import sys

import numpy as np

from . import face_lesson96_screen as screen,measured_posture90_panel as previous
from .face_lesson96_screen import ROOT,fast,delivery,train
from .face_lesson96_train import motor
from .measured_posture90_panel import trial,play

ROLES=(*fast.MODES,"fixed","prior")
PLAN=ROOT/"HISTORICAL.md"
NAMES=("coupled","shared")


class Controller(play.Actor):
    def predict(self,obs):
        self.images=obs.blade,obs.frames
        return super().predict(obs)

    def infer(self,ref,rate,q,dq,cue):
        blade,frames=self.images
        fresh=False
        if cue.stamp!=self.stamp:
            item=next((f for f in reversed(frames) if f.stamp==cue.stamp and f.face is not None
                       and f.processed<=self.when),None)
            if item is not None and blade is not None:
                self.y=(blade[1]-item.face[1])*.076/blade[2]
                self.stamp=cue.stamp
                fresh=True
        old=self.weights
        change=self.drive.read(cue.height,cue.speed,self.y,cue.stamp,fresh,ref,rate,q,dq)
        self.weights=old.copy()
        self.weights[::12]+=change
        try:
            return super().infer(ref,rate,q,dq,cue)
        finally:
            self.weights=old


class Skill:
    def __init__(self,weights,key):
        if key not in ROLES:
            raise ValueError(key)
        self.key=key
        self.prior=play.live.prior.player("curve")
        self.filter=motor.Skill(np.zeros_like(weights) if key=="prior" else weights,
                         "frozen" if key in ("prior","fixed") else key)

    def session(self,params):
        side,cues=play.live.coefficients("side")
        a=Controller(self.prior.weights(),side,self.prior.estimate().values(),cues=cues,empty=None)
        a.attach(params,0.)
        a.drive=self.filter.start()
        a.noise=a.y=0.
        a.stamp=None
        a.stance=np.zeros(3)
        a.vision=play.live.replay.Optics("paired")
        return a

    def save(self):
        return self.prior.save(),self.filter.save()

    def receive(self,reading):
        if self.key!="fixed":
            self.prior.update(reading)


def fileset():
    return train.sources()|{Path(__file__),Path(previous.__file__),train.FIT,train.CHECK,
              Path(screen.__file__),screen.OUT,screen.TAPE,PLAN}


def run(name):
    if name not in NAMES:
        raise ValueError(name)
    t=process_time()
    w=screen.load()[0]
    params=fast.app.weights()[1]
    groups={k:[] for k in ROLES}
    files=fileset()
    src=previous.ROOT/f"{name}-0.json.gz"
    old=delivery.read(src)["groups"]["neutral"]
    files.add(src)
    for i in range(8):
        agents={role:Skill(w,role) for role in ROLES}
        p,k,camera,mech=previous.source(name,i)
        with trial.exchange(mech["delay"]):
            for j,x in enumerate(p):
                for role,a in agents.items():
                    before,trace=a.save()
                    actor=a.session(params)
                    r,reading=trial.play_one(x,k,camera(j),np.zeros(3),mech,actor)
                    a.receive(reading)
                    after,retained=a.save()
                    r.update(i=i,j=j,before=before,trace=trace,after=after,retained=retained,
                             error=actor.drive.errors,applied=None)
                    if role=="prior":
                        assert r["command"]==old[8*i+j]["command"]
                        assert r["combined"]==old[8*i+j]["combined"]
                    if not j and role=="reset":
                        assert r["command"]==groups["carry"][-1]["command"]
                    groups[role].append(r)
        print(name,i,[[sum(r["combined"]>=k for r in rows) for k in (1,2,3)]
                     for rows in groups.values()],round(process_time()-t,1),flush=True)
    delivery.store(ROOT/f"{name}.json.gz",dict(groups=groups,name=name,cpu=process_time()-t,
                                  pins=delivery.pins(files)))


if __name__=="__main__":
    for name in sys.argv[1:]:
        run(name)
